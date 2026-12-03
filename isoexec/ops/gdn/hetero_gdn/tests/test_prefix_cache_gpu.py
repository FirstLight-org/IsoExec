"""Prefix caching's record contract for the heterogeneous engine state (``engine_state.capture_boundaries`` /
``install_boundaries``, driven in an engine by ``runtimes/vllm/cpr_apc.py``).

At a positive multiple of 64 a request's whole GDN state is the fp32 boundary matrix of every value head, the
conv window and the position. A request that adopts a checkpoint on a fresh row -- whose other record bytes are
garbage -- must continue exactly like the request that scanned the prefix: same outputs, same records, through
prefill and decode, in every layer of the stack. The conv is the real one (random weights, SiLU).

What this does NOT run: the engine (scheduler admission, the shared index, epochs). That path is the generic
driver's and is exercised by an engine run, which this battery is not.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from isoexec.ops.gdn.hetero_gdn import corpus
from isoexec.ops.gdn.hetero_gdn.tests._gate import EITHER, EXECUTIONS, build_pool, execution_ops

pytestmark = EITHER

DEV, BF, D, W = "cuda", torch.bfloat16, 128, 4
HK, HV = 4, 12                    # a TP4 rank of the 27B layer
DQKV = (2 * HK + HV) * D
CAP = 16


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    for k, v in {"ISOEXEC_GDN_KERNEL": "cpr", "ISOEXEC_GDN_NATIVE_KERNELS": "1", "ISOEXEC_GDN_NATIVE_STATE": "0",
                 "ISOEXEC_GDN_CPR_SLEEP": "0", "ISOEXEC_GDN_CPR_APC": "1", "ISOEXEC_GDN_CHUNKED_PREFILL": "1"}.items():
        monkeypatch.setenv(k, v)
    from isoexec.ops.gdn.hetero_gdn import conv_integration

    conv_integration.install()
    yield
    conv_integration.uninstall()


def _bits(seed, shape, scale=1.0):
    return corpus.to_bf16(corpus.bf16_bits(corpus.normalish(seed, shape) * scale), DEV)


@pytest.fixture(params=EXECUTIONS)
def execution(request):
    """Every test runs on the pool of each execution the live device's side binds (``_gate.EXECUTIONS``)."""
    return request.param


def _stack(layers: int, execution: str):
    pools = []
    for j in range(layers):
        pools.append(build_pool(
            execution, max_num_seqs=CAP, chunk_size=64, conv_weight=_bits(700 + j, (DQKV, W), 0.4), conv_bias=None,
            A_log=corpus.to_bf16(corpus.bf16_bits(corpus.uniform(710 + j, (HV,)) * 4.0 - 3.0), DEV),
            dt_bias=_bits(720 + j, (HV,), 0.5), num_k_heads=HK, head_k_dim=D, num_v_heads=HV, head_v_dim=D,
            activation="silu", dtype=BF, device=DEV))
    return pools


def _inputs(layers: int, T: int, seed: int):
    return [(_bits(seed + 10 * j, (T, DQKV), 1.3), _bits(seed + 10 * j + 1, (T, HV), 2.0),
             _bits(seed + 10 * j + 2, (T, HV), 2.0)) for j in range(layers)]


def _ids(xs):
    return torch.tensor(list(xs), device=DEV, dtype=torch.int32)


def _prefill(pools, inputs, slots, spans, cont):
    """One prefill call per layer of the stack for ``slots`` over token ``spans`` -> [layer] packed outputs."""
    idx = torch.cat([torch.arange(lo, hi, device=DEV) for lo, hi in spans])
    qsl = [0, *np.cumsum([hi - lo for lo, hi in spans]).tolist()]
    return [pool.prefill(_ids(slots), list(slots), x[idx].contiguous(), a[idx].contiguous(), b[idx].contiguous(), qsl,
                         has_initial_state=[cont] * len(slots)) for pool, (x, a, b) in zip(pools, inputs)]


def _decode(pools, inputs, slots, rows):
    idx = torch.tensor(list(rows), device=DEV)
    return [pool.decode(_ids(slots), x[idx].contiguous(), a[idx].contiguous(), b[idx].contiguous())
            for pool, (x, a, b) in zip(pools, inputs)]


def _biteq(a, b):
    view = {BF: torch.int16, torch.float32: torch.int32}.get(a.dtype, a.dtype)
    return a.shape == b.shape and bool(torch.equal(a.contiguous().view(view), b.contiguous().view(view)))


def _same_state(pool, row_a, row_b):
    """What a record at a chunk position MEANS: S, S^, every position copy, the conv window, the open chunk."""
    from isoexec.ops.gdn.hetero_gdn import battery

    both = torch.tensor([row_a, row_b], device=DEV)
    recs = pool.OPS.CprState(pool.ssm_state[both].contiguous())
    return (battery.state_equal(recs, recs, _ids([0]), _ids([1]))
            and _biteq(pool.conv_state[row_a], pool.conv_state[row_b]))


@pytest.mark.parametrize("cut", [64, 128, 192])
@pytest.mark.parametrize("layers", [1, 3])
def test_an_adopted_checkpoint_continues_like_the_row_that_scanned_the_prefix(cut, layers, execution):
    from isoexec.ops.gdn.hetero_gdn.engine_state import HeteroGDN, capture_boundaries, install_boundaries

    assert HeteroGDN.capture_boundaries is capture_boundaries and HeteroGDN.install_boundaries is install_boundaries
    T, n_decode = 230, 7
    pools, inputs = _stack(layers, execution), _inputs(layers, T, seed=5000 + cut)
    assert all(p.OPS is execution_ops(execution) for p in pools)
    hi = T - n_decode
    # the uninterrupted request (slot 2): one prefill, then decode steps
    want = [torch.empty(T, HV, D, device=DEV, dtype=BF) for _ in pools]
    for w, o in zip(want, _prefill(pools, inputs, [2], [(0, hi)], False)):
        w[:hi] = o
    for t in range(hi, T):
        for w, o in zip(want, _decode(pools, inputs, [2], [t])):
            w[t] = o[0]
    # A (slot 7): the prefix, then the checkpoint at its boundary
    _prefill(pools, inputs, [7], [(0, cut)], False)
    row_a = pools[0]._slot2row[7]
    assert all(p._slot2row[7] == row_a for p in pools)
    (ckpt,) = capture_boundaries(pools, [row_a], [cut])
    assert tuple(ckpt[0].shape) == (layers, HV, D, D) and ckpt[0].dtype == torch.float32
    # B (slot 9): a fresh row full of garbage adopts it
    rows_b = {p._assign_many([9])[0] for p in pools}
    assert len(rows_b) == 1
    (row_b,) = rows_b
    for p in pools:
        p.ssm_state[row_b].random_(0, 255)
        p.conv_state[row_b] = float("nan")
    install_boundaries(pools, [row_b], [cut], [ckpt])
    for p in pools:
        assert int(p.records.pos[row_b].min()) == int(p.records.pos[row_b].max()) == cut
        assert _biteq(p.records.sh[row_b], p.records.sh[row_a]), "S^ of the adopted row is not the kernel's rn(S)"
    got = [torch.empty(T, HV, D, device=DEV, dtype=BF) for _ in pools]
    for g, o in zip(got, _prefill(pools, inputs, [9], [(cut, hi)], True)):
        g[cut:hi] = o
    for t in range(hi, T):
        for g, o in zip(got, _decode(pools, inputs, [9], [t])):
            g[t] = o[0]
    torch.cuda.synchronize()
    for j in range(layers):
        assert _biteq(got[j][cut:], want[j][cut:]), f"layer {j}: the adopting request's rows differ"
    # A continues the same tokens on its own row: B's record is A's
    _prefill(pools, inputs, [7], [(cut, hi)], True)
    for t in range(hi, T):
        _decode(pools, inputs, [7], [t])
    for j, p in enumerate(pools):
        assert _same_state(p, row_a, row_b), f"layer {j}: records differ after the same tokens"
        assert _same_state(p, p._slot2row[2], row_b), f"layer {j}: record differs from the uninterrupted request's"


def test_several_requests_adopt_checkpoints_of_different_prefixes_in_one_step(execution):
    from isoexec.ops.gdn.hetero_gdn.engine_state import capture_boundaries, install_boundaries

    layers, T = 2, 300
    pools, inputs = _stack(layers, execution), _inputs(layers, T, seed=6100)
    spans = {3: (0, 100), 4: (100, 300)}                 # two sequences in one token array
    want = _prefill(pools, inputs, [3, 4], [spans[3], spans[4]], False)
    # scan the prefixes on other slots, capture both, adopt both on new rows in one install
    _prefill(pools, inputs, [5, 6], [(0, 64), (100, 228)], False)
    rows_src = [pools[0]._slot2row[5], pools[0]._slot2row[6]]
    ckpts = capture_boundaries(pools, rows_src, [64, 128])
    assert len(ckpts) == 2
    rows_new = pools[0]._assign_many([8, 9])
    for p in pools[1:]:
        assert p._assign_many([8, 9]) == rows_new
    install_boundaries(pools, rows_new, [64, 128], ckpts)
    got = _prefill(pools, inputs, [8, 9], [(64, 100), (228, 300)], True)
    for j in range(layers):
        assert _biteq(got[j][:36], want[j][64:100]) and _biteq(got[j][36:], want[j][228:]), f"layer {j}"


@pytest.mark.skipif(len(EXECUTIONS) < 2, reason="one execution on this device")
def test_a_checkpoint_does_not_depend_on_the_execution_that_captured_it():
    """A checkpoint is the fp32 boundary state, the conv window and the position -- not record bytes: one captured
    from a pool of either execution is the other's bit for bit, and a row of the other execution's pool that
    adopts it continues like the row that scanned the prefix."""
    from isoexec.ops.gdn.hetero_gdn.engine_state import capture_boundaries, install_boundaries

    layers, T, cut = 2, 200, 128
    inputs = _inputs(layers, T, seed=6300)
    stacks = {name: _stack(layers, name) for name in EXECUTIONS}
    want, ckpts = {}, {}
    for name, pools in stacks.items():
        want[name] = _prefill(pools, inputs, [2], [(0, T)], False)
        _prefill(pools, inputs, [7], [(0, cut)], False)
        (ckpts[name],) = capture_boundaries(pools, [pools[0]._slot2row[7]], [cut])
    a, b = EXECUTIONS
    assert all(_biteq(x, y) for x, y in zip(want[a], want[b]))
    assert _biteq(ckpts[a][0], ckpts[b][0]) and _biteq(ckpts[a][1], ckpts[b][1])
    for src, dst in ((a, b), (b, a)):
        pools = stacks[dst]
        rows = pools[0]._assign_many([9])
        for p in pools[1:]:
            assert p._assign_many([9]) == rows
        install_boundaries(pools, rows, [cut], [ckpts[src]])
        got = _prefill(pools, inputs, [9], [(cut, T)], True)
        for j in range(layers):
            assert _biteq(got[j], want[dst][j][cut:]), f"layer {j}: a {src} checkpoint adopted by a {dst} pool"


def test_checkpoints_exist_only_at_chunk_boundaries_and_must_fit_the_stack(execution):
    from isoexec.ops.gdn.hetero_gdn.engine_state import boundary_bytes, capture_boundaries, install_boundaries

    assert boundary_bytes() == 65536
    pools, inputs = _stack(1, execution), _inputs(1, 128, seed=6200)
    _prefill(pools, inputs, [1], [(0, 128)], False)
    row = pools[0]._slot2row[1]
    for bad in (0, 63, 65, -64):
        with pytest.raises(ValueError, match="multiples of 64"):
            capture_boundaries(pools, [row], [bad])
        with pytest.raises(ValueError, match="multiples of 64"):
            install_boundaries(pools, [row], [bad], [])
    (ckpt,) = capture_boundaries(pools, [row], [128])
    with pytest.raises(RuntimeError, match="does not fit this stack"):
        install_boundaries(pools + pools, [row], [128], [ckpt])
    assert capture_boundaries(pools, [], []) == []


def test_the_boundary_store_needs_chunked_prefill_resume(monkeypatch):
    from isoexec.ops.gdn.hetero_gdn.engine_state import refuse_incompatible_flags

    refuse_incompatible_flags()
    monkeypatch.setenv("ISOEXEC_GDN_CHUNKED_PREFILL", "0")
    with pytest.raises(RuntimeError, match="ISOEXEC_GDN_CPR_APC needs chunked-prefill resume"):
        refuse_incompatible_flags()
