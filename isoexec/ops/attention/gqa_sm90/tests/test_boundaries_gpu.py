"""The differentiable GQA entry follows the sequence semantics of its boundaries, never tensor identity.

* Two views of one buffer that share a data pointer but hold different boundaries are different sequences: the
  backward must not treat them as one offsets tensor (it silently produced wrong dQ/dK/dV).
* The backward reads the normalized boundaries the forward ran on (a strided view once failed in the backward).
* Two distinct tensors with equal boundaries are one set of sequences: they run IsoExec's head-dim-256 backward
  and give the bits a single shared tensor gives (a CP rank without a key prefix == CP=1).
* The kernel is chosen per sequence: a sequence with a key prefix runs the FA2 fallback alone (logged, counted),
  and the sequences next to it keep IsoExec's kernel and the bits they have in a call of their own.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires an SM90 GPU")

D = 256
SCALE = 0.0625


@pytest.fixture
def det():
    from isoexec.ops.attention.gqa_sm90 import ops

    ops.require_deterministic_backward(True)
    was = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    ops.BACKWARD_PATHS.clear()
    yield ops
    torch.use_deterministic_algorithms(was)
    ops.require_deterministic_backward(False)


def _a(xs):
    return torch.tensor(xs, dtype=torch.int32, device="cuda")


def _inputs(T, hq=6, hk=1, seed=321):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda h: torch.randn(T, h, D, device="cuda", generator=g).to(torch.bfloat16)  # noqa: E731
    return r(hq), r(hk), r(hk), r(hq)


def _step(core, q, k, v, dout, *cu_and_max):
    leaves = [t.clone().requires_grad_() for t in (q, k, v)]
    o = core(*leaves, *cu_and_max, SCALE)
    o.backward(dout)
    return o.detach(), [t.grad for t in leaves]


def _ref_grads(q, k, v, dout, spans):
    """float64 SDPA per (query span, key span), queries right-aligned to their keys."""
    hq, hk = q.shape[1], k.shape[1]
    leaves = [t.double().requires_grad_() for t in (q, k, v)]
    qq, kk, vv = leaves
    outs = []
    for qs, qe, ks, ke in spans:
        nq, nk = qe - qs, ke - ks
        mask = torch.arange(nk, device="cuda")[None, :] <= torch.arange(nq, device="cuda")[:, None] + nk - nq
        outs.append(torch.nn.functional.scaled_dot_product_attention(
            qq[qs:qe].transpose(0, 1), kk[ks:ke].transpose(0, 1).repeat_interleave(hq // hk, 0),
            vv[ks:ke].transpose(0, 1).repeat_interleave(hq // hk, 0), attn_mask=mask, scale=SCALE).transpose(0, 1))
    torch.cat(outs).backward(dout.double())
    return [t.grad for t in leaves]


def _rel(x, y):
    return ((x.double() - y).norm() / y.norm()).item()


def test_aliased_views_with_different_boundaries_are_different_sequences(det):
    from isoexec.ops.attention.gqa_sm90.integration import trainer_core_qk

    n = 128
    q, k, v, dout = _inputs(n)
    base = _a([0, 32, 128, 64, 7, 13, 128])
    cq, ck = base[:3], base[::3]  # [0, 32, 128] and [0, 64, 128]: one data pointer, two sets of sequences
    assert cq.data_ptr() == ck.data_ptr() and not torch.equal(cq, ck)
    o1, g1 = _step(trainer_core_qk, q, k, v, dout, cq, ck, n, n)
    o2, g2 = _step(trainer_core_qk, q, k, v, dout, cq.clone(), ck.contiguous(), n, n)
    assert torch.equal(o1, o2)
    for x, y in zip(g1, g2):
        assert torch.equal(x, y)
    ref = _ref_grads(q, k, v, dout, [(0, 32, 0, 64), (32, 128, 64, 128)])
    for name, x, y in zip("qkv", g1, ref):
        assert _rel(x, y) < 1e-2, f"d{name} relative L2 error {_rel(x, y)} against float64"
    assert [p for p, _ in det.BACKWARD_PATHS] == ["fa2"]  # neither sequence has equal query and key lengths


def test_a_strided_boundary_view_runs_the_backward_the_forward_ran(det):
    from isoexec.ops.attention.gqa_sm90.integration import trainer_core

    n = 128
    q, k, v, dout = _inputs(n)
    strided = _a([0, 42, 64, 42, 128])[::2]  # [0, 64, 128], stride 2
    o1, g1 = _step(trainer_core, q, k, v, dout, strided, n // 2)
    o2, g2 = _step(trainer_core, q, k, v, dout, strided.contiguous(), n // 2)
    assert torch.equal(o1, o2)
    for x, y in zip(g1, g2):
        assert torch.equal(x, y)


@pytest.mark.parametrize("hq", [6, 4, 1])
def test_distinct_equal_boundaries_take_the_one_tensor_bits(det, hq):
    from isoexec.ops.attention.gqa_sm90.integration import trainer_core, trainer_core_qk

    n = 128
    q, k, v, dout = _inputs(2 * n, hq=hq)
    cu = _a([0, n, 2 * n])
    o1, g1 = _step(trainer_core, q, k, v, dout, cu, n)
    det.BACKWARD_PATHS.clear()
    o2, g2 = _step(trainer_core_qk, q, k, v, dout, _a([0, n, 2 * n]), _a([0, n, 2 * n]), n, n)
    assert torch.equal(o1, o2)
    for name, x, y in zip("qkv", g1, g2):
        assert torch.equal(x, y), f"d{name}: {torch.count_nonzero(x != y).item()} elements differ"
    assert set(det.BACKWARD_PATHS) == {("iso", det.ISO_REASON)}


def test_a_key_prefix_is_an_explicit_logged_fallback_for_its_sequence_alone(det, caplog):
    from isoexec.ops.attention.gqa_sm90.integration import trainer_core, trainer_core_qk

    q, k, v, dout = _inputs(96 + 200)
    kk, vv = (torch.cat((t[:32], t)) for t in (k, v))  # 32 prefix keys for the first sequence
    leaves = [t.clone().requires_grad_() for t in (q, kk, vv)]
    with caplog.at_level("WARNING"):
        # queries [32, 64, 200], keys [32 + 32, 64, 200]: equal maxima, so only the boundary values tell them apart
        trainer_core_qk(*leaves, _a([0, 32, 96, 296]), _a([0, 64, 128, 328]), 200, 200, SCALE).backward(dout)
    assert dict(det.BACKWARD_PATHS) == {("fa2", det.PREFIX_REASON): 1, ("iso", det.ISO_REASON): 1}
    assert sum("FA2 deterministic" in r.message for r in caplog.records) == 1
    grads = [t.grad for t in leaves]
    ref = _ref_grads(q, kk, vv, dout, [(0, 32, 0, 64), (32, 96, 64, 128), (96, 296, 128, 328)])
    for name, x, y in zip("qkv", grads, ref):
        assert _rel(x, y) < 1e-2, f"d{name} relative L2 error {_rel(x, y)} against float64"
    # The two sequences without a prefix: the bits of a call that holds only them (what CP=1 runs for them).
    _, alone = _step(trainer_core, q[32:], k[32:], v[32:], dout[32:], _a([0, 64, 264]), 200)
    for name, x, y, lo in zip("qkv", grads, alone, (32, 64, 64)):
        assert torch.equal(x[lo:], y), f"d{name} of the prefix-free sequences depends on the prefixed one"


def test_the_backward_path_is_a_function_of_the_boundary_values(det):
    """Per sequence, and the same whichever tensors carry the values (backward_runs is the whole decision)."""
    assert det.backward_runs((0, 32, 96, 296), (0, 64, 128, 328)) == [("fa2", 0, 1), ("iso", 1, 3)]
    assert det.backward_runs((0, 8, 16), (0, 8, 16)) == [("iso", 0, 2)]
    assert det.backward_runs((0, 8, 16, 24), (0, 8, 20, 28)) == [("iso", 0, 1), ("fa2", 1, 2), ("iso", 2, 3)]
    with pytest.raises(ValueError, match="query sequences"):
        det.backward_runs((0, 8), (0, 8, 16))
    base = _a([0, 32, 128, 64, 7, 13, 128])
    assert det.boundary_values(base[:3], base[::3]) == ((0, 32, 128), (0, 64, 128))
    assert not det.same_boundaries(base[:3], base[::3]) and det.same_boundaries(base[:3], _a([0, 32, 128]))


def test_declared_boundaries_choose_the_kernel_without_a_device_read(det, monkeypatch):
    """A context-parallel plan declares the host values of the boundary tensors it builds; the per-sequence choice
    then reads no tensor (no synchronization per layer). Undeclared tensors, and a declared tensor written to
    since, are read from the device."""
    from isoexec.ops.attention.gqa_sm90.integration import trainer_core_qk
    from isoexec.ops.collectives.cp_contiguous import declare_host_boundaries, host_boundaries

    reads = []
    read = det._read_boundaries
    monkeypatch.setattr(det, "_read_boundaries", lambda a, b: reads.append(1) or read(a, b))
    q, k, v, dout = _inputs(96 + 200)
    kk, vv = (torch.cat((t[:32], t)) for t in (k, v))
    qb, kb = [0, 32, 96, 296], [0, 64, 128, 328]
    cq, ck = _a(qb), _a(kb)
    _, plain = _step(trainer_core_qk, q, kk, vv, dout, cq, ck, 200, 200)
    assert len(reads) == 1  # undeclared: one device read, in the forward, kept for the backward
    declare_host_boundaries(cq, qb)
    declare_host_boundaries(ck, kb)
    det.BACKWARD_PATHS.clear()
    _, declared = _step(trainer_core_qk, q, kk, vv, dout, cq, ck, 200, 200)
    assert len(reads) == 1 and dict(det.BACKWARD_PATHS) == {("fa2", det.PREFIX_REASON): 1, ("iso", det.ISO_REASON): 1}
    for x, y in zip(plain, declared):
        assert torch.equal(x, y)
    ck[1] = 64  # written in place: the declaration no longer vouches for the tensor
    assert host_boundaries(ck) is None and host_boundaries(cq) == tuple(qb)
    _step(trainer_core_qk, q, kk, vv, dout, cq, ck, 200, 200)
    assert len(reads) == 2
