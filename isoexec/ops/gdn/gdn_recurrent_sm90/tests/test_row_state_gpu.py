"""The row-addressed recurrent state (SGLang) == the vLLM native-state pool == the trainer forward, bitwise.

The same chunked prefill and decode schedule runs through ``RecurrentRowsGDN.prefill_rows/decode_rows`` (rows the
host names, slot_in/slot_out routing, padded decode lanes) and through ``RecurrentGDN.prefill/decode`` on vLLM-layout
mamba pages; outputs and every state row must match bit for bit. The vLLM pool equals the trainer's forward
(``test_engine_parity_gpu.py``), so the row API does too.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops._testing import bitwise_equal

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="the sm90 GDN family is sm_90a only",
)

DEV = "cuda"
D = 128
HK, HV = 8, 24  # one TP2 rank of Qwen3.8-27B's GDN (16 k-heads / 48 v-heads over TP2), the SGLang engine's
W = 4


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    monkeypatch.setenv("ISOEXEC_GDN_KERNEL", "recurrent")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_KERNELS", "1")
    monkeypatch.setenv("ISOEXEC_GDN_NATIVE_STATE", "1")
    monkeypatch.setenv("ISOEXEC_GDN_CHUNKED_PREFILL", "1")
    monkeypatch.setenv("ISOEXEC_GDN_CPR_MIN_PAGES", "0")
    monkeypatch.delenv("ISOEXEC_GDN_CPR_APC", raising=False)


def _inputs(lens, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    T = sum(lens)
    r = lambda *s: torch.randn(*s, generator=g, device=DEV, dtype=torch.float32).to(torch.bfloat16)  # noqa: E731
    dim = (2 * HK + HV) * D
    x = r(T, dim)
    a, b = r(T, HV), r(T, HV)
    A_log = (torch.randn(HV, generator=g, device=DEV) * 0.5).to(torch.bfloat16)
    dt_bias = torch.randn(HV, generator=g, device=DEV).to(torch.bfloat16)
    w = (torch.randn(dim, W, generator=g, device=DEV) * 0.5).to(torch.bfloat16)
    return x, a, b, A_log, dt_bias, w


def _vllm_pool(blocks, x, A_log, dt_bias, w):
    from isoexec.ops.gdn.gdn_recurrent_sm90.engine_state import build_recurrent_sm90_gdn

    ssm = torch.zeros(blocks, HV, D, D, device=DEV, dtype=torch.float32)
    conv = torch.zeros(blocks, W - 1, x.shape[1], device=DEV, dtype=torch.bfloat16).transpose(-1, -2)
    return build_recurrent_sm90_gdn(
        max_num_seqs=blocks, chunk_size=64, ssm_state=ssm, conv_state=conv, conv_weight=w, conv_bias=None,
        A_log=A_log, dt_bias=dt_bias, num_k_heads=HK, head_k_dim=D, num_v_heads=HV, head_v_dim=D,
        activation="silu", dtype=torch.bfloat16, device=DEV)


def _row_pool(capacity, x, A_log, dt_bias, w):
    from isoexec.ops import gdn

    return gdn.build_row_pool(
        max_num_seqs=capacity, slot_map_hint=capacity + 1, chunk_size=64, conv_weight=w, conv_bias=None,
        A_log=A_log, dt_bias=dt_bias, num_k_heads=HK, head_k_dim=D, num_v_heads=HV, head_v_dim=D,
        activation="silu", dtype=torch.bfloat16, device=DEV)


def test_rows_equal_vllm_native_state_bitwise():
    lens, n_decode, split = [150, 70], 7, [64, 33]
    x, a, b, A_log, dt_bias, w = _inputs(lens, seed=5)
    vpool = _vllm_pool(16, x, A_log, dt_bias, w)
    rpool = _row_pool(15, x, A_log, dt_bias, w)
    slots_cpu = [5, 11]
    slots = torch.tensor(slots_cpu, dtype=torch.int32, device=DEV)
    starts = [0, lens[0]]
    out_v = torch.full((sum(lens), HV, D), float("nan"), device=DEV, dtype=torch.bfloat16)
    out_r = out_v.clone()
    bounds = [[0, split[i], lens[i] - n_decode] for i in range(2)]
    for call in range(2):
        spans = [(starts[i] + bounds[i][call], starts[i] + bounds[i][call + 1]) for i in range(2)]
        qsl = [0]
        for lo, hi in spans:
            qsl.append(qsl[-1] + hi - lo)
        cat = lambda t: torch.cat([t[lo:hi] for lo, hi in spans]).contiguous()  # noqa: E731
        cu = torch.tensor(qsl, dtype=torch.int32, device=DEV)
        has = torch.tensor([call > 0] * 2, device=DEV)
        with torch.no_grad():
            ov = vpool.prefill(slots, slots_cpu, cat(x), cat(a), cat(b), qsl, has_initial_state=[call > 0] * 2,
                               prefill_query_start_loc=cu)
            orr = rpool.prefill_rows(cat(x), cat(a), cat(b), cu, tuple(qsl), conv_rows=slots, has=has,
                                     slot_in=torch.where(has, slots, torch.full_like(slots, -1)), slot_out=slots)
        for i, (lo, hi) in enumerate(spans):
            out_v[lo:hi] = ov[qsl[i]:qsl[i + 1]]
            out_r[lo:hi] = orr[qsl[i]:qsl[i + 1]]
    # decode with a padded lane (row 0), as a captured SGLang batch carries
    rows_pad = torch.tensor([*slots_cpu, 0], dtype=torch.int32, device=DEV)
    for step in range(n_decode):
        t = torch.tensor([starts[i] + lens[i] - n_decode + step for i in range(2)], device=DEV)
        tp = torch.cat([t, t[:1]])
        with torch.no_grad():
            ov = vpool.decode(slots, x[t].clone(), a[t].contiguous(), b[t].contiguous())
            orr = rpool.decode_rows(rows_pad, x[tp].clone(), a[tp].contiguous(), b[tp].contiguous())
        out_v[t] = ov
        out_r[t] = orr[:2]
        assert bitwise_equal(orr[2], torch.zeros_like(orr[2])), "a padded lane returns the zero row"
    assert bitwise_equal(out_r, out_v), "row API == vLLM native-state pool"
    conv_r, ssm_r = rpool.row_state()
    for s in slots_cpu:
        assert bitwise_equal(ssm_r[s], vpool.ssm_state[s]), f"ssm row {s}"
        assert bitwise_equal(conv_r[s], vpool.conv_state[s]), f"conv row {s}"
    assert not ssm_r[0].any(), "row 0 stays the zero (null) state"


def test_slot_routing_copies_the_state_exactly():
    """slot_in != slot_out (SGLang's tracked extend): the recurrence continues from slot_in into slot_out, the same
    bits as continuing in place."""
    lens = [96]
    x, a, b, A_log, dt_bias, w = _inputs(lens, seed=9)
    p1 = _row_pool(8, x, A_log, dt_bias, w)
    p2 = _row_pool(8, x, A_log, dt_bias, w)
    one = lambda v: torch.tensor([v], dtype=torch.int32, device=DEV)  # noqa: E731
    yes, no = torch.tensor([True], device=DEV), torch.tensor([False], device=DEV)
    cu1 = torch.tensor([0, 64], dtype=torch.int32, device=DEV)
    cu2 = torch.tensor([0, 32], dtype=torch.int32, device=DEV)
    with torch.no_grad():
        for p in (p1, p2):
            p.prefill_rows(x[:64], a[:64], b[:64], cu1, (0, 64), conv_rows=one(3), has=no, slot_in=one(-1),
                           slot_out=one(3))
        o1 = p1.prefill_rows(x[64:], a[64:], b[64:], cu2, (0, 32), conv_rows=one(3), has=yes, slot_in=one(3),
                             slot_out=one(3))
        o2 = p2.prefill_rows(x[64:], a[64:], b[64:], cu2, (0, 32), conv_rows=one(3), has=yes, slot_in=one(3),
                             slot_out=one(6))
    assert bitwise_equal(o1, o2)
    assert bitwise_equal(p1.row_state()[1][3], p2.row_state()[1][6])
