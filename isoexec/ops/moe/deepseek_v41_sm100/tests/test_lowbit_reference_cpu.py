"""The low-bit MoE CPU reference (``lowbit_reference``) on its own: the quantizers' scale rules on hand-made blocks,
rule 2's combine (independent of the top-k slot order), and rows independent of the batch. The kernel's bits against
this reference are gated on the GPU (``test_lowbit_mega_gpu.py``)."""
from __future__ import annotations

import torch

from isoexec.ops.moe.deepseek_v41_sm100 import lowbit_reference as ref
from isoexec.ops.moe.deepseek_v41_sm100.tests import _lowbit_case as C


def _block(amax):
    x = torch.zeros(1, 32)
    x[0, 3], x[0, 5] = amax, -amax / 4
    return x


def test_q_fi_scale_rule():
    codes, e = ref.q_fi(_block(448.0))                  # amax / 448 = 1: e = 127, inverse 1
    assert int(e) == 127 and codes.float()[0, 3] == 448.0
    _, e = ref.q_fi(_block(449.0))                      # just above: rounded up to 128
    assert int(e) == 128
    codes, e = ref.q_fi(torch.zeros(1, 32))             # no floor: e = 0, all codes zero
    assert int(e) == 0 and not codes.float().any()


def test_q_routed_scale_rule():
    codes, e = ref.q_routed(torch.zeros(1, 32))         # zero amax reads as 448: e = 127
    assert int(e) == 127 and not codes.float().any()
    tiny = torch.zeros(1, 32)
    tiny[0, 0] = 1e-39                                  # subnormal amax is flushed, so it reads as 448 too
    assert int(ref.q_routed(tiny)[1]) == 127
    _, e = ref.q_routed(_block(448.0 * 2 ** -130))      # below 2^-126 after the scale: cvt.rp saturates at 0
    assert int(e) == 0


def test_combine_ignores_slot_order():
    T, k, H = 5, 6, 64
    g = torch.Generator().manual_seed(3)
    ids = torch.rand(T, 32, generator=g).topk(k, dim=1).indices
    w = torch.rand(T, k, generator=g) * 1.5
    y = ref.bf16(torch.randn(T, k, H, generator=g) * 4)
    shared = ref.bf16(torch.randn(T, H, generator=g))
    ids[0, 2] = -1                                      # an unused slot
    out = ref.combine(ids, w, y, shared)
    perm = torch.argsort(torch.rand(T, k, generator=g), dim=1)
    out_p = ref.combine(ids.gather(1, perm), w.gather(1, perm), y[torch.arange(T)[:, None], perm], shared)
    assert torch.equal(out.view(torch.int32), out_p.view(torch.int32))
    order = torch.argsort(ids[1])                       # row 1 by hand: ascending ids, FMA chain from +0
    acc = torch.zeros(H)
    for s in order.tolist():
        acc = ref.fma_rn_ftz(w[1, s].expand(H), y[1, s], acc)
    assert torch.equal(out[1].view(torch.int32), ref.bf16(ref.bf16(acc) + shared[1]).view(torch.int32))


def test_rows_independent_of_batch():
    E, K, H, I, T = 8, 4, 128, 64, 6
    ck = C.ckpt(E, H, I, 5, device="cpu")
    x = C.rows(T, H, 6, device="cpu", scale=2.0)
    ids, w = C.routing(T, E, K, 7, device="cpu")
    full, _ = ref.moe(x, ids.long(), w, ck, C.LIMIT)
    part, _ = ref.moe(x[2:4], ids[2:4].long(), w[2:4], ck, C.LIMIT)
    assert full.abs().sum() > 0
    assert torch.equal(full[2:4].view(torch.int32), part.view(torch.int32))
