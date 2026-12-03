"""CPU gates of the low-bit attention backward's host pieces (``ops.attention_lowbit``'s ``_LowbitOutFn``):

* ``q_rope_fma`` (the leaf's FMA-form query RoPE, recomputed for the sparse-attention backward) == dsa_sm100's
  ``lowbit_reference.q_rope_fma`` bit for bit (an independent numpy statement);
* ``lowbit_out_bf16`` decodes the leaf's output pair (``alloc_lowbit_out``'s layout, ``lowbit_reference.pack_out``'s
  byte order) to the head-major values code x 2^(e - 127), exactly;
* ``woa_weight_deq`` is the decode of the bytes ``woa_fp8_weight`` feeds ``fp8_einsum``, head-major."""
import numpy as np
import torch

from isoexec.ops.attention.deepseek_v41_cache_sm100 import ops
from isoexec.ops.attention.dsa_sm100 import lowbit_reference as L


def test_q_rope_fma_equals_the_leaf_reference():
    g = torch.Generator().manual_seed(0)
    R, H, P = 37, 16, 200
    q = (torch.randn(R, H, 512, generator=g) * torch.logspace(-3, 3, R)[:, None, None]).bfloat16()
    q[0, 0, 448:452] = torch.tensor([0.0, -0.0, 1e-30, -3e38]).bfloat16()
    ang = torch.rand(P, 32, generator=g, dtype=torch.float64) * 2 * np.pi
    table = (torch.cos(ang).float(), torch.sin(ang).float())
    pos = torch.randint(0, P, (R,), generator=g, dtype=torch.int32)
    got = ops.q_rope_fma(q, table, pos)
    want = L.q_rope_fma(q.float().numpy(), table[0][pos.long()].numpy(), table[1][pos.long()].numpy())
    assert torch.equal(got.float().view(torch.int32), torch.from_numpy(want).view(torch.int32))
    assert torch.equal(got[..., :448], q[..., :448])


def test_lowbit_out_decode_layout():
    g = torch.Generator().manual_seed(1)
    R, H = 5, 32
    G = H // 8
    codes = torch.randint(0, 256, (R, H, 512), generator=g, dtype=torch.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0                                          # no NaN codes
    sfb = torch.randint(100, 140, (R, H, 16), generator=g, dtype=torch.uint8)
    data = torch.empty((R, G, 4096), dtype=torch.uint8)
    scale = torch.empty((G, 32, R), dtype=torch.int32).permute(2, 0, 1)          # MN-major, as alloc_lowbit_out
    for r in range(R):
        q, s = L.pack_out(codes[r].numpy(), sfb[r].numpy())
        data[r] = torch.from_numpy(q)
        scale[r] = torch.from_numpy(np.ascontiguousarray(s)).view(torch.int32).view(G, 32)
    got = ops.lowbit_out_bf16(data.view(torch.float8_e4m3fn), scale)
    vals = codes.view(torch.float8_e4m3fn).double() * torch.exp2(sfb.double() - 127).repeat_interleave(32, -1)
    want = vals.view(R, G, 8 * 512).transpose(0, 1)                             # head-major [G, R, 8 * 512]
    assert torch.equal(got.double(), want)


def test_woa_weight_deq_is_the_einsum_operand_decoded():
    from types import SimpleNamespace

    from isoexec.ops.attention.deepseek_v41_cache_sm100.tests import _harness as h
    cfg = h.native_cfg(heads=16)
    g = torch.Generator().manual_seed(2)
    G, Ro, hg, D = cfg.o_groups, cfg.o_lora_rank, cfg.num_attention_heads // cfg.o_groups, cfg.head_dim
    wa = SimpleNamespace(weight=(torch.randn(G * Ro, hg * D, generator=g) * 0.05).bfloat16())
    m = SimpleNamespace(wo_a=wa)
    deq = ops.woa_weight_deq(m, lambda holder: holder.weight, cfg, G)
    codes, sf = ops._e4m3_blocks_32x32(wa.weight)
    want = codes.double() * torch.exp2(sf.double() - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    assert torch.equal(deq.double(), want)
    assert (deq.double() - wa.weight.double()).abs().max() > 0                  # a requantized (non-FP8) master
