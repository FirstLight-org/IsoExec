"""Host-side pieces of the low-bit composition (``ops.LOWBIT_RECIPE``), on the CPU.

* ``_e4m3_blocks_32x32`` re-encodes a master decoded from DeepSeek FP8 checkpoint bytes (least power-of-two 32 x 32
  block scales) to exactly those bytes, and any other master to codes x scales within E4M3 rounding;
* ``woa_fp8_weight``'s K permutation is the leaf's output order: the permuted weight against the leaf-ordered activation
  is the module's wo_a against the head-major activation (exact float64 sums of the same products), and a module that
  holds its FP8 checkpoint bytes (``weight`` E4M3 + ``scale`` UE8M0) is used byte for byte;
* ``mxfp8_to_bf16`` is code x 2^(e - 127) exactly, every SF read from its 128x4 tile position.
"""
import types

import torch
from torch import nn

from isoexec.ops.attention.deepseek_v41_cache_sm100 import ops
from isoexec.ops.attention.deepseek_v41_cache_sm100 import woa_fp8_reference as R

G, RK, HG, D = 2, 256, 8, 512


def _cfg():
    return types.SimpleNamespace(o_lora_rank=RK, head_dim=D, num_attention_heads=HG * G, o_groups=G)


def _checkpoint(n, k, seed):
    """Random FP8 checkpoint bytes with least power-of-two scales (each block's max |code| in (224, 448])."""
    g = torch.Generator().manual_seed(seed)
    codes = (torch.randn((n, k), generator=g) * 64).clamp(-448, 448).to(torch.float8_e4m3fn)
    blocks = codes.float().view(n // 32, 32, k // 32, 32)
    peak = blocks.abs().amax(dim=(1, 3))
    fix = torch.where(peak > 224, torch.ones_like(peak), torch.full_like(peak, 448.0) / peak.clamp_min(1e-30))
    codes = (blocks * torch.where(peak > 0, fix, torch.ones_like(fix))[:, None, :, None]).clamp(-448, 448)
    codes = codes.to(torch.float8_e4m3fn).view(n, k)
    scale = torch.randint(110, 125, (n // 32, k // 32), generator=g, dtype=torch.uint8)
    master = (codes.float().view(n // 32, 32, k // 32, 32)
              * torch.exp2(scale.float() - 127)[:, None, :, None]).view(n, k)
    return codes, scale, master


def test_master_reencodes_to_checkpoint_bytes():
    codes, scale, master = _checkpoint(256, 1024, 1)
    got_c, got_s = ops._e4m3_blocks_32x32(master.to(torch.bfloat16))
    assert torch.equal(got_s, scale)
    assert torch.equal(got_c.view(torch.uint8), codes.view(torch.uint8))
    # any master: the decoded values are within E4M3 rounding of it
    w = torch.randn((128, 512), generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    c, s = ops._e4m3_blocks_32x32(w)
    deq = (c.float().view(4, 32, 16, 32) * torch.exp2(s.float() - 127)[:, None, :, None]).view(128, 512)
    assert ((deq - w.float()).abs() <= w.float().abs() / 16 + 2.0 ** -9 * torch.exp2(s.float() - 127)
            .repeat_interleave(32, 0).repeat_interleave(32, 1)).all()


def _module(weight, scale=None):
    m = nn.Module()
    m.wo_a = nn.Module()
    m.wo_a.weight = nn.Parameter(weight, requires_grad=False)
    if scale is not None:
        m.wo_a.scale = nn.Parameter(scale, requires_grad=False)
    return m


def test_k_permutation_is_the_leaf_order():
    codes, scale, master = _checkpoint(G * RK, HG * D, 3)
    mod = _module(master.to(torch.bfloat16))
    w, wsf = ops.woa_fp8_weight(mod, lambda m: m.weight, _cfg(), G)
    assert w.shape == (G, RK, HG * D) and wsf.shape == (G, RK, HG * D // 128) and wsf.stride(1) == 1
    # the same bytes from a module holding its checkpoint bytes
    held = _module(codes, scale.view(torch.float8_e8m0fnu))
    w2, wsf2 = ops.woa_fp8_weight(held, lambda m: (_ for _ in ()).throw(AssertionError("dequant_fn called")), _cfg(), G)
    assert torch.equal(w2.view(torch.uint8), w.view(torch.uint8)) and torch.equal(wsf2, wsf)
    # the decoded permuted weight at leaf K index c*256 + h*32 + j is the master at h*512 + 32c + j
    rows_sf = R.unpack_mn_major(wsf).view(G, RK, HG * D // 32)                # per weight row, per K block
    wdec = (w.float().view(G, RK, -1, 32) * torch.exp2(rows_sf.float() - 127)[..., None]).view(G, RK, HG * D)
    perm = torch.empty(HG * D, dtype=torch.long)
    for h in range(HG):
        for c in range(D // 32):
            for j in range(32):
                perm[c * 256 + h * 32 + j] = h * 512 + 32 * c + j
    assert torch.equal(wdec, master.view(G, RK, HG * D)[..., perm])


def test_trainer_holder_derives_the_operand_per_call():
    """A trainer's wo_a (codes and scale with the BF16 master beside them) gets the engine's operand bytes on each call
    and keeps none; the engine's holder keeps its operand."""
    codes, scale, master = _checkpoint(G * RK, HG * D, 4)
    engine = _module(codes, scale.view(torch.float8_e8m0fnu))
    trainer = _module(codes.clone(), scale.view(torch.float8_e8m0fnu).clone())
    trainer.wo_a.master = nn.Parameter(master.to(torch.bfloat16))

    def no_dequant(m):
        raise AssertionError("dequant_fn called")
    want = ops.woa_fp8_weight(engine, no_dequant, _cfg(), G)
    assert ops.woa_fp8_weight(engine, no_dequant, _cfg(), G)[0] is want[0]
    first = ops.woa_fp8_weight(trainer, no_dequant, _cfg(), G)
    second = ops.woa_fp8_weight(trainer, no_dequant, _cfg(), G)
    assert first[0].data_ptr() != second[0].data_ptr() and "_v41_weight_cache" not in trainer.__dict__
    for got in (first, second):
        assert torch.equal(got[0].view(torch.uint8), want[0].view(torch.uint8)) and torch.equal(got[1], want[1])
        assert got[1].stride() == want[1].stride()


def test_mxfp8_decode_is_exact():
    T, C = 300, 2048
    g = torch.Generator().manual_seed(5)
    z = (torch.randn((T, C), generator=g) * 100).clamp(-448, 448).to(torch.float8_e4m3fn)
    sf = torch.randint(105, 140, (T, C // 32), generator=g, dtype=torch.uint8)
    y = ops.mxfp8_to_bf16(z.view(T, 2, C // 2), R.pack_128x4(sf, fill=0xFF))
    want = (z.float().view(T, C // 32, 32) * torch.exp2(sf.float() - 127)[..., None]).view(T, C)
    assert y.dtype == torch.bfloat16 and torch.equal(y.float(), want)
    e = ops.mxfp8_to_bf16(z[:0].view(0, 2, C // 2), R.pack_128x4(sf[:0]))
    assert e.shape == (0, C)
