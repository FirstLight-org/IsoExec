"""The CPU bit model of the FP8 ``wo_a`` (``woa_fp8_reference``, contract row 23): the vectorized chain equals the
ported tcgen05 K32 step oracle (``tc05_step``) on edge-case operands; ``q_dg`` equals an independent float statement of
DeepGEMM's UE8M0 ceiling with the 2^-22 floor; the scale-factor layouts round-trip."""
import torch

from isoexec.ops.attention.deepseek_v41_cache_sm100 import woa_fp8_reference as R

E4M3_CODES = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn)
E4M3_FINITE = E4M3_CODES[~E4M3_CODES.float().isnan()]


def _edge_operands(shape, gen):
    """E4M3 codes over the whole finite range (subnormals, zeros, -0, 448) plus random UE8M0 bytes, with whole zero
    32-blocks and blocks of a single tiny code."""
    idx = torch.randint(0, E4M3_FINITE.numel(), shape, generator=gen)
    codes = E4M3_FINITE[idx].clone()
    flat = codes.view(-1, 32)
    flat[::7] = E4M3_FINITE[0]                                              # zero blocks
    flat[3::11] = E4M3_FINITE[1]                                            # 2^-9 everywhere
    sf = torch.randint(97, 140, (*shape[:-1], shape[-1] // 32), generator=gen, dtype=torch.uint8)
    return codes, sf


def test_chain_equals_tc05_step_oracle():
    gen = torch.Generator().manual_seed(0)
    T, G, N, K = 5, 2, 24, 1024
    for trial in range(3):
        a, sa = _edge_operands((T, G, K), gen)
        w, sw = _edge_operands((G, N, K), gen)
        if trial == 1:                                                      # realistic magnitudes
            a, sa = R.quantize_per32(torch.randn(T, G, K, generator=gen) * 0.3)
            w, sw = R.quantize_per32(torch.randn(G, N, K, generator=gen) * 0.02)
        if trial == 2:                                                      # accumulator far above later blocks
            sa[..., :4] = 140
            sa[..., 4:] = 98
        fast = R.chain_reference(a, sa, w, sw)
        slow = R.chain_reference(a, sa, w, sw, oracle=True)
        assert torch.equal(fast.view(torch.int32), slow.view(torch.int32)), trial


def _q_dg_statement(z_bf16):
    """sf = smallest 2^e with 448 * 2^e >= amax (exact, from frexp), e >= -22; code = RN-even E4M3 of x / 2^e."""
    T, C = z_bf16.shape
    x = z_bf16.double().view(T, C // 32, 32)
    amax = x.abs().amax(-1)
    mant, ex = torch.frexp(amax)                                            # amax = mant * 2^ex, mant in [0.5, 1)
    e = torch.where(mant > 0.875, ex - 7, ex - 8).to(torch.int64) - 1      # ceil(log2(amax / 448))
    e = torch.where(amax > 0, e, torch.full_like(e, -22)).clamp(min=-22)
    v = x * torch.exp2(-e.double())[..., None]
    assert bool((v.abs() <= 448).all())
    return v.float().to(torch.float8_e4m3fn).view(T, C), (e + 127).to(torch.uint8)


def test_q_dg_equals_float_statement():
    gen = torch.Generator().manual_seed(1)
    rows = []
    rows.append(torch.randn(64, 1024, generator=gen) * torch.exp(torch.empty(64, 1).uniform_(-25, 25, generator=gen)))
    b = torch.randn(8, 1024, generator=gen)
    b[0] = 0
    b[1] = -0.0
    b[2].view(32, 32)[:, 5] = (448 * 2.0 ** torch.arange(-20, 12)).float()        # amax exactly 1.75 * 2^k: no carry
    b[3].view(32, 32)[:, 9] = (1.7578125 * 2.0 ** torch.arange(-20, 12)).float()  # one BF16 ulp above: carry
    b[4] *= 1e-8                                                            # below the 1e-4 floor
    b[5, :32] = 2.0 ** -130                                                 # BF16 subnormals
    b[6] *= 1e30
    rows.append(b)
    z = torch.cat(rows).to(torch.bfloat16)
    codes, sf = R.q_dg(z)
    ref_codes, ref_sf = _q_dg_statement(z)
    assert torch.equal(sf, ref_sf)
    assert torch.equal(codes.view(torch.uint8), ref_codes.view(torch.uint8))
    assert int(sf[2 * 0 + 64, 0]) == 105 and int(codes.view(torch.uint8)[65, 0]) == 0x80   # floor; -0 kept


def test_layouts_round_trip():
    gen = torch.Generator().manual_seed(2)
    for T in (1, 5, 128, 300):
        b = torch.randint(0, 256, (T, 256), generator=gen, dtype=torch.uint8)
        words = R.pack_128x4(b, fill=0xAB)
        assert words.shape == ((T + 127) // 128, 64, 128) and words.is_contiguous()
        assert torch.equal(R.unpack_128x4(words, T), b)
        # the 128x4 word of (row r, SF column s) is word (r / 128, s / 4, (r % 32) * 4 + (r % 128) / 32), byte s % 4
        r, s = T - 1, 201
        wb = words.view(torch.uint8).view(words.shape[0], 64, 128, 4)
        assert int(wb[r // 128, s // 4, (r % 32) * 4 + (r % 128) // 32, s % 4]) == int(b[r, s])
        act = torch.randint(0, 256, (T, 8, 128), generator=gen, dtype=torch.uint8)
        packed = R.pack_act_sf(act)
        assert packed.shape == (T, 8, 32) and packed.stride() == (1, 32 * R.tma_aligned(T), R.tma_aligned(T))
        assert torch.equal(R.unpack_mn_major(packed), act)
    sf = torch.randint(0, 256, (2 * 1024 // 32, 128), generator=gen, dtype=torch.uint8)
    rows = R.weight_row_sf(sf, 2)
    assert rows.shape == (2, 1024, 128) and torch.equal(rows[1, 37], sf[32 + 1])
    words = R.pack_mn_major(rows)
    assert words.shape == (2, 1024, 32) and words.stride() == (32 * 1024, 1, 1024)
    assert torch.equal(R.unpack_mn_major(words), rows)


def test_reference_rows_are_independent():
    gen = torch.Generator().manual_seed(4)
    a, sa = R.quantize_per32(torch.randn(6, 2, 256, generator=gen))
    w, sw = R.quantize_per32(torch.randn(2, 128, 256, generator=gen) * 0.05)
    z, s = R.woa_fp8_reference(a, sa, w, sw)
    z1, s1 = R.woa_fp8_reference(a[4:5], sa[4:5], w, sw)
    assert torch.equal(z[4:5].view(torch.uint8), z1.view(torch.uint8)) and torch.equal(s[4:5], s1)
