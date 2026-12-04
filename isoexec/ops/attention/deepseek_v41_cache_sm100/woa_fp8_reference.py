"""CPU bit model of the V4.1 attention's FP8 ``wo_a`` (docs/v41-native-precision.md, contract row 23).

``z = fp8_einsum("bhr,hdr->bhd", (a, sfa), (w, sfw), (z, sfz), recipe=(1, 1, 32), use_128x4_sfd_layout=True)``
on SM100 (DeepGEMM ``sm100_fp8_fp4_gemm_1d1d``, the vendored copy in ``isoexec/ops/_vendor/deep_gemm`` and vLLM 0.33's
bundled DeepGEMM 2.8.1) is, per output (t, g, n):

1. one tcgen05 ``kind::mxf8f6f4.block_scale`` chain over K = 4096 in 32-blocks, ascending K of the given (permuted)
   A layout, the first step from +0, the activation's UE8M0 per (row, 32-block) times the weight's UE8M0 per
   (row, 32-block) (the checkpoint's 32x32 block scales broadcast to rows);
2. the FP32 accumulator rounded once to BF16 (RN);
3. DeepGEMM's ``q_dg`` quantizer (``CastToFP8WithClamp`` without clamping, 2.8.1's ``QuantizeToFP8``) per row and
   32 consecutive columns of the flattened ``[T, G * 1024]`` output: ``amax`` of the BF16 values (in BF16),
   ``sf_exp = get_ue8m0_sf_exp(amax)`` (the exact ceiling of ``amax / 448``, exponent floored at 2^-22), codes
   ``e4m3_satfinite(bf16(x) * bf16(2^-e))`` (RN); the SF bytes in the 128x4 tiled layout (``wo_b``'s MXFP8 input).

The K32 step is ``tc05_step`` below, ported from ``isoexec/ops/mm/checkpoint_tc_sm100/reference.py`` (IsoExec, the
``checkpoint_tc_sm100`` package, lines 58-69; its README "Arithmetic" states the fit and its bitwise verification on
B200)::

    D_out = RZ32( T(D_in) + sum_k T(p_k) ),   T(x) = trunc_toward_zero(x / 2^(E-25)) * 2^(E-25)
    p_k   = a_k * b_k * 2^(sa + sb)
    E     = max( floor(log2|D_in|) (if D_in != 0), max_k ef(a_k) + ef(b_k) + sa + sb over nonzero p_k )

``chain_reference`` evaluates the same step for every output at once without materializing float64 products: the
exact 32-term sum is a float64 matmul (every partial sum of 32 E4M3 x E4M3 products is exact in float64), and only the
products below the 25-bit window (``ef(a) + ef(b) < E - sa - sb - 19``) get their truncation remainder subtracted.
``tests/test_woa_fp8_cpu.py`` checks it against ``tc05_step`` step by step.
"""
from __future__ import annotations

import torch

K_BLOCK = 32
_TRUNC_BITS = 25
_ZERO_EF = -64          # int8 exponent field of a zero operand: any sum with it is < -50


# ----------------------------------------------------------------------------------------------------------------------
# The tcgen05 K32 step oracle (ported from isoexec/ops/mm/checkpoint_tc_sm100/reference.py, rz32 / _floor_log2 /
# exponent_field / tc05_step, with leading batch dimensions allowed)
# ----------------------------------------------------------------------------------------------------------------------

def rz32(s: torch.Tensor) -> torch.Tensor:
    """Round float64 toward zero to FP32 (finite results). A zero result -- exact, or a magnitude
    truncated below the smallest subnormal -- is +0 (observed on B200)."""
    r = s.float()
    over = r.double().abs() > s.abs()
    r = torch.where(over, torch.nextafter(r, torch.zeros_like(r)), r)
    return torch.where(r == 0, torch.zeros_like(r), r)


def _floor_log2(t: torch.Tensor) -> torch.Tensor:
    _, ex = torch.frexp(t)
    return ex.to(torch.int64) - 1


def exponent_field(x: torch.Tensor) -> torch.Tensor:
    """E4M3 operand exponent with subnormals pinned to -6; undefined for zeros (masked by caller)."""
    return torch.clamp(_floor_log2(x), min=-6)


def tc05_step(d_in, a, b, ea, eb, scale_exp):
    """One K32 step for every output: d_in [..., M, N] float64 (FP32 values); a [..., M, 32], b [..., N, 32] float64
    codes; ea [..., M, 32], eb [..., N, 32] exponent fields; scale_exp [..., M, N] int64 (0 for unscaled)."""
    p = a[..., :, None, :] * b[..., None, :, :] * torch.pow(2.0, scale_exp.double())[..., None]
    pe = ea[..., :, None, :] + eb[..., None, :, :] + scale_exp[..., None]
    pe = torch.where(p != 0, pe, torch.full_like(pe, -(1 << 20)))
    de = torch.where(d_in != 0, _floor_log2(d_in), torch.full_like(scale_exp, -(1 << 20)))
    e = torch.maximum(de, pe.max(-1).values)
    e = torch.where(e < -(1 << 19), torch.zeros_like(e), e)       # all terms zero: any lsb
    lsb = torch.pow(2.0, (e - _TRUNC_BITS).double())
    s = torch.trunc(d_in / lsb) * lsb + (torch.trunc(p / lsb[..., None]) * lsb[..., None]).sum(-1)
    return rz32(s).double()


# ----------------------------------------------------------------------------------------------------------------------
# The chain, evaluated for all outputs
# ----------------------------------------------------------------------------------------------------------------------

def _e4m3_fields(codes64: torch.Tensor) -> torch.Tensor:
    """int8 exponent fields of float64 E4M3 values, zeros -> ``_ZERO_EF``."""
    ef = exponent_field(torch.where(codes64 != 0, codes64, torch.ones_like(codes64)))
    return torch.where(codes64 != 0, ef, torch.full_like(ef, _ZERO_EF)).to(torch.int8)


def fast_step(d_in, a, b, fa, fb, scale_exp):
    """``tc05_step`` (same arguments, int8 exponent fields with zeros at ``_ZERO_EF``) without float64 products:
    exact matmul sum minus the truncation remainders of the products below the window."""
    pe = fa[..., :, None, :] + fb[..., None, :, :]                           # int8 [..., M, N, 32]
    pmax = pe.amax(-1).to(torch.int64)
    any_p = pmax > -50
    de = torch.where(d_in != 0, _floor_log2(d_in), torch.full_like(scale_exp, -(1 << 20)))
    e = torch.maximum(de, torch.where(any_p, pmax + scale_exp, torch.full_like(scale_exp, -(1 << 20))))
    e = torch.where(e < -(1 << 19), torch.zeros_like(e), e)
    x = torch.matmul(a, b.transpose(-1, -2))                                 # exact float64 sum of the 32 products
    # products below the window: ef(a) + ef(b) < E - scale - 19 (unscaled lsb 2^(E - scale - 25))
    thr = (e - scale_exp - (_TRUNC_BITS - 6)).clamp(-100, 100).to(torch.int8)
    trunc_mask = (pe < thr[..., None]) & (pe > -50)
    if bool(trunc_mask.any()):
        idx = trunc_mask.nonzero(as_tuple=True)
        lead, (mi, ni, ki) = idx[:-3], idx[-3:]
        p = a[(*lead, mi, ki)] * b[(*lead, ni, ki)]
        lsbu = torch.pow(2.0, (e - scale_exp - _TRUNC_BITS)[(*lead, mi, ni)].double())
        corr = torch.zeros_like(x)
        corr.index_put_((*lead, mi, ni), p - torch.trunc(p / lsbu) * lsbu, accumulate=True)
        x = x - corr
    lsb = torch.pow(2.0, (e - _TRUNC_BITS).double())
    s = torch.trunc(d_in / lsb) * lsb + torch.ldexp(x, scale_exp.double())
    return rz32(s).double()


def chain_reference(a_codes: torch.Tensor, a_sf: torch.Tensor, w_codes: torch.Tensor, w_sf: torch.Tensor,
                    *, oracle: bool = False) -> torch.Tensor:
    """FP32 accumulators [T, G, N] of ``bhr,hdr->bhd``.

    a_codes: E4M3 [T, G, K]; a_sf: UE8M0 bytes (uint8) [T, G, K / 32]; w_codes: E4M3 [G, N, K]; w_sf: UE8M0 bytes
    (uint8) [G, N, K / 32], one per weight row and 32-block. ``oracle=True`` runs ``tc05_step`` (slow, small shapes).
    """
    T, G, K = a_codes.shape
    assert w_codes.shape[0] == G and w_codes.shape[2] == K and K % K_BLOCK == 0
    a64 = a_codes.cpu().float().double().transpose(0, 1).contiguous()        # [G, T, K]
    w64 = w_codes.cpu().float().double().contiguous()                        # [G, N, K]
    sa = a_sf.cpu().to(torch.int64).transpose(0, 1) - 127                    # [G, T, K / 32]
    sb = w_sf.cpu().to(torch.int64) - 127                                    # [G, N, K / 32]
    if oracle:
        fa, fb = exponent_field(a64), exponent_field(w64)
    else:
        fa, fb = _e4m3_fields(a64), _e4m3_fields(w64)
    d = torch.zeros(G, T, w64.shape[1], dtype=torch.float64, device="cpu")
    step = tc05_step if oracle else fast_step
    for j in range(K // K_BLOCK):
        s = slice(K_BLOCK * j, K_BLOCK * (j + 1))
        scale = sa[:, :, j, None] + sb[:, None, :, j]
        d = step(d, a64[..., s].contiguous(), w64[..., s].contiguous(), fa[..., s].contiguous(),
                 fb[..., s].contiguous(), scale)
    return d.float().transpose(0, 1).contiguous()


# ----------------------------------------------------------------------------------------------------------------------
# q_dg: DeepGEMM's FP8 output epilogue on the BF16-rounded accumulator
# ----------------------------------------------------------------------------------------------------------------------

def ue8m0_sf_exp(amax_bf16: torch.Tensor) -> torch.Tensor:
    """DeepGEMM ``math::get_ue8m0_sf_exp<float_e4m3_t>`` on BF16 ``amax`` (>= 0): the biased exponent of the smallest
    power of two >= amax / 448 (carry of the mantissa past 1.75), floored at 105 (2^-22, the 1e-4 clamp)."""
    bits = amax_bf16.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    rounded = (bits + 0x7F - 0x60) >> 7
    return torch.clamp(rounded, min=105 + 8) - 8


def q_dg(z_bf16: torch.Tensor):
    """BF16 [T, C] (C a multiple of 32) -> (E4M3 codes [T, C], UE8M0 bytes uint8 [T, C / 32])."""
    T, C = z_bf16.shape
    x = z_bf16.view(T, C // 32, 32)
    amax = x.abs().amax(-1)                                                  # BF16 max of BF16 magnitudes
    e = ue8m0_sf_exp(amax)
    sf_inv = torch.exp2((127 - e).float())                                   # bf16(2^(127 - e)), a power of two
    v = (x.float() * sf_inv[..., None]).clamp(-448.0, 448.0)               # exact product; satfinite
    codes = v.to(torch.float8_e4m3fn).view(T, C)
    return codes, e.to(torch.uint8)


def woa_fp8_reference(a_codes, a_sf, w_codes, w_sf, *, oracle: bool = False):
    """The FP8 ``wo_a``: (codes E4M3 [T, G, N], SF bytes uint8 [T, G * N / 32]) on CPU."""
    acc = chain_reference(a_codes, a_sf, w_codes, w_sf, oracle=oracle)
    T, G, N = acc.shape
    codes, sf = q_dg(acc.to(torch.bfloat16).view(T, G * N))
    return codes.view(T, G, N), sf


# ----------------------------------------------------------------------------------------------------------------------
# Scale-factor layouts (DeepGEMM's packed UE8M0 int32 words; byte j of a word = SF column 4w + j)
# ----------------------------------------------------------------------------------------------------------------------

def tma_aligned(mn: int) -> int:
    """DeepGEMM ``get_tma_aligned_size(mn, 4)``: 16-byte aligned int32 count."""
    return (mn + 3) // 4 * 4


def pack_mn_major(sf_bytes: torch.Tensor) -> torch.Tensor:
    """uint8 [B, MN, S] (S % 4 == 0) -> int32 [B, MN, S / 4], MN-major (stride 1 along MN), TMA-aligned: the layout
    DeepGEMM's ``get_mn_major_tma_aligned_packed_ue8m0_tensor`` produces (vLLM's weight SF of ``wo_a``)."""
    B, MN, S = sf_bytes.shape
    words = sf_bytes.contiguous().view(torch.int32)                          # [B, MN, S / 4], byte j = column 4w + j
    out = torch.zeros((B, S // 4, tma_aligned(MN)), dtype=torch.int32, device=sf_bytes.device)
    out[:, :, :MN] = words.transpose(1, 2)
    return out.transpose(1, 2)[:, :MN]


def unpack_mn_major(sf_words: torch.Tensor) -> torch.Tensor:
    """int32 [..., MN, W] (any strides) -> uint8 [..., MN, 4 W]."""
    return sf_words.contiguous().view(torch.uint8)


def pack_act_sf(sf_bytes: torch.Tensor) -> torch.Tensor:
    """uint8 [T, G, K / 32] -> int32 [T, G, K / 128] with T stride 1 (``alloc_mega_attn_output``'s layout)."""
    T, G, S = sf_bytes.shape
    words = sf_bytes.contiguous().view(torch.int32)                          # [T, G, S / 4]
    out = torch.zeros((G, S // 4, tma_aligned(T)), dtype=torch.int32, device=sf_bytes.device)
    out[:, :, :T] = words.permute(1, 2, 0)
    return out.permute(2, 0, 1)[:T]


def weight_row_sf(block_sf: torch.Tensor, groups: int, n: int = 1024) -> torch.Tensor:
    """Checkpoint UE8M0 32x32 block scales [groups * n / 32, K / 32] (float8_e8m0fnu or uint8) -> per-row bytes
    uint8 [groups, n, K / 32] (each block row broadcast to its 32 weight rows)."""
    b = block_sf.contiguous().view(torch.uint8).view(groups, n // 32, -1)
    return b.repeat_interleave(32, dim=1)


def unpack_128x4(sf_words: torch.Tensor, rows: int) -> torch.Tensor:
    """int32 [ceil(T / 128), C / 128, 128] (128x4 tiled) -> uint8 [rows, C / 32] (rows <= T, real rows only)."""
    tiles, nw, _ = sf_words.shape
    b = sf_words.contiguous().view(torch.uint8).view(tiles, nw, 32, 4, 4)   # [tile, word col, r % 32, r / 32 % 4, byte]
    b = b.permute(0, 3, 2, 1, 4).reshape(tiles * 128, nw * 4)               # row = tile * 128 + (r / 32 % 4) * 32 + r % 32
    return b[:rows]


def pack_128x4(sf_bytes: torch.Tensor, fill: int = 0) -> torch.Tensor:
    """uint8 [T, C / 32] -> int32 [ceil(T / 128), C / 128, 128] in the 128x4 tiled layout (padded rows = ``fill``)."""
    T, S = sf_bytes.shape
    tiles = (T + 127) // 128
    full = torch.full((tiles * 128, S), fill, dtype=torch.uint8, device=sf_bytes.device)
    full[:T] = sf_bytes
    b = full.view(tiles, 4, 32, S // 4, 4).permute(0, 3, 2, 1, 4).contiguous()
    return b.view(torch.int32).view(tiles, S // 4, 128)


# ----------------------------------------------------------------------------------------------------------------------
# Test inputs
# ----------------------------------------------------------------------------------------------------------------------

def quantize_per32(x: torch.Tensor):
    """Float [..., K] -> (E4M3 codes [..., K], UE8M0 bytes uint8 [..., K / 32]): per 32 consecutive values,
    ``e = ceil(log2(max(amax, 1e-4) / 448))`` and ``code = e4m3_satfinite(x * 2^-e)`` -- realistic operands for the
    tests (the attention output's cast, contract row 22h, without its softmax factor)."""
    shape = x.shape
    v = x.float().reshape(*shape[:-1], shape[-1] // 32, 32)
    amax = v.abs().amax(-1).clamp(min=1e-4).double()
    mant, ex = torch.frexp(amax)                                            # amax = mant * 2^ex, mant in [0.5, 1)
    e = ex.to(torch.int64) - 9 + (mant > 0.875).to(torch.int64)             # ceil(log2(amax / 448))
    codes = (v * torch.exp2(-e.float())[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return codes.reshape(shape), (e + 127).to(torch.uint8)
