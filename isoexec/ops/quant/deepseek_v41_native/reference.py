"""CPU statements of DeepSeek-V4.1's native low-bit quantizers (``spec.py`` names them; contract rows cited there).

Every function is written in binary64 / binary32 with each rounding explicit: binary32 operations are torch float32
CPU operations (IEEE round to nearest even, subnormals kept), E4M3 / E2M1 roundings are table lookups (nearest, ties
to the even code, saturating), and scale exponents come from the binary32 bits. No tensor core, no CUDA intrinsic.
Inputs are CPU or CUDA tensors (computed on the CPU). Outputs: codes as ``uint8`` (E4M3 bytes; E2M1 as one nibble
per byte unless packed), scales as ``uint8`` UE8M0 / E4M3 bytes.
"""
from __future__ import annotations

import torch

F32 = torch.float32


def _f32(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=F32)


INV_448 = _f32(1.0 / 448.0)          # fl(1/448), FlashInfer's INV_FLOAT8_E4M3_MAX
INV_6 = _f32(1.0 / 6.0)              # fl(1/6), vLLM's NVFP4 writer
FLOOR_1E4 = _f32(1e-4)               # fl(1e-4), FlashMLA's O_QUANT_CLAMP_MIN_VALUE


# ------------------------------------------------------------------------------------------------ formats
def _e4m3_table():
    out = []
    for code in range(127):          # 0x00 .. 0x7e; 0x7f is NaN
        exponent, mantissa = code >> 3, code & 7
        out.append(mantissa * 2.0 ** -9 if exponent == 0 else (8 + mantissa) * 2.0 ** (exponent - 10))
    return torch.tensor(out, dtype=torch.float64)


E4M3_GRID = _e4m3_table()                                                       # ascending, 448 last
E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def _rn_grid(q: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Nearest grid index of |q| (ties to the even index), saturating at the last; q binary64, finite."""
    mag = q.abs().clamp(max=float(grid[-1]))
    hi = torch.searchsorted(grid, mag.contiguous()).clamp(max=len(grid) - 1)
    lo = (hi - 1).clamp(min=0)
    d_hi, d_lo = grid[hi] - mag, mag - grid[lo]
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0))
    return torch.where(pick_hi, hi, lo)


def _negative(q: torch.Tensor) -> torch.Tensor:
    return (q < 0) | ((q == 0) & torch.signbit(q))


def rn_e4m3(q: torch.Tensor) -> torch.Tensor:
    """binary64 -> E4M3 byte: cvt.rn.satfinite (nearest even, +-448 saturation, sign of zero kept)."""
    q = q.detach().cpu().double()
    return (_rn_grid(q, E4M3_GRID) | (_negative(q).long() << 7)).to(torch.uint8)


def rn_e2m1(q: torch.Tensor) -> torch.Tensor:
    """binary64 -> E2M1 nibble (one per byte): cvt.rn.satfinite (nearest even, +-6 saturation, sign of zero kept)."""
    q = q.detach().cpu().double()
    return (_rn_grid(q, E2M1_GRID) | (_negative(q).long() << 3)).to(torch.uint8)


def e4m3_values(codes: torch.Tensor) -> torch.Tensor:
    c = codes.detach().cpu().contiguous().view(torch.uint8).long()
    if bool(((c & 0x7F) == 0x7F).any()):
        raise ValueError("E4M3 NaN code")
    mag = E4M3_GRID[c & 0x7F]
    return torch.where(c >= 128, -mag, mag)


def e2m1_values(nibbles: torch.Tensor) -> torch.Tensor:
    n = nibbles.detach().cpu().contiguous().view(torch.uint8).long()
    mag = E2M1_GRID[n & 7]
    return torch.where(n >= 8, -mag, mag)


def pack_e2m1(nibbles: torch.Tensor) -> torch.Tensor:
    """Nibbles ``[..., K]`` -> bytes ``[..., K / 2]``, low nibble = even K (the release layout)."""
    n = nibbles.view(*nibbles.shape[:-1], -1, 2).to(torch.uint8)
    return n[..., 0] | (n[..., 1] << 4)


def unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    b = packed.detach().cpu().contiguous().view(torch.uint8)
    return torch.stack((b & 15, b >> 4), -1).flatten(-2)


def pow2(e: torch.Tensor) -> torch.Tensor:
    """2^e as binary64 (exact for int64 e in [-1022, 1023])."""
    return torch.ldexp(torch.ones_like(e, dtype=torch.float64), e.long())


def _bits32(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int32).long() & 0xFFFFFFFF


def _from_bits32(bits: torch.Tensor) -> torch.Tensor:
    return bits.to(torch.int32).view(F32)


def _blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    if x.shape[-1] % block:
        raise ValueError(f"the channel axis {x.shape[-1]} is not whole blocks of {block}")
    return x.reshape(*x.shape[:-1], x.shape[-1] // block, block)


# ------------------------------------------------------------------------------------------------ q_fi
def q_fi(x: torch.Tensor):
    """FlashInfer ``mxfp8_quantize`` (vLLM 0.33 before every ``mm_mxfp8``; contract rows 6, 9, 27).

    BF16 (or FP32) ``[..., K]`` -> (E4M3 bytes ``[..., K]``, UE8M0 bytes ``[..., K / 32]``). Per 32 channels:
    ``nm = fl(amax * fl(1/448))``; the scale byte is nm's biased exponent plus one when its mantissa is nonzero, except
    for ``nm <= 2^-127`` (biased exponent 0, mantissa <= 2^22: no bump), at most 254; 0 for ``nm <= 0``. Codes:
    ``cvt.rn.satfinite.e4m3(clamp(fl(x * 2^(127 - e)), +-448))``, all zero (sign kept) when e = 0. No amax floor.
    On FP32 input this is row 30's rule (TRT-LLM-gen's FC1 epilogue) except for blocks with ``nm <= 2^-127``, where
    the cubin's ``cvt.rp.ue8m0`` scale gives nonzero codes and this rule zero codes.
    """
    if x.dtype not in (torch.bfloat16, F32):
        raise TypeError("q_fi takes BF16 or FP32 values")
    v = _blocks(x.detach().cpu().float(), 32)
    nm = v.abs().amax(-1) * INV_448                                   # binary32 multiply, RN
    bits = _bits32(nm)
    exponent, mantissa = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    bump = (mantissa != 0) & ~((exponent == 0) & (mantissa <= 0x400000))
    e = torch.clamp(exponent + bump.long(), max=254)
    e = torch.where(nm > 0, e, torch.zeros_like(e))
    inverse = torch.where(e == 0, torch.zeros_like(nm), _from_bits32(torch.clamp(254 - e, min=0) << 23))
    q = (v * inverse.unsqueeze(-1)).clamp(-448.0, 448.0)              # binary32 multiply, RN; then min / max
    return rn_e4m3(q.double()).reshape(x.shape), e.to(torch.uint8)


# ------------------------------------------------------------------------------------------------ q_dg
def q_dg(x: torch.Tensor):
    """DeepGEMM ``QuantizeToFP8`` epilogue on BF16 values (``wo_a`` -> ``wo_b``'s input; contract row 23).

    BF16 ``[..., K]`` -> (E4M3 bytes, UE8M0 bytes ``[..., K / 32]``). Per 32 channels, from the BF16 bits of amax:
    ``e = max(((bits + 0x7f - 0x60) >> 7) - 8, 105)`` (the exact ceiling of amax / 448, floored at 2^-22);
    codes ``e4m3_satfinite(bf16(x * 2^(127 - e)))``.
    """
    if x.dtype != torch.bfloat16:
        raise TypeError("q_dg takes BF16 values (the BF16-rounded accumulator)")
    v = _blocks(x.detach().cpu().float(), 32)
    amax_bits = (v.abs().amax(-1).bfloat16().view(torch.int16).long() & 0xFFFF)
    rounded = (amax_bits + 0x7F - 0x60) >> 7
    e = torch.clamp(rounded, min=105 + 8) - 8
    p = (v.double() * pow2(127 - e).unsqueeze(-1)).float().bfloat16()      # exact product, one BF16 rounding
    return rn_e4m3(p.double()).reshape(x.shape), e.to(torch.uint8)


# ------------------------------------------------------------------------------------------------ q_attn
def q_attn(o: torch.Tensor, os: torch.Tensor):
    """FlashMLA mega attention's FP8 output cast (contract row 22h).

    ``o`` FP32 ``[..., D]`` unnormalized (after the FP32 inverse RoPE), ``os`` FP32 ``[...]`` the normalizer of the
    row's (token, head) -> (E4M3 bytes, UE8M0 bytes ``[..., D / 32]``). Per 32 dims:
    ``amax = max(fl(max|o| * os), fl(1e-4))``; ``sf = fl(amax / 448)`` (IEEE division);
    ``e = ceil(log2 sf)`` from the bits (``((bits - 1) >> 23) - 126``); codes
    ``cvt.rn.satfinite.e4m3(fl(o * fl(os * 2^-e)))``; scale byte ``e + 127``.
    """
    if o.dtype != F32 or os.dtype != F32:
        raise TypeError("q_attn takes FP32 O and FP32 normalizers")
    v = _blocks(o.detach().cpu(), 32)
    s = os.detach().cpu().unsqueeze(-1)
    amax = torch.maximum(v.abs().amax(-1) * s, FLOOR_1E4)                   # binary32 multiply, RN
    sf = amax / _f32(448.0)                                                 # binary32 division, RN
    e = ((_bits32(sf) - 1) >> 23) - 126
    multiplier = s * _from_bits32((127 - e) << 23)                          # fl(os * 2^-e)
    return rn_e4m3((v * multiplier.unsqueeze(-1)).double()).reshape(o.shape), (e + 127).to(torch.uint8)


# ------------------------------------------------------------------------------------------------ q_nvfp4_kv
def q_nvfp4_kv(x: torch.Tensor):
    """vLLM 0.33's NVFP4 compressed-KV record quantizer (contract row 16).

    FP32 ``[..., D]`` (the post-RoPE latent, not rounded to BF16) -> (E2M1 nibbles ``[..., D]``, E4M3 scale bytes
    ``[..., D / 16]``). Per 16 dims: ``s = e4m3_rn(clamp(fl(amax * fl(1/6)), 2^-9, 448))``;
    codes ``cvt.rn.satfinite.e2m1(div_rn(x, s))``. No global scale. ``pack_e2m1`` gives the record's bytes.
    """
    if x.dtype != F32:
        raise TypeError("q_nvfp4_kv takes FP32 values")
    v = _blocks(x.detach().cpu(), 16)
    t = (v.abs().amax(-1) * INV_6).clamp(2.0 ** -9, 448.0)               # binary32 multiply, RN; then max / min
    scale = rn_e4m3(t.double())
    sv = e4m3_values(scale).float()
    y = v / sv.unsqueeze(-1)                                                # binary32 division, RN
    return rn_e2m1(y.double()).reshape(x.shape), scale


# ------------------------------------------------------------------------------------------------ requant (sticky)
def _ceil_exponent(a: torch.Tensor, q_mantissa: float, q_exponent: int) -> torch.Tensor:
    """min{e : a <= Q 2^e} for Q = q_mantissa * 2^q_exponent (q_mantissa in [1, 2)), a > 0 binary64 exact."""
    m, ex = torch.frexp(a)                                                  # a = m 2^ex, m in [0.5, 1)
    big = (2 * m) > q_mantissa                                              # significand above Q's
    return (ex - 1 - q_exponent) + big.long()


def _requant(master, e_prev, block_rows, block_cols, q_mantissa, q_exponent, encode):
    m = master.detach().cpu().double()
    if not bool(torch.isfinite(m).all()):
        raise ValueError("non-finite master")
    *lead, n, k = m.shape
    if n % block_rows or k % block_cols:
        raise ValueError("whole blocks")
    blocks = m.reshape(*lead, n // block_rows, block_rows, k // block_cols, block_cols)
    a = blocks.abs().amax(dim=(-3, -1))
    e_new = _ceil_exponent(torch.where(a > 0, a, torch.ones_like(a)), q_mantissa, q_exponent)
    q = q_mantissa * 2.0 ** q_exponent
    keep = torch.zeros_like(a, dtype=torch.bool)
    if e_prev is not None:
        prev = e_prev.detach().cpu().long()
        keep = (a == 0) | ((a >= (q / 2) * pow2(prev)) & (a <= q * pow2(prev)))
        e = torch.where(keep, prev, e_new)
    else:
        e = torch.where(a > 0, e_new, torch.zeros_like(e_new))
    if bool(((e < -127) | (e > 127)).any()):
        raise ValueError("scale outside UE8M0")
    scaled = blocks * pow2(-e)[..., :, None, :, None]
    return encode(scaled).reshape(m.shape), (e + 127).to(torch.uint8)


def requant_fp8_32x32(master: torch.Tensor, scale_prev: torch.Tensor | None = None):
    """``ue8m0_pow2_sticky_v1`` for FP8 weights (32 x 32 blocks of ``[N, K]``, Q = 448): (E4M3 bytes ``[N, K]``, UE8M0
    bytes ``[N / 32, K / 32]``). ``scale_prev``: the current UE8M0 bytes (the sticky clause keeps a still-valid scale,
    which makes ``requant(decode(release)) == release``)."""
    prev = None if scale_prev is None else scale_prev.view(torch.uint8).long() - 127
    return _requant(master, prev, 32, 32, 1.75, 8, rn_e4m3)


def requant_fp4_1x32(master: torch.Tensor, scale_prev: torch.Tensor | None = None):
    """``ue8m0_pow2_sticky_v1`` for FP4 weights (1 x 32 blocks along K, Q = 6): (packed E2M1 bytes ``[..., N, K / 2]``,
    low nibble = even K, UE8M0 bytes ``[..., N, K / 32]``)."""
    prev = None if scale_prev is None else scale_prev.view(torch.uint8).long() - 127
    nibbles, scale = _requant(master, prev, 1, 32, 1.5, 2, rn_e2m1)
    return pack_e2m1(nibbles), scale


def decode_fp8_32x32(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Release FP8 weight ``[N, K]`` and UE8M0 ``[N / 32, K / 32]`` -> binary64 values (exact)."""
    e = scale.detach().cpu().view(torch.uint8).long() - 127
    return e4m3_values(codes) * pow2(e).repeat_interleave(32, 0).repeat_interleave(32, 1)[:codes.shape[0], :codes.shape[1]]


def decode_fp4_1x32(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Release FP4 weight ``[..., N, K / 2]`` and UE8M0 ``[..., N, K / 32]`` -> binary64 values (exact)."""
    e = scale.detach().cpu().view(torch.uint8).long() - 127
    return e2m1_values(unpack_e2m1(packed)) * pow2(e).repeat_interleave(32, -1)


def decode_mx(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """E4M3 bytes ``[..., K]`` and UE8M0 bytes ``[..., K / 32]`` (one per 32 channels) -> binary64 values."""
    e = scale.detach().cpu().view(torch.uint8).long() - 127
    return e4m3_values(codes) * pow2(e).repeat_interleave(32, -1)
