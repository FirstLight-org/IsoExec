"""CPU statements of DeepSeek-V4.1's native low-bit quantizers, every rounding explicit (binary32 RN, table lookups).
Outputs are ``uint8`` codes (E2M1 one nibble per byte unless packed) and ``uint8`` scale bytes."""
from __future__ import annotations

import torch

F32 = torch.float32


def _f32(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=F32)


INV_448 = _f32(1.0 / 448.0)          # fl(1/448), FlashInfer's INV_FLOAT8_E4M3_MAX
INV_6 = _f32(1.0 / 6.0)              # fl(1/6), vLLM's NVFP4 writer
FLOOR_1E4 = _f32(1e-4)               # fl(1e-4), FlashMLA's O_QUANT_CLAMP_MIN_VALUE


def _e4m3_table():
    out = []
    for code in range(127):          # 0x00 .. 0x7e; 0x7f is NaN
        exponent, mantissa = code >> 3, code & 7
        out.append(mantissa * 2.0 ** -9 if exponent == 0 else (8 + mantissa) * 2.0 ** (exponent - 10))
    return torch.tensor(out, dtype=torch.float64)


E4M3_GRID = _e4m3_table()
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


def q_fi(x: torch.Tensor):
    """FlashInfer ``mxfp8_quantize`` (``spec.Q_FI``): E4M3 codes and a UE8M0 byte per 32 channels.
    On FP32 input it differs from TRT-LLM-gen's FC1 epilogue only in blocks with ``nm <= 2^-127`` (zero codes here)."""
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


def q_dg(x: torch.Tensor):
    """DeepGEMM ``QuantizeToFP8`` epilogue on BF16 values (``spec.Q_DG``, ``wo_a`` -> ``wo_b``)."""
    if x.dtype != torch.bfloat16:
        raise TypeError("q_dg takes BF16 values (the BF16-rounded accumulator)")
    v = _blocks(x.detach().cpu().float(), 32)
    amax_bits = (v.abs().amax(-1).bfloat16().view(torch.int16).long() & 0xFFFF)
    rounded = (amax_bits + 0x7F - 0x60) >> 7
    e = torch.clamp(rounded, min=105 + 8) - 8
    p = (v.double() * pow2(127 - e).unsqueeze(-1)).float().bfloat16()      # exact product, one BF16 rounding
    return rn_e4m3(p.double()).reshape(x.shape), e.to(torch.uint8)


def q_attn(o: torch.Tensor, os: torch.Tensor):
    """FlashMLA mega attention's FP8 output cast (``spec.Q_ATTN``) of FP32 unnormalized ``o`` with normalizer ``os``."""
    if o.dtype != F32 or os.dtype != F32:
        raise TypeError("q_attn takes FP32 O and FP32 normalizers")
    v = _blocks(o.detach().cpu(), 32)
    s = os.detach().cpu().unsqueeze(-1)
    amax = torch.maximum(v.abs().amax(-1) * s, FLOOR_1E4)                   # binary32 multiply, RN
    sf = amax / _f32(448.0)                                                 # binary32 division, RN
    e = ((_bits32(sf) - 1) >> 23) - 126
    multiplier = s * _from_bits32((127 - e) << 23)                          # fl(os * 2^-e)
    return rn_e4m3((v * multiplier.unsqueeze(-1)).double()).reshape(o.shape), (e + 127).to(torch.uint8)


def q_nvfp4_kv(x: torch.Tensor):
    """vLLM 0.33's NVFP4 compressed-KV quantizer (``spec.Q_NVFP4_KV``) on the FP32 post-RoPE latent."""
    if x.dtype != F32:
        raise TypeError("q_nvfp4_kv takes FP32 values")
    v = _blocks(x.detach().cpu(), 16)
    t = (v.abs().amax(-1) * INV_6).clamp(2.0 ** -9, 448.0)               # binary32 multiply, RN; then max / min
    scale = rn_e4m3(t.double())
    sv = e4m3_values(scale).float()
    y = v / sv.unsqueeze(-1)                                                # binary32 division, RN
    return rn_e2m1(y.double()).reshape(x.shape), scale


#: Native's E2M1 export buckets (``torch.bucketize``): a tie takes the smaller magnitude, not nearest-even.
E2M1_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def ue8m0_ceil_exponent(amax: torch.Tensor, q: float) -> torch.Tensor:
    """Native's export scale exponent ``ceil(log2(clamp(fl(amax / q), 2^-127, 2^127)))``, exact via ``frexp``."""
    a = amax.detach().cpu().float()
    s = torch.where(a > 0, a / _f32(q), torch.ones_like(a))                        # binary32 division, RN
    s = s.clamp(min=2.0 ** -127, max=2.0 ** 127).double()
    m, x = torch.frexp(s)
    return torch.where(m == 0.5, x - 1, x).long()


def _requant_blocks(master: torch.Tensor, rows: int, q: float):
    """(binary32 ``x / 2^e`` per ``rows x 32`` block, UE8M0 bytes) of a BF16 master."""
    w = master.detach().cpu().float()
    if not bool(torch.isfinite(w).all()):
        raise ValueError("non-finite master")
    *lead, n, k = w.shape
    if n % rows or k % 32:
        raise ValueError(f"whole {rows} x 32 blocks")
    blocks = w.reshape(*lead, n // rows, rows, k // 32, 32)
    e = ue8m0_ceil_exponent(blocks.abs().amax(dim=(-3, -1)), q)
    scale = pow2(e).float()                                                         # 2^e, exact in binary32
    scaled = blocks / scale[..., :, None, :, None]                                  # binary32 division, RN
    return scaled.reshape(w.shape), (e + 127).to(torch.uint8)


def requant_fp8_32x32(master: torch.Tensor):
    """Native SkyRL's 32x32 FP8 export of a BF16 weight (``spec.REQUANT_FP8_32X32``)."""
    scaled, scale = _requant_blocks(master, 32, 448.0)
    return rn_e4m3(scaled.double()), scale


def bucket_e2m1(n: torch.Tensor) -> torch.Tensor:
    """binary32 -> E2M1 nibble by native's export: ``E2M1_BOUNDARIES``, sign only for ``n < 0`` (``-0`` -> ``+0``)."""
    n = n.detach().cpu().float()
    mag = sum((n.abs() > b).long() for b in E2M1_BOUNDARIES)
    return (mag | ((n < 0).long() << 3)).to(torch.uint8)


def requant_fp4_1x32(master: torch.Tensor):
    """Native SkyRL's 1x32 MXFP4 export of a BF16 expert weight (``spec.REQUANT_FP4_1X32``)."""
    scaled, scale = _requant_blocks(master, 1, 6.0)
    return pack_e2m1(bucket_e2m1(scaled)), scale


def decode_fp8_32x32(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Release FP8 weight ``[N, K]`` and UE8M0 ``[N / 32, K / 32]`` -> binary64 values (exact)."""
    e = scale.detach().cpu().view(torch.uint8).long() - 127
    return e4m3_values(codes) * pow2(e).repeat_interleave(32, 0).repeat_interleave(32, 1)[:codes.shape[0], :codes.shape[1]]


def decode_fp4_1x32(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Release FP4 weight ``[..., N, K / 2]`` and UE8M0 ``[..., N, K / 32]`` -> binary64 values (exact)."""
    e = scale.detach().cpu().view(torch.uint8).long() - 127
    return e2m1_values(unpack_e2m1(packed)) * pow2(e).repeat_interleave(32, -1)


def decode_mx(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """E4M3 bytes ``[..., K]`` and UE8M0 bytes ``[..., K / 32]`` -> binary64 values."""
    e = scale.detach().cpu().view(torch.uint8).long() - 127
    return e4m3_values(codes) * pow2(e).repeat_interleave(32, -1)
