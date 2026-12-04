"""Bit-exact CPU emulation of the row recipe ``deepseek_v41_attn_rows_v1`` (csrc/numerics.cuh).

Every operation below is one IEEE-754 binary32 round-to-nearest-even operation on CPU tensors, in the
order the kernel evaluates it, so GPU output == emulation bit for bit (tests/test_rows_gpu.py). The
float64 oracles of the composition are ``isoexec.nn.deepseek_attention`` (the model's equations).
"""
from __future__ import annotations

import math

import torch

from isoexec.ops.quant.checkpoint_sm100.reference import quantize_reference

_LANES = 32


def rope_frequencies(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
    """``precompute_freqs_cis`` of the pinned official inference/model.py, verbatim, on the CPU.

    (isoexec.nn.deepseek_attention.rotary_frequencies writes ``base ** -x`` for ``1 / base ** x``
    and differs from this table in the last bits.)
    """
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations):
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(seqlen), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def _rn32(x64: torch.Tensor) -> torch.Tensor:
    """binary64 -> binary32, round to nearest even."""
    return x64.to(torch.float32)


def sum_squares_tree(v: torch.Tensor) -> torch.Tensor:
    """v fp32 [R, D] -> fp32 [R]: lane-contiguous chains of D/32, then the XOR butterfly 16..1."""
    R, D = v.shape
    E = D // _LANES
    v3 = v.reshape(R, _LANES, E)
    s = v3[..., 0] * v3[..., 0]
    for i in range(1, E):
        s = s + v3[..., i] * v3[..., i]
    lanes = torch.arange(_LANES)
    for d in (16, 8, 4, 2, 1):
        s = s + s[:, lanes ^ d]
    return s[:, 0]


def rms_emul(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """bf16 [R, D] -> bf16: y = bf16((x * inv) * w), inv = 1 / sqrt(ss / D + eps)."""
    v = x.float().cpu()
    D = v.shape[1]
    ss = sum_squares_tree(v)
    # div / add / sqrt / reciprocal each correctly rounded to binary32: evaluated exactly enough in binary64
    # and rounded once (53 >= 2*24 + 2, so the double rounding is innocuous). torch's CPU float32 sqrt is
    # NOT correctly rounded on this AVX512 build (1 ulp off for some inputs), unlike the kernel's sqrt.rn.
    t = _rn32(ss.double() / float(D))
    t = _rn32(t.double() + float(torch.tensor(eps, dtype=torch.float32)))
    inv = _rn32(1.0 / _rn32(t.double().sqrt()).double())
    return ((v * inv[:, None]) * w.float().cpu()).to(torch.bfloat16)


def rope_emul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor,
              *, inverse: bool = False, round_bf16: bool = True) -> torch.Tensor:
    """Adjacent-pair RoPE on the last 64 elements of bf16 rows [R, D]; positions int [R].

    ``round_bf16=False`` returns the FP32 rotation (the compressed-KV record quantizes it unrounded)."""
    y = x.float().cpu().clone()
    D = y.shape[1]
    a, b = y[:, D - 64::2], y[:, D - 63::2]
    c, s = cos.cpu()[positions.cpu().long()], sin.cpu()[positions.cpu().long()]
    if not inverse:
        re = a * c - b * s
        im = a * s + b * c
    else:
        re = a * c + b * s
        im = b * c - a * s
    y[:, D - 64::2], y[:, D - 63::2] = re, im
    # one bf16 rounding of the rotated tail; the prefix is a bit copy of the bf16 input
    return y.to(torch.bfloat16) if round_bf16 else y


def quant_emul(x: torch.Tensor, block: int, rule: str = "exact") -> torch.Tensor:
    return quantize_reference(x.cpu(), block_size=block, exponent_rule=rule, dequantize=True)


def index_codes(x: torch.Tensor):
    """bf16 [R, 128] -> (e4m3 codes uint8 [R, 128], exponent word int32 [R]: four equal UE8M0 bytes)."""
    codes, scales = quantize_reference(x.cpu(), block_size=128)
    sb = scales.view(torch.uint8).reshape(-1).to(torch.int64)
    packed = sb * 0x01010101
    packed = torch.where(packed >= 2 ** 31, packed - 2 ** 32, packed).to(torch.int32)
    return codes.view(torch.uint8), packed


def window_kv_emul(kvr, w, eps, cos, sin, positions):
    return quant_emul(rope_emul(rms_emul(kvr, w, eps), cos, sin, positions), 32)


def compressed_kv_emul(latent, cos, sin, positions):
    return quant_emul(rope_emul(latent, cos, sin, positions, round_bf16=False), 32, "log2f")


def index_k_emul(k, w, eps, cos, sin, positions):
    return index_codes(rope_emul(rms_emul(k, w, eps), cos, sin, positions))


def index_q_emul(q, cos, sin, positions):
    return index_codes(rope_emul(q, cos, sin, positions))


# ---- NVFP4 compressed-KV record (numerics.cuh Q_NVFP4_B16_E4M3; vLLM 0.33 _rope_quant_insert_nvfp4_kernel) ----------
_INV6 = float(torch.tensor(1.0 / 6.0, dtype=torch.float32))        # fl(1/6) = 0x3E2AAAAB
_E2M1_CODE = torch.zeros(13, dtype=torch.int64)                     # 2 * |value| -> magnitude code
for _code, _twice in enumerate((0, 1, 2, 3, 4, 6, 8, 12)):
    _E2M1_CODE[_twice] = _code


def _fma32(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """binary32 fma(a, b, c), one rounding. a * b is exact in binary64; the sum is rounded to odd in binary64 (TwoSum
    error, then one ulp toward the exact value when inexact and even) and then to nearest even in binary32: 53 >= 24 + 2
    bits, so no double rounding. Zero signs are binary64's IEEE ones, the same rules as the fp32 fma."""
    p = a.double() * b.double()
    q = c.double()
    s = p + q
    bb = s - p
    err = (p - (s - bb)) + (q - bb)
    fix = (err != 0) & ((s.view(torch.int64) & 1) == 0)
    toward = torch.where(err > 0, torch.full_like(s, math.inf), torch.full_like(s, -math.inf))
    return torch.where(fix, torch.nextafter(s, toward), s).to(torch.float32)


def _rn_grid(x: torch.Tensor, emin: int, mbits: int, maxval: float) -> torch.Tensor:
    """binary64 -> the nearest value (ties to even) of a binary format with ``mbits`` fraction bits and least normal
    exponent ``emin`` (subnormals below it), magnitudes above ``maxval`` saturated to it (satfinite); the sign is kept,
    also on a zero result."""
    a = x.abs()
    _, E = torch.frexp(a)                                           # a = m 2^E, m in [0.5, 1)
    e = torch.clamp(E.to(torch.int64) - 1, min=emin)
    ulp = ((e - mbits + 1023) << 52).view(torch.float64)            # 2^(e - mbits), exact
    q = torch.clamp(torch.round(a / ulp) * ulp, max=maxval)         # a / ulp exact; torch.round: half to even
    return torch.copysign(q, x)


def compressed_kv_nvfp4_emul(latent: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor):
    """bf16 [R, 512] latents at table rows ``positions`` -> (the 288 B NVFP4 records uint8 [R, 288], their BF16 Q/DQ
    values [R, 512]), bit for bit vLLM 0.33's writer (table row = position // ratio * ratio there).

    FP32 latent; every pair (even 2i, odd 2i+1) rotated as even' = fma(even, c, -rn(odd s)), odd' = fma(odd, c,
    rn(even s)) with (c, s) = (1, +0) on the NoPE pairs i < 224 (zero signs follow the fma); per tile of 16:
    sf = min(max(rn(amax * fl(1/6)), 2^-9), 448), scale = e4m3_rn(sf), q = rn(x / scale), code = e2m1_rn_satfinite(q)
    (sign of zero kept); dequantized = e2m1 * scale (exact)."""
    v = latent.cpu().float()
    R = v.shape[0]
    pos = positions.cpu().long()
    even, odd = v[:, 0::2], v[:, 1::2]                              # [R, 256]
    c = torch.ones((R, 256), dtype=torch.float32, device="cpu")
    s = torch.zeros((R, 256), dtype=torch.float32, device="cpu")
    c[:, 224:] = cos.cpu().float()[pos]
    s[:, 224:] = sin.cpu().float()[pos]
    odd_s = _rn32(odd.double() * s.double())
    even_s = _rn32(even.double() * s.double())
    x = torch.stack((_fma32(even, c, -odd_s), _fma32(odd, c, even_s)), dim=-1).reshape(R, 32, 16)
    amax = x.abs().amax(dim=-1)
    sf = _rn32(amax.double() * _INV6).clamp(min=2.0 ** -9, max=448.0)
    scale = _rn_grid(sf.double(), -6, 3, 448.0)                     # e4m3, exact in binary64
    q = _rn32(x.double() / scale[..., None])                        # div.rn: binary64 (53 >= 2 * 24 + 2) then binary32
    e2 = _rn_grid(q.double(), 0, 1, 6.0)
    code = _E2M1_CODE[(e2.abs() * 2).long()] | (torch.signbit(e2).long() << 3)
    code = code.reshape(R, 256, 2)
    records = torch.empty((R, 288), dtype=torch.uint8, device="cpu")
    records[:, :256] = (code[..., 0] | (code[..., 1] << 4)).to(torch.uint8)
    records[:, 256:] = scale.to(torch.float32).to(torch.float8_e4m3fn).view(torch.uint8)
    qdq = (e2 * scale[..., None]).reshape(R, 512).to(torch.bfloat16)
    return records, qdq
