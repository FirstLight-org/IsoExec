"""CPU checks of the low-bit leaf's rounding points (``lowbit_reference``): no CUDA.

Each exact primitive against an independent exact reference (fractions / torch's casts), the record decoders against
hand-built records, the FP8 output's scale rule at its boundaries, and the emulated leaf against a float64 softmax
attention within the FP8 output's precision.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
import torch

from isoexec.ops.attention.dsa_sm100 import lowbit_reference as L

F32 = np.float32


def _rn32(fr: Fraction) -> np.float32:
    """Round a fraction to the nearest binary32 (ties to even), finite normal/subnormal range."""
    if fr == 0:
        return F32(0)
    lo = F32(float(fr))                      # within 1 ulp (double rounding); pick the nearest, ties to even
    cands = [np.nextafter(np.nextafter(lo, F32(-np.inf)), F32(-np.inf)), np.nextafter(lo, F32(-np.inf)), lo,
             np.nextafter(lo, F32(np.inf)), np.nextafter(np.nextafter(lo, F32(np.inf)), F32(np.inf))]
    best = min(cands, key=lambda c: (abs(Fraction(float(c)) - fr), int(np.float32(c).view(np.uint32)) & 1))
    return F32(best)


def test_fma32_is_correctly_rounded():
    rng = np.random.default_rng(0)
    n = 3000
    a = (rng.standard_normal(n) * np.exp2(rng.integers(-20, 20, n))).astype(F32)
    b = (rng.standard_normal(n) * np.exp2(rng.integers(-20, 20, n))).astype(F32)
    c = -(a.astype(np.float64) * b).astype(F32)                  # massive cancellation: the low bits decide
    c[::3] = (rng.standard_normal(n)[::3] * np.exp2(rng.integers(-40, 40, n)[::3])).astype(F32)
    got = L.fma32(a, b, c)
    bad = sum(got[i] != _rn32(Fraction(float(a[i])) * Fraction(float(b[i])) + Fraction(float(c[i]))) for i in range(n))
    assert bad == 0


def test_bf16_rn_and_e4m3_match_torch():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(200_000) * np.exp2(rng.integers(-12, 10, 200_000))).astype(F32)
    x[:64] = [0.0, -0.0] * 32
    assert (L.bf16_rn(x).view(np.uint32) == torch.from_numpy(x).bfloat16().float().numpy().view(np.uint32)).all()
    xe = np.clip(x, -448, 448).astype(F32)
    ref = torch.from_numpy(xe).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    assert (L.e4m3_rn_satfinite(xe) == ref).all()
    # satfinite: beyond 448 (464 is the tie that RNE would carry to 512) saturates to 0x7E / 0xFE
    assert (L.e4m3_rn_satfinite(np.array([464, 1e6, -500, np.float32(3.4e38)], F32)) == [0x7E, 0x7E, 0xFE, 0x7E]).all()


def test_record_decoders():
    rec = np.zeros((1, 288), np.uint8)
    rec[0, 0] = 0x21                         # dim 0 = e2m1 0x1 (0.5), dim 1 = 0x2 (1.0)
    rec[0, 1] = 0xF9                         # dim 2 = 0x9 (-0.5), dim 3 = 0xF (-6)
    rec[0, 8] = 0x07                         # dim 16 = 6, second 16-dim tile
    rec[0, 256] = 0x38                       # e4m3 1.0
    rec[0, 257] = 0x40                       # e4m3 2.0
    v = L.decode_nvfp4_records(rec)[0]
    assert v[:4].tolist() == [0.5, 1.0, -0.5, -6.0] and v[16] == 12.0 and (v[4:16] == 0).all()
    w = np.zeros((1, 528), np.uint8)
    w[0, 0], w[0, 32], w[0, 512], w[0, 513] = 0x38, 0xC0, 127 + 3, 127 - 2
    v = L.decode_fp8_records(w)[0]
    assert v[0] == 8.0 and v[32] == -0.5
    # every decoded value is a bf16 value (the leaf's bf16 KV form decodes exactly)
    rng = np.random.default_rng(2)
    r = rng.integers(0, 256, (64, 288)).astype(np.uint8)
    r[:, 256:] = np.minimum(r[:, 256:] & 0x7F, 0x7E)    # positive finite scales (the writer's clamp range)
    d = L.decode_nvfp4_records(r)
    assert (L.bf16_rn(d) == d).all()


def test_scale_and_fp8_output_rule():
    assert L.scale_log2_of(512 ** -0.5) == F32(float(512 ** -0.5) * float(F32(1.44269504)))
    o = np.zeros((2, 512), F32)
    o[0, :32] = np.linspace(-3, 7, 32)
    o[0, 32:64] = 448 * 4                    # amax * os = 448 * 2^k exactly: e = k, codes = 448
    o[1, :] = 1e-9                           # amax floor 1e-4
    os = np.array([0.5, 1.0], F32)
    codes, sfb = L.cast_fp8_out(o, os)
    assert sfb[0, 1] == 127 + 1 and (codes[0, 32:64] == 0x7E).all()
    amax = F32(7 * 0.5)
    assert sfb[0, 0] == 127 + int(np.ceil(np.log2(amax / 448)))
    assert (sfb[1] == 127 + int(np.ceil(np.log2(1e-4 / 448)))).all()
    vals = L.E4M3[codes[0, :32]] * 2.0 ** (int(sfb[0, 0]) - 127)
    assert np.abs(vals - o[0, :32] * 0.5).max() <= 2.0 ** (int(sfb[0, 0]) - 127) * 16   # half an e4m3 ulp at 448


@pytest.mark.parametrize("policy", ["row", "warp"])
def test_emulated_leaf_is_attention(policy):
    rng = np.random.default_rng(3)
    H, P = 32, 192
    q = torch.from_numpy(rng.standard_normal((H, 512)).astype(F32)).bfloat16().float().numpy()
    w = rng.integers(0, 256, (P, 528)).astype(np.uint8)
    w[:, :512] = (w[:, :512] & 0x87) | (rng.integers(1, 14, (P, 512)) << 3).astype(np.uint8)
    w[:, 512:] = rng.integers(118, 126, (P, 16))
    kv = L.decode_fp8_records(w)
    valid = rng.random(P) < 0.8
    sink = rng.uniform(-2, 2, H).astype(F32)
    ang = rng.uniform(0, 2 * np.pi, 32)
    cos, sin = np.cos(ang).astype(F32), np.sin(ang).astype(F32)
    sc = L.scale_log2_of(512 ** -0.5)
    codes, sfb, _ = L.leaf_lowbit_emul(q, kv, valid, sink, sc, cos, sin, policy=policy)
    out = (L.E4M3[codes].reshape(H, 16, 32) * np.exp2(sfb.astype(np.float64) - 127)[..., None]).reshape(H, 512)
    # float64 reference: rope q, softmax with sink, inverse rope on the output
    qr = L.q_rope_fma(q, cos, sin).astype(np.float64)
    s = qr @ kv[valid].astype(np.float64).T * (512 ** -0.5)
    m = np.maximum(s.max(1), sink)
    p = np.exp(s - m[:, None])
    o = p @ kv[valid].astype(np.float64) / (p.sum(1) + np.exp(sink - m))[:, None]
    x, y = o[:, 448::2].copy(), o[:, 449::2].copy()
    o[:, 448::2], o[:, 449::2] = x * cos + y * sin, -x * sin + y * cos
    tile_amax = np.abs(o.reshape(H, 16, 32)).max(-1, keepdims=True)
    err = np.abs(out - o).reshape(H, 16, 32) / np.maximum(tile_amax, 1e-4)
    assert err.max() < 2 ** -3                # e4m3: <= 2^-4 relative to the tile max, plus bf16 P / q rounding
