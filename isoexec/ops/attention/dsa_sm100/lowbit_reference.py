"""CPU emulation of the low-bit dual-rail leaf (``sm100_dsa_sparse_dualrail_lowbit_v1``, csrc/dualrail/lowbit.cuh).

The recipe is the dual-rail leaf's per-row program (one chain per query row over its list in list order, 64-slot
tiles, two QK rails, the per-ROW lazy rescale with threshold 6) with the precision of vLLM 0.33's
``FLASHMLA_MEGA_ATTN_DSV41`` (vllm-project/FlashMLA e2afa5fd ``core_attn/kernel.cuh``): every rounding point below is
one IEEE binary32 operation (or the named device approximation) in the kernel's order:

* Q RoPE (dims 448-511, GPT-J pairs): ``re = fma(a, c, (-b) * s)``, ``im = fma(a, s, b * c)``, BF16 RNE;
* KV: the V4.1 FP8 528 B window record and the NVFP4 288 B compressed record, decoded exactly to BF16;
* QK: rail r = one tcgen05 kind::f16 K16 chain over the 64-dim chunks {r, r+2, r+4, r+6} (ascending, zero start),
  ``S = fl(rail0 + rail1)``; the per-instruction accumulation is ``reference.CpuPrims.mma_f16`` (the fitted model);
* softmax: ``m_t = max(S) * sc`` (``sc`` = fp32 of ``sm_scale * 1.44269504f``); lazy: rescale iff ``m_t - m > 6``
  (per row; ``policy="warp"`` = the mega kernel's ``__any_sync`` over 32 heads); ``P = ex2(fma(S, sc, -m'))``, BF16 RNE
  for PV; ``l_half = fma(l_half, a, fl(sum_even + sum_odd))`` over each half's 32 slots; ``O = O * a`` then
  ``O += P V`` (K16 chain over the tile's 64 slots);
* end: ``l = l0 + l1``; ``os = l == 0 ? 0 : rcp(l + ex2(sink * L2E - m))``;
* epilogue per 32-dim tile: inverse RoPE on the unnormalized O (``fma(x, c, y * s)``, ``fma(x, -s, y * c)``), then
  ``amax = max(1e-4, max|o| * os)``, ``sf = amax / 448`` (IEEE), ``e = ceil(log2 sf)`` from the bits, codes
  ``e4m3_rn_satfinite(o * (os * 2^-e))``, scale byte ``e + 127``.

``ex2`` / ``rcp`` are the MUFU approximations (``ex2.approx.f32`` / ``div.approx.f32`` without FTZ); ``CpuPrims`` here
stands in with correctly rounded values (structure only), the GPU tests pass the device instructions.
"""
from __future__ import annotations

import numpy as np

from .reference import CpuPrims as _BasePrims

F32 = np.float32
LOG2E_F = F32(1.44269504)                        # FlashMLA api/common.h LOG_2_E
L2E_CUDART = F32(1.4426950408889634)             # CUDART_L2E_F (the sink's factor)
MAX_INIT_VAL = F32(-1e30)
RESCALE_THRESHOLD = F32(6.0)
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def scale_log2_of(softmax_scale: float) -> np.float32:
    """The mega kernel's host scale: ``float(double(sm_scale) * double(1.44269504f))``."""
    return F32(float(softmax_scale) * float(LOG2E_F))


# ------------------------------------------------------------------------------------------- exact fp32 primitives
def fma32(a, b, c) -> np.ndarray:
    """fp32 ``fma(a, b, c)`` (one rounding), elementwise: the product is exact in binary64, the sum is rounded to odd
    in binary64 (TwoSum) and then to nearest binary32, which is the correctly rounded fma. Finite inputs."""
    a, b, c = (np.asarray(v, np.float32).astype(np.float64) for v in (a, b, c))
    with np.errstate(invalid="ignore", over="ignore"):
        p = a * b
        s = p + c
        bb = s - p
        e = (p - (s - bb)) + (c - bb)
        odd = s.view(np.int64) & 1
        fix = np.isfinite(s) & (e != 0) & (odd == 0)
        s = np.where(fix, np.nextafter(s, np.where(e > 0, np.inf, -np.inf)), s)
    return s.astype(np.float32)


def bf16_rn(x) -> np.ndarray:
    """binary32 -> bfloat16 (RNE) -> binary32."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    nan = np.isnan(np.asarray(x, np.float32))
    return np.where(nan, np.asarray(x, np.float32), r.astype(np.uint32).view(np.float32))


def e4m3_values() -> np.ndarray:
    v = np.zeros(256, np.float64)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        if e == 15 and m == 7:
            v[b] = np.nan
        elif e == 0:
            v[b] = m / 8 * 2.0 ** -6
        else:
            v[b] = (1 + m / 8) * 2.0 ** (e - 7)
        v[b] = -v[b] if s else v[b]
    return v


E4M3 = e4m3_values()
_E4M3_POS = E4M3[:127]                     # 0 .. 448 ascending (codes 0x00 .. 0x7E)


def e4m3_rn_satfinite(x) -> np.ndarray:
    """cvt.rn.satfinite.e4m3x2.f32 of fp32 values: codes uint8 (RNE, |x| > 448 -> 448, sign of zero kept)."""
    x = np.asarray(x, np.float32).astype(np.float64)
    a = np.minimum(np.abs(x), 448.0)
    hi = np.searchsorted(_E4M3_POS, a, side="left").clip(0, 126)          # first code >= a
    lo = (hi - 1).clip(0, 126)
    vh, vl = _E4M3_POS[hi], _E4M3_POS[lo]
    dl, dh = a - vl, vh - a
    pick_hi = (dh < dl) | ((dh == dl) & (hi % 2 == 0))
    code = np.where(a == vh, hi, np.where(pick_hi, hi, lo)).astype(np.uint8)
    return np.where(np.signbit(x), code | 0x80, code).astype(np.uint8)


# ------------------------------------------------------------------------------------------- the cache records
def decode_fp8_records(rec: np.ndarray) -> np.ndarray:
    """V4.1 528 B records [N, 528] -> fp32 [N, 512] (exact BF16 values): e4m3 code x 2^(byte - 127) per 32 dims."""
    r = rec.reshape(-1, 528)
    v = E4M3[r[:, :512]].reshape(-1, 16, 32)
    s = np.exp2(r[:, 512:].astype(np.float64) - 127).reshape(-1, 16, 1)
    return (v * s).reshape(-1, 512).astype(np.float32)


def decode_nvfp4_records(rec: np.ndarray) -> np.ndarray:
    """V4.1 NVFP4 288 B records [N, 288] -> fp32 [N, 512] (exact BF16 values): byte i = dims (2i low, 2i+1 high
    nibble), e4m3 scale per 16 dims."""
    r = rec.reshape(-1, 288)
    p = r[:, :256]
    nib = np.stack([p & 0xF, p >> 4], axis=-1).reshape(-1, 512)
    v = E2M1[nib].astype(np.float64).reshape(-1, 32, 16)
    s = E4M3[r[:, 256:]].reshape(-1, 32, 1)
    return (v * s).reshape(-1, 512).astype(np.float32)


# ------------------------------------------------------------------------------------------- RoPE
def q_rope_fma(q: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """q fp32 (bf16 values) [..., H, 512]; cos / sin fp32 [..., 32] (the row's table row): the mega kernel's Q RoPE."""
    q = np.array(q, np.float32, copy=True)
    a, b = q[..., 448::2], q[..., 449::2]
    c, s = cos[..., None, :], sin[..., None, :]
    re = fma32(a, c, -(b * s).astype(np.float32))
    im = fma32(a, s, (b * c).astype(np.float32))
    q[..., 448::2], q[..., 449::2] = bf16_rn(re), bf16_rn(im)
    return q


def o_inverse_rope(o: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """o fp32 [H, 512] unnormalized; cos / sin fp32 [32]: K's apply_rope(x, cos, -sin) on dims 448-511."""
    o = np.array(o, np.float32, copy=True)
    x, y = o[:, 448::2].copy(), o[:, 449::2].copy()
    o[:, 448::2] = fma32(x, cos[None], (y * sin[None]).astype(np.float32))
    o[:, 449::2] = fma32(x, -sin[None], (y * cos[None]).astype(np.float32))
    return o


# ------------------------------------------------------------------------------------------- the FP8 output
def cast_fp8_out(o: np.ndarray, os: np.ndarray):
    """o fp32 [H, 512] (after the inverse RoPE, unnormalized); os fp32 [H]. Returns (codes uint8 [H, 512], scale
    bytes uint8 [H, 16])."""
    H = o.shape[0]
    t = o.reshape(H, 16, 32)
    amax = np.abs(t).max(-1).astype(np.float32)
    amax = np.maximum(F32(1e-4), (amax * os[:, None]).astype(np.float32)).astype(np.float32)
    sf = (amax.astype(np.float64) / 448.0).astype(np.float32)                         # IEEE division, RN
    bits = sf.view(np.uint32).astype(np.int64)
    e = ((bits - 1) >> 23) - 126                                                       # ceil(log2 sf), sf normal
    sf_inv = np.exp2(-e.astype(np.float64)).astype(np.float32)
    mult = (os[:, None] * sf_inv).astype(np.float32)
    x = (t * mult[..., None]).astype(np.float32)
    return e4m3_rn_satfinite(x).reshape(H, 512), (e + 127).astype(np.uint8)


def pack_out(codes: np.ndarray, sfb: np.ndarray):
    """Per row: codes [H, 512] -> the wo_a layout [H/8, 4096]; sf bytes [H, 16] -> [H/8, 32 words] as uint8 [H/8, 128]."""
    H = codes.shape[0]
    g = H // 8
    q = codes.reshape(g, 8, 16, 32).transpose(0, 2, 1, 3).reshape(g, 4096)
    s = sfb.reshape(g, 8, 16).transpose(0, 2, 1).reshape(g, 128)
    return q, s


# ------------------------------------------------------------------------------------------- the leaf
class CpuPrims(_BasePrims):
    """ex2 / rcp correctly rounded (structure only: the device has the MUFU approximations)."""

    @staticmethod
    def ex2(x):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return np.exp2(np.asarray(x, np.float32).astype(np.float64)).astype(np.float32)

    @staticmethod
    def rcp(x):
        with np.errstate(divide="ignore"):
            return (1.0 / np.asarray(x, np.float32).astype(np.float64)).astype(np.float32)


def _rail_chunks(r: int):
    return [slice(64 * c, 64 * c + 64) for c in (r, r + 2, r + 4, r + 6)]


def leaf_lowbit_emul(q, kv_rows, valid, sink, scale_log2, cos, sin, prims=CpuPrims, policy="row", trace=None):
    """One query row of the low-bit leaf.

    ``q`` fp32 (bf16 values) [H, 512] BEFORE the Q RoPE; ``kv_rows`` fp32 (decoded) [P, 512] in list order (P % 64 == 0;
    an invalid slot's row may hold anything, it is zeroed as the kernel's TMA zero fill); ``valid`` bool [P]; ``sink``
    fp32 [H] or None; ``cos`` / ``sin`` fp32 [32] at the row's position. Returns ``(codes [H, 512], sf bytes [H, 16],
    lse [H])`` (lse sink-inclusive, the leaf's convention); ``trace`` (a dict) receives the per-tile running max after each
    tile's lazy decision ("decisions" [tiles, H]: two policies give the same bits for a head whose sequences agree) and
    the final O / os / m / l."""
    H = q.shape[0]
    P = kv_rows.shape[0]
    assert P % 64 == 0
    qr = q_rope_fma(q, cos, sin).astype(np.float64)
    mi = np.full(H, MAX_INIT_VAL, np.float32)
    li = np.zeros((2, H), np.float32)
    real_mi = np.full(H, -np.inf, np.float32)
    O = None
    decisions = []
    for t0 in range(0, P, 64):
        vt = valid[t0:t0 + 64]
        kt = np.where(vt[:, None], kv_rows[t0:t0 + 64], F32(0)).astype(np.float64)
        rails = []
        for r in range(2):
            S = None
            for ch in _rail_chunks(r):
                for k0 in range(ch.start, ch.stop, 16):
                    S = prims.mma_f16(S, qr[:, k0:k0 + 16], kt[:, k0:k0 + 16])
            rails.append(S)
        S = np.where(vt[None, :], (rails[0] + rails[1]).astype(np.float32), F32(-np.inf)).astype(np.float32)
        cur = (S.max(axis=1).astype(np.float32) * scale_log2).astype(np.float32)
        real_mi = np.maximum(real_mi, cur)
        dec = (cur - mi).astype(np.float32) > RESCALE_THRESHOLD
        if policy == "warp":
            dec = np.repeat(dec.reshape(-1, 32).any(axis=1), 32)
        new_max = np.where(dec, np.maximum(cur, mi), mi).astype(np.float32)
        decisions.append(new_max)
        sfo = np.where(dec, prims.ex2((mi - new_max).astype(np.float32)), F32(1)).astype(np.float32)
        mi = new_max
        p = prims.ex2(fma32(S, np.broadcast_to(scale_log2, S.shape), np.broadcast_to(-new_max[:, None], S.shape)))
        for half in range(2):
            ph = p[:, 32 * half:32 * half + 32]
            se = np.zeros(H, np.float32)
            so = np.zeros(H, np.float32)
            for i in range(16):
                se = (se + ph[:, 2 * i]).astype(np.float32)
                so = (so + ph[:, 2 * i + 1]).astype(np.float32)
            li[half] = fma32(li[half], sfo, (se + so).astype(np.float32))
        pb = bf16_rn(p).astype(np.float64)
        acc = None if O is None else (O * sfo[:, None]).astype(np.float32)
        for k0 in range(0, 64, 16):
            acc = prims.mma_f16(acc, pb[:, k0:k0 + 16], kt[k0:k0 + 16, :].T)
        O = acc
    empty = real_mi == -np.inf
    li_tot = (li[0] + li[1]).astype(np.float32)
    li_tot = np.where(empty, F32(0), li_tot)
    mi = np.where(empty, F32(-np.inf), mi)
    snk = np.full(H, -np.inf, np.float32) if sink is None else (np.asarray(sink, np.float32) * L2E_CUDART).astype(np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        denom = (li_tot + prims.ex2((snk - mi).astype(np.float32))).astype(np.float32)
        os = np.where(li_tot == 0, F32(0), prims.rcp(denom)).astype(np.float32)
    oo = o_inverse_rope(O, cos, sin)
    codes, sfb = cast_fp8_out(oo, os)
    with np.errstate(divide="ignore", invalid="ignore"):
        lse = fma32(mi, np.float32(0.6931471805599453), np.log(denom.astype(np.float64)).astype(np.float32))
    if sink is not None:
        lse = np.where(li_tot == 0, np.asarray(sink, np.float32), lse)
    else:
        lse = np.where(li_tot == 0, F32(np.inf), lse)
    if trace is not None:
        trace.update(decisions=np.stack(decisions), O=O, os=os, mi=mi, li=li_tot)
    return codes, sfb, lse.astype(np.float32)
