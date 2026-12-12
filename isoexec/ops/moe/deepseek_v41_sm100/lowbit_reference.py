"""CPU bit model of the V4.1 low-bit MoE forward (``mega_lowbit``; kernel namespace ``isoexec_lowbit``) at native
vLLM 0.33's precision. MUFU primitives come from ``prims``: ``CpuPrims`` (structure only) or tests' ``DevicePrims``."""
from __future__ import annotations

import torch

F32, F64, BF16 = torch.float32, torch.float64, torch.bfloat16
FLT_MIN = 1.17549435082228750797e-38
FLT_MAX = 3.40282346638528859812e+38
LOG2E = 1.44269502162933349609375            # fl32(log2 e) = 0x3fb8aa3b
INV448 = torch.tensor(1.0 / 448.0, dtype=F32)  # fl32(1/448)
_TRUNC_BITS = 25


class CpuPrims:
    """float64 stand-ins for the MUFU-based primitives. NOT bit-exact to the device; structure only."""
    exact = False

    @staticmethod
    def ex2(x):
        r = torch.exp2(x.to(F64)).to(F32)
        return torch.where(r.abs() < FLT_MIN, torch.zeros_like(r), r)

    @staticmethod
    def rcp(x):
        r = (1.0 / x.to(F64)).to(F32)
        return torch.where(r.abs() < FLT_MIN, torch.zeros_like(r), r)

    @staticmethod
    def expf(x):
        return torch.exp(x.to(F64)).to(F32)


# ---------------------------------------------------------------------------------------------- elementary roundings
def bf16(x):
    return x.to(F32).to(BF16).to(F32)


def e4m3_codes(x):
    """cvt.rn.satfinite.e4m3 of FP32 values (finite saturate to +-448; clamping first is the same byte)."""
    return x.to(F32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


def rn32_add(x, y):
    """RN-even FP32 of the exact real x + y for float64 x, y (TwoSum + midpoint repair)."""
    s = x + y
    bp = s - x
    err = (x - (s - bp)) + (y - bp)
    r = s.to(F32)
    d = s - r.to(F64)
    other = r.to(F64) + 2 * d
    tie = (d != 0) & (other.to(F32).to(F64) == other) & (err != 0)
    toward_other = tie & (torch.sign(err) == torch.sign(d))
    return torch.where(toward_other, other.to(F32), r)


def _ftz(x):
    zero = torch.where(torch.signbit(x), torch.full_like(x, -0.0), torch.zeros_like(x))
    return torch.where(x.abs() < FLT_MIN, zero, x)


def fma_rn_ftz(a, b, c):
    """fma.rn.ftz.f32: subnormal inputs and result flushed; exact a * b + c rounded once."""
    a, b, c = _ftz(a.to(F32)), _ftz(b.to(F32)), _ftz(c.to(F32))
    return _ftz(rn32_add(a.to(F64) * b.to(F64), c.to(F64)))


# ---------------------------------------------------------------------------------------------- quantizers
def _ue8m0_ceil(normalized):
    """Ceil-UE8M0 byte of positive FP32 (FlashInfer ``float_to_ue8m0_fast`` = cvt.rp.satfinite.ue8m0): no bump for
    subnormals <= 2^-127, at most 254."""
    bits = normalized.to(F32).contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    e, m = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    bump = ((m != 0) & ~((e == 0) & (m <= 0x400000))).to(torch.int64)
    return torch.clamp(e + bump, max=254)


def _pow2(e):
    """2^e as FP32 for integer e in [-127, 127] (2^-127 subnormal)."""
    return torch.pow(torch.tensor(2.0, dtype=F64), e.to(F64)).to(F32)


def q_fi(x):
    """FlashInfer ``mxfp8_quantize`` per 1x32 -> (E4M3 codes [R, K], UE8M0 uint8 [R, K/32]); e = 0 and zero codes when
    fl(amax * fl(1/448)) <= 0 (no floor)."""
    x = x.to(F32)
    R, K = x.shape
    blocks = x.view(R, K // 32, 32)
    amax = blocks.abs().amax(-1)
    normalized = amax * INV448
    e = torch.where(normalized <= 0, torch.zeros_like(amax, dtype=torch.int64), _ue8m0_ceil(normalized))
    inv = torch.where(e == 0, torch.zeros_like(amax), _pow2(127 - e))
    codes = e4m3_codes((blocks * inv[..., None]).view(R, K))
    return codes, e.to(torch.uint8)


def q_routed(h):
    """TRT-LLM-gen's FC2-input quantizer on FP32 h: FTZ amax, a zero amax read as 448, e = cvt.rp UE8M0 of
    fl(amax * fl(1/448))."""
    h = h.to(F32)
    R, K = h.shape
    blocks = h.view(R, K // 32, 32)
    amax = blocks.abs().amax(-1)
    amax = torch.where(amax < FLT_MIN, torch.full_like(amax, 448.0), amax)
    e = _ue8m0_ceil(amax * INV448)
    inv = _pow2(127 - e)
    return e4m3_codes((blocks * inv[..., None]).view(R, K)), e.to(torch.uint8)


def q_deepgemm(h):
    """Upstream DeepGEMM's FC2-input quantizer (``math::get_ue8m0_sf_exp``, exponent floor 2^-22)."""
    h = h.to(F32)
    R, K = h.shape
    blocks = h.view(R, K // 32, 32)
    amax = blocks.abs().amax(-1)
    bits = amax.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    e = torch.clamp((bits + 0x7FFFFF - 0x600000) >> 23, min=113) - 8
    inv = _pow2(127 - e)
    return e4m3_codes((blocks * inv[..., None]).view(R, K)), e.to(torch.uint8)


# ---------------------------------------------------------------------------------------------- tensor-core chain
def rz32(s):
    """Round float64 toward zero to FP32 (finite); a zero result is +0 (observed on B200)."""
    r = s.to(F32)
    over = r.to(F64).abs() > s.abs()
    r = torch.where(over, torch.nextafter(r, torch.zeros_like(r)), r)
    return torch.where(r == 0, torch.zeros_like(r), r)


def _floor_log2(t):
    _, ex = torch.frexp(t)
    return ex.to(torch.int64) - 1


def exponent_field(x, fmt):
    """Operand exponent with subnormals pinned (E4M3 -6, E2M1 0); undefined for zeros (masked by the caller)."""
    return torch.clamp(_floor_log2(x), min=-6 if fmt == "e4m3" else 0)


def tc05_step(d_in, a, b, ea, eb, scale_exp):
    """One block-scaled K32 step (B200 fit of ``checkpoint_tc_sm100``): ``D = RZ32(T(D_in) + sum_k T(p_k))``, every
    term truncated to the 2^(E-25) grid of the largest exponent E."""
    p = a[:, None, :] * b[None, :, :] * torch.pow(2.0, scale_exp.to(F64))[..., None]
    pe = ea[:, None, :] + eb[None, :, :] + scale_exp[..., None]
    pe = torch.where(p != 0, pe, torch.full_like(pe, -(1 << 20)))
    de = torch.where(d_in != 0, _floor_log2(d_in), torch.full_like(scale_exp, -(1 << 20)))
    e = torch.maximum(de, pe.max(-1).values)
    e = torch.where(e < -(1 << 19), torch.zeros_like(e), e)
    lsb = torch.pow(2.0, (e - _TRUNC_BITS).to(F64))
    s = torch.trunc(d_in / lsb) * lsb + (torch.trunc(p / lsb[..., None]) * lsb[..., None]).sum(-1)
    return rz32(s).to(F64)


def e2m1_values(packed):
    """Packed E2M1 int8/uint8 [..., K/2] -> float64 [..., K]; the low nibble is the even K index."""
    b = packed.view(torch.uint8).to(torch.int64)
    nib = torch.stack((b & 15, b >> 4), dim=-1).flatten(-2)
    mag = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=F64)[nib & 7]
    return torch.where(nib >= 8, -mag, mag)


def chain(a_codes, a_sf, w_values, w_fmt, w_sf):
    """One ``tcgen05`` block-scaled FP32 chain per output over ascending K32 steps from +0."""
    a = a_codes.to(F32).to(F64)
    sa = a_sf.view(torch.uint8).to(torch.int64) - 127
    sb = w_sf.view(torch.uint8).to(torch.int64) - 127
    fa, fb = exponent_field(a, "e4m3"), exponent_field(w_values, w_fmt)
    d = torch.zeros(a.shape[0], w_values.shape[0], dtype=F64, device="cpu")
    for st in range(a.shape[1] // 32):
        s = slice(32 * st, 32 * st + 32)
        d = tc05_step(d, a[:, s], w_values[:, s], fa[:, s], fb[:, s], sa[:, st, None] + sb[None, :, st])
    return d.to(F32)


# ---------------------------------------------------------------------------------------------- activations
def routed_act(g, u, limit, prims=CpuPrims):
    """TRT-LLM-gen's FC1 epilogue on FP32 g, u (unweighted): gate clamped above, up both sides, NaN kept."""
    g, u = g.to(F32), u.to(F32)
    L = torch.tensor(limit, dtype=F32)
    gate = torch.where(g > L, L, g)
    gate = torch.where((g >= -FLT_MAX) | torch.isnan(g), gate, torch.full_like(g, -FLT_MAX))
    up = torch.where(u > L, L, u)
    up = torch.where((u >= -L) | torch.isnan(u), up, -L.expand_as(u))
    t = -(gate * torch.tensor(LOG2E, dtype=F32))
    r = prims.rcp(prims.ex2(t) + torch.tensor(1.0, dtype=F32))
    return (up + torch.tensor(0.0, dtype=F32)) * (gate * r)


def deepgemm_act(g, u, limit, prims=CpuPrims):
    """Upstream DeepGEMM's L1 epilogue without the weight."""
    L = torch.tensor(limit, dtype=F32)
    gate = torch.minimum(bf16(g), L)
    up = torch.minimum(torch.maximum(bf16(u), -L), L)
    silu = gate / (prims.expf(-gate) + torch.tensor(1.0, dtype=F32))
    return silu * up


def shared_act(g, u, limit, prims=CpuPrims):
    """vLLM ``silu_and_mul_with_clamp`` on BF16 g, u (two BF16 roundings)."""
    L = torch.tensor(limit, dtype=F32)
    gate = torch.minimum(bf16(g), L)
    up = torch.maximum(torch.minimum(bf16(u), L), -L)
    silu = bf16(gate / (prims.expf(-gate) + torch.tensor(1.0, dtype=F32)))
    return bf16(silu * (up + torch.tensor(0.0, dtype=F32)))


# ---------------------------------------------------------------------------------------------- experts and combine
def routed_expert(x_codes, x_sf, w13, s13, w2, s2, limit, prims=CpuPrims, program="native"):
    """One routed expert (checkpoint-layout FP4 w13 gate rows then up, w2); returns (y, h codes, h UE8M0)."""
    acc = chain(x_codes, x_sf, e2m1_values(w13), "e2m1", s13)
    I = acc.shape[1] // 2
    if program == "native":
        h_codes, h_sf = q_routed(routed_act(acc[:, :I], acc[:, I:], limit, prims))
    elif program == "deepgemm":
        h_codes, h_sf = q_deepgemm(deepgemm_act(acc[:, :I], acc[:, I:], limit, prims))
    else:
        raise ValueError(program)
    y = bf16(chain(h_codes, h_sf, e2m1_values(w2), "e2m1", s2))
    return y, h_codes, h_sf


def shared_expert(x_codes, x_sf, sw13, ss13, sw2, ss2, limit, prims=CpuPrims):
    """The shared expert: native's dense MXFP8 path (E4M3 weights, 32x32 UE8M0 blocks)."""
    rows = lambda s, n: s.view(torch.uint8).repeat_interleave(32, dim=0)[:n]
    acc = bf16(chain(x_codes, x_sf, sw13.to(F32).to(F64), "e4m3", rows(ss13, sw13.shape[0])))
    I = acc.shape[1] // 2
    h = shared_act(acc[:, :I], acc[:, I:], limit, prims)
    h_codes, h_sf = q_fi(h)
    return bf16(chain(h_codes, h_sf, sw2.to(F32).to(F64), "e4m3", rows(ss2, sw2.shape[0])))


def combine(ids, weights, expert_out, shared_out=None):
    """Native finalize (rule 2): ``fma.rn.ftz`` chain from +0 in ascending expert id (-1: none), then
    ``bf16(bf16(acc) + shared)``."""
    T, k, H = expert_out.shape
    order = torch.argsort(torch.where(ids < 0, torch.iinfo(torch.int64).max, ids.to(torch.int64)), dim=1, stable=True)
    acc = torch.zeros(T, H, dtype=F32, device="cpu")
    for j in range(k):
        slot = order[:, j]
        live = ids.gather(1, slot[:, None])[:, 0] >= 0
        w = weights.gather(1, slot[:, None]).to(F32).expand(T, H)
        y = expert_out[torch.arange(T), slot]
        acc = torch.where(live[:, None], fma_rn_ftz(w, y, acc), acc)
    routed = bf16(acc)
    return routed if shared_out is None else bf16(routed + shared_out.to(F32))


def moe(x, ids, weights, ckpt, limit, prims=CpuPrims, program="native", with_shared=True):
    """The whole forward of BF16 rows from checkpoint-layout ``ckpt``; returns (out, per-slot y)."""
    x_codes, x_sf = q_fi(bf16(x))
    T, k = ids.shape
    H = x.shape[1]
    y = torch.zeros(T, k, H, dtype=F32, device="cpu")
    for e in torch.unique(ids[ids >= 0]).tolist():
        t, s = torch.nonzero(ids == e, as_tuple=True)
        ye, _, _ = routed_expert(x_codes[t], x_sf[t], ckpt["w13"][e], ckpt["s13"][e], ckpt["w2"][e], ckpt["s2"][e],
                                 limit, prims, program)
        y[t, s] = ye
    shared = shared_expert(x_codes, x_sf, ckpt["sw13"], ckpt["ss13"], ckpt["sw2"], ckpt["ss2"], limit, prims) \
        if with_shared else None
    return combine(ids, weights, y, shared), y


__all__ = ["CpuPrims", "chain", "combine", "deepgemm_act", "e2m1_values", "fma_rn_ftz", "moe", "q_deepgemm", "q_fi",
           "q_routed", "routed_act", "routed_expert", "shared_act", "shared_expert", "tc05_step"]
