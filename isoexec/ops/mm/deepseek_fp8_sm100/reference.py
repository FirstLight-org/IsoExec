"""Independent CPU reference of the block-scaled chain reducers of DeepSeek-V4.1's low-bit GEMMs.

Reducers ``mxchain32.e4m3_e4m3.ue8m0`` (dense FP8: E4M3 activations x E4M3 weights) and ``mxchain32.e4m3_e2m1.ue8m0``
(routed experts: E4M3 activations x E2M1 weights), one UE8M0 scale per 32 K positions of each operand row (the
weights' 32 x 32 block scales broadcast to their rows). Nothing here runs on a tensor core or shares code with the
kernel path: operand values come from tables (``quant/deepseek_v41_native/reference.py``) and the step of
``tcgen05.mma kind::mxf8f6f4.block_scale scale_vec::1X`` is the arithmetic below, fitted and verified on B200 (IsoExec
``mm/checkpoint_tc_sm100/reference.py`` on the flash stack, GLM ``mm/glm_fp8_sm100/reference_ue8m0.py``), in binary64
where every intermediate is exact:

    one step, one output element, 32 positions k:
        p_k  = a_k * b_k * 2^(sa + sb)                                         exact
        E    = max(floor_log2 |D| if D != 0,
                   max over p_k != 0 of ef(a_k) + ef(b_k) + sa + sb);  0 if both are empty
               ef = the operand's exponent field, subnormals pinned to the format minimum (E4M3 -6, E2M1 0)
        T(x) = x truncated toward zero to a multiple of 2^(E - 25)
        D   <- RZ32(T(D) + sum_k T(p_k))       RZ32: toward zero to binary32, subnormals kept; a zero result is +0

A segment is one chain over its K positions in ascending order from D = +0. The segments of a projection (equal
lengths, whole 128-K blocks) are merged by the balanced adjacent-pair binary32 tree, lower K on the left; the
projection's root may be rounded once to BF16 (round to nearest even).
"""
from __future__ import annotations

import torch

from isoexec.ops.quant.deepseek_v41_native.reference import e2m1_values, e4m3_values, unpack_e2m1

_NEG = float("-inf")


def _floor_log2(x: torch.Tensor) -> torch.Tensor:
    """floor(log2 |x|) of nonzero finite binary64 (normal) values, from the exponent field (int64)."""
    return ((x.contiguous().view(torch.int64) >> 52) & 0x7FF) - 1023


def _pow2(e: torch.Tensor) -> torch.Tensor:
    return torch.ldexp(torch.ones_like(e, dtype=torch.float64), e.long())


def exponent_field(values: torch.Tensor, fmt: str) -> torch.Tensor:
    """max(floor_log2 |v|, format minimum) as binary64; -inf for zeros."""
    nonzero = values != 0
    e = _floor_log2(torch.where(nonzero, values, torch.ones_like(values))).double()
    e = torch.clamp(e, min=-6.0 if fmt == "e4m3" else 0.0)
    return torch.where(nonzero, e, torch.full_like(e, _NEG))


def _rz32(x: torch.Tensor) -> torch.Tensor:
    """binary64 (exactly representable sums) -> binary32 toward zero (subnormals kept, a zero result +0), as binary64."""
    f = x.float()
    over = f.double().abs() > x.abs()
    f = torch.where(over, (f.contiguous().view(torch.int32) - 1).view(torch.float32), f)
    if not bool(torch.isfinite(f).all()):
        raise ValueError("chain left the binary32 range")
    return torch.where(f == 0, torch.zeros_like(f), f).double()


def step(d, va, fa, vb, fb, se):
    """One K32 step for every output. d [M, N] binary64 (binary32 values); va / fa [M, 32] operand values and exponent
    fields of A, vb / fb [N, 32] of B; se [M, N] int64, the sum of the two scale exponents of this step."""
    products = va[:, None, :] * vb[None, :, :]                            # exact (<= 8 x 4 significant bits)
    e_products = (fa[:, None, :] + fb[None, :, :]).amax(-1) + se.double()  # -inf when every product is zero
    e_d = torch.where(d == 0, torch.full_like(d, _NEG), _floor_log2(torch.where(d == 0, 1.0, d)).double())
    e = torch.maximum(e_products, e_d)
    e = torch.where(torch.isinf(e), torch.zeros_like(e), e).long()
    shift = 25 - e                                                        # terms in units of 2^(E - 25)
    total = torch.trunc(d * _pow2(shift)) + torch.trunc(products * _pow2(shift + se)[:, :, None]).sum(-1)
    if bool((total.abs() >= 2.0 ** 52).any()):
        raise ValueError("step sum is not exact in binary64")
    return _rz32(total * _pow2(-shift))


def _operand(codes, fmt):
    if fmt == "e4m3":
        v = e4m3_values(codes)
    elif fmt == "e2m1":
        v = e2m1_values(unpack_e2m1(codes)) if codes.dtype in (torch.int8, torch.uint8) else e2m1_values(codes)
    else:
        raise ValueError(fmt)
    return v, exponent_field(v, fmt)


def segment(a, ea, b, eb, *, b_fmt="e4m3"):
    """The chain of one segment. a: E4M3 bytes [M, S]; ea: int64 scale exponents [M, S / 32]; b: weight codes [N, S]
    (E4M3 bytes, or E2M1 packed [N, S / 2] when ``b_fmt="e2m1"``); eb: int64 [N, S / 32] (one row per weight row).
    Returns binary32 [M, N]."""
    va, fa = _operand(a, "e4m3")
    vb, fb = _operand(b, b_fmt)
    m, length = va.shape
    d = torch.zeros((m, vb.shape[0]), dtype=torch.float64, device="cpu")
    for s in range(length // 32):
        k = slice(32 * s, 32 * s + 32)
        se = ea[:, s, None] + eb[None, :, s]
        d = step(d, va[:, k], fa[:, k], vb[:, k], fb[:, k], se)
    return d.float()


def tree(parts):
    """The balanced adjacent-pair binary32 tree, lower K on the left (one RN add a node)."""
    if len(parts) & (len(parts) - 1):
        raise ValueError("a power-of-two number of roots")
    while len(parts) > 1:
        parts = [parts[i] + parts[i + 1] for i in range(0, len(parts), 2)]
    return parts[0]


def project(a, a_scale, b, b_scale_rows, segments=1, *, b_fmt="e4m3", row_chunk=None):
    """All segments of the K range and their tree: binary32 [M, N].

    a: E4M3 bytes [M, K]; a_scale: UE8M0 bytes [M, K / 32]; b: E4M3 bytes [N, K] (or packed E2M1 [N, K / 2]);
    b_scale_rows: UE8M0 bytes [N, K / 32] (a 32 x 32 block scale broadcast to its 32 rows: ``rows_of_blocks``)."""
    a, b = a.detach().cpu(), b.detach().cpu()
    ea = a_scale.detach().cpu().view(torch.uint8).long() - 127
    eb = b_scale_rows.detach().cpu().view(torch.uint8).long() - 127
    m, k = a.shape
    if k % (segments * 128) or segments & (segments - 1):
        raise ValueError("a power-of-two number of segments of whole 128-K blocks")
    length = k // segments
    bl = length // 2 if b_fmt == "e2m1" else length
    if row_chunk is None:
        row_chunk = max(1, (1 << 24) // (32 * b.shape[0]))
    outs = []
    for r0 in range(0, m, row_chunk):
        r = slice(r0, r0 + row_chunk)
        parts = [segment(a[r, s * length:(s + 1) * length], ea[r, s * length // 32:(s + 1) * length // 32],
                         b[:, s * bl:(s + 1) * bl], eb[:, s * length // 32:(s + 1) * length // 32], b_fmt=b_fmt)
                 for s in range(segments)]
        outs.append(tree(parts))
    return torch.cat(outs)


def rows_of_blocks(block_scale: torch.Tensor, n: int) -> torch.Tensor:
    """UE8M0 bytes of 32 x 32 blocks ``[ceil(N / 32), K / 32]`` -> one row per weight row ``[N, K / 32]``."""
    return block_scale.view(torch.uint8).repeat_interleave(32, 0)[:n]
