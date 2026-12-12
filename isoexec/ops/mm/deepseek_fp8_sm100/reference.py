"""CPU reference of the block-scaled K32 chain reducers (``mxchain32.*.ue8m0``) of V4.1's low-bit GEMMs, exact binary64.
A segment chains ascending K from +0; segment roots merge by the adjacent-pair binary32 tree, lower K on the left."""
from __future__ import annotations

import torch

from isoexec.ops.quant.deepseek_v41_native.reference import e2m1_values, e4m3_values, unpack_e2m1

_NEG = float("-inf")


def _floor_log2(x: torch.Tensor) -> torch.Tensor:
    """floor(log2 |x|) of nonzero normal binary64 values (int64)."""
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
    """binary64 -> binary32 toward zero (subnormals kept, zero is +0), as binary64."""
    f = x.float()
    over = f.double().abs() > x.abs()
    f = torch.where(over, (f.contiguous().view(torch.int32) - 1).view(torch.float32), f)
    if not bool(torch.isfinite(f).all()):
        raise ValueError("chain left the binary32 range")
    return torch.where(f == 0, torch.zeros_like(f), f).double()


def step(d, va, fa, vb, fb, se):
    """One K32 MMA step: D and the products truncated to multiples of 2^(E - 25) (E their largest exponent), summed
    exactly, then rounded toward zero to binary32."""
    products = va[:, None, :] * vb[None, :, :]                            # exact
    e_products = (fa[:, None, :] + fb[None, :, :]).amax(-1) + se.double()  # -inf when every product is zero
    e_d = torch.where(d == 0, torch.full_like(d, _NEG), _floor_log2(torch.where(d == 0, 1.0, d)).double())
    e = torch.maximum(e_products, e_d)
    e = torch.where(torch.isinf(e), torch.zeros_like(e), e).long()
    shift = 25 - e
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
    """The chain of one segment over E4M3 ``a`` and ``b`` (E4M3, or packed E2M1), with scale exponents ``ea``/``eb``."""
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
    """All segments of K and their tree, binary32 ``[M, N]``; ``b_scale_rows`` per weight row (``rows_of_blocks``)."""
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
    """32x32 block scales ``[ceil(N / 32), K / 32]`` -> one row per weight row ``[N, K / 32]``."""
    return block_scale.view(torch.uint8).repeat_interleave(32, 0)[:n]
