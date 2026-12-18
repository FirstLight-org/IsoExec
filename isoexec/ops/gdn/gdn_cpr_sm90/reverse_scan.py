"""The CPR trainer backward's chunk-local reverse scan of the gate gradient, with exact zeros, in one launch.

``exact_reverse_scan_kernel`` is FLA 0.5.2's ``chunk_local_cumsum_scalar_kernel`` (vendored_fla_bwd/ops/utils/cumsum.py)
specialised to the one layout the CPR backward launches -- packed varlen ``[1, T, H]`` fp32, time-major, reverse, no
scale -- with the same statements in the same order for the scan itself, so a row that has a nonzero addend at or
after it in its chunk gets the bits FLA's kernel returns under the same launch recipe (num_warps / num_stages:
``fla_backward._REVERSE_SPEC``). The one addition: a row with no nonzero addend at or after it in its chunk is
stored as exactly zero.

Why: FLA computes the reverse scan as ``sum(s) - cumsum(s) + s``. On such a row the exact answer is 0 and that
expression is the rounding residue of two summation orders of the same numbers (~1e-7 of the chunk's sum). Those
are the rows causally after every row that carries a cotangent: the trailing padding rows of a padded packed
sequence (TP / contiguous-CP host padding). A nonzero gate gradient there hands the layer below a cotangent on rows
that have none, which its convolution taps and last chunk carry into real rows.

The live rows are counted in the kernel with the same reverse scan on the 0/1 mask of the addends: counts of at most
``BT`` are exact in fp32 in any summation order, so the test ``count > 0`` is exact.
``fla_backward.reverse_cumsum_fla`` is the same recipe as two launches of FLA's own kernel (the addends, then
their mask); ``tests/test_backward_gpu.py`` holds the two equal bit for bit.

This module imports triton: import it only where a CUDA launch follows (``fla_backward.reverse_cumsum``).
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T"])
def exact_reverse_scan_kernel(
    s,
    o,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
):
    i_t, i_h = tl.program_id(0).to(tl.int64), tl.program_id(1)
    i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
    bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T = eos - bos

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    p_s = s + bos*H + i_h + o_t * H
    p_o = o + bos*H + i_h + o_t * H
    # [BT] -- FLA's scan, statement for statement
    b_s = tl.load(p_s, mask=m_t, other=0.0).to(tl.float32)
    b_o = tl.cumsum(b_s, axis=0)
    b_z = tl.sum(b_s, axis=0)
    b_o = -b_o + b_z[None] + b_s
    # the number of nonzero addends at or after each row of the chunk: small integers, exact in fp32
    b_n = tl.where(b_s != 0, 1.0, 0.0)
    b_live = -tl.cumsum(b_n, axis=0) + tl.sum(b_n, axis=0)[None] + b_n
    b_o = tl.where(b_live > 0, b_o, 0.0)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_t)


__all__ = ["exact_reverse_scan_kernel"]
