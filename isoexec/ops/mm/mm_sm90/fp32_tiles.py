"""FP32 ``mm`` on sm90 (the MoE router's ``route_score_fp32``): FP32 operands, one FFMA chain per output.

The router's declared operand dtype is FP32, "never quantized" (``ops/moe/spec.ROUTER_DTYPE``), both runtimes pin
the IEEE FP32 matmul policy (``runtimes/precision.pin_fp32_ieee``), and the reference oracle is an IEEE FP32
matmul (``ops/moe/reference.ref_route_score``). The vendored Triton kernel this module used to launch runs an fp32
``tl.dot`` on the TF32 tensor-core path (Triton's default ``input_precision``): its operands reach the tensor
cores truncated to TF32, so the router weight lost 13 of its 24 significand bits. That violated the contract.

The program now (``csrc/mm_sm90_fp32.cu``), for every output: ``acc = +0; for k ascending: acc = fma.rn.f32(a[m,
k], w[n, k], acc)``; written once. No K split, nothing exchanged across threads. It is ``alloy.primitives.fma32_f32``
over the whole K axis (schedule_policy rule 3 with no registered reducer cost: G = 1). The tile configuration
(:func:`tile`, a function of M only) decides ownership and staging, never an element's arithmetic, so every
configuration gives the same bits (``tests/test_fp32_tiles_gpu.py`` checks them against an independent chain).
"""

from __future__ import annotations

from functools import lru_cache

import torch

#: (max M, (BM, BN, BK, TM, TN, stages, lookahead)) -> the compiled configuration of csrc/mm_sm90_fp32.cu with
#: those constants. Speed only: chosen on H100 at K 2048, N 256 (Qwen3.5-35B-A3B's router) by the sweep in
#: project-x kernels/section51_h100 (every configuration bit-equal to the independent chain at every M).
TILES = (
    (64, (8, 16, 128, 1, 1, 4, 4)),
    (128, (16, 16, 128, 1, 1, 4, 4)),
    (256, (16, 32, 128, 2, 2, 4, 3)),
    (512, (32, 32, 64, 2, 4, 4, 2)),
    (2048, (32, 64, 32, 4, 4, 4, 2)),
    (6144, (128, 64, 32, 8, 4, 3, 1)),
    (12288, (64, 64, 32, 4, 4, 4, 2)),
    (18432, (128, 128, 32, 8, 8, 3, 1)),
    (1 << 62, (128, 64, 32, 8, 4, 3, 1)),
)


@lru_cache(None)
def _index(cfg: tuple) -> int:
    from ._extension import extension_fp32

    return [tuple(c) for c in extension_fp32().configs()].index(tuple(cfg))


@lru_cache(4096)
def tile(M: int) -> int:
    """The configuration index for a launch of M rows (a function of M only)."""
    for m, cfg in TILES:
        if M <= m:
            return _index(cfg)
    raise AssertionError


def describe(cfg: int) -> str:
    from ._extension import extension_fp32

    bm, bn, bk, tm, tn, st, lk = extension_fp32().configs()[cfg]
    return f"ffma chain, tile {bm}x{bn}, BK {bk}, {tm}x{tn} per thread, {st} cp.async stages, {lk} chunks ahead"


def supported(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (a.dtype is torch.float32 and b.dtype is torch.float32 and a.dim() == 2 and b.dim() == 2
            and a.is_cuda and b.is_cuda and a.shape[1] == b.shape[0] and a.shape[0] > 0 and b.shape[1] > 0
            and a.shape[1] > 0)


def mm_fp32(a: torch.Tensor, b: torch.Tensor, *, cfg: int | None = None) -> torch.Tensor:
    """``a[M, K] @ b[K, N]`` in FP32 (``b = W.t()``): one ascending fma.rn.f32 chain per output from +0."""
    from ._extension import extension_fp32

    M = a.shape[0]
    w = b.t()
    if a.stride(1) != 1:
        a = a.contiguous()
    if w.stride(1) != 1:
        w = w.contiguous()
    c = torch.empty((M, w.shape[0]), device=a.device, dtype=torch.float32)
    extension_fp32().run(a, w, c, tile(M) if cfg is None else cfg)
    return c


__all__ = ["TILES", "describe", "mm_fp32", "supported", "tile"]
