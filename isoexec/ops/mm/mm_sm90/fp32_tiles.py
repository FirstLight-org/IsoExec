"""FP32 ``mm`` on sm90 (the MoE router's ``route_score_fp32``): FP32 operands, FP32 accumulation, FP32 output.

The router's declared operand dtype is FP32, "never quantized" (``ops/moe/spec.ROUTER_DTYPE``), both runtimes pin
the IEEE FP32 matmul policy (``runtimes/precision.pin_fp32_ieee``), and the reference oracle is an IEEE FP32
matmul (``ops/moe/reference.ref_route_score``). The vendored Triton kernel this module used to launch truncated
the operands to TF32 (13 of 24 significand bits lost); that violated the contract.

Two programs, chosen by the shape (K, N) and the operands' layout only, never by M:

``x3`` (``csrc/mm_sm90_fp32x3.cuh``; K % 1024 == 0, N % 8 == 0, 16-byte aligned rows): the router's production
program, on tensor cores. Every FP32 operand is split EXACTLY into three bf16 parts (h = rz(x), m = rz(x - h),
l = rz(x - h - m); h + m + l == x for finite |x| >= 2^-110), each K16 block is the 9 partial products as 9 wgmma
K16 steps on one FP32 accumulator, K is cut in 64-term units dealt round robin to 8 lanes (unit u -> lane u % 8),
and the 8 lanes are folded by the adjacent add.rn.f32 tree. The operands reach the tensor cores whole (no
truncation), every product is exact, the accumulator is FP32: the FP32 contract, with the tensor-core FP32
accumulation of every sm90 GEMM. Alloy reducer ``x3_wgmma_bf16_lanes8``; schedule_policy rule 3 (one segment,
G = 1) with lanes(8).

``ffma`` (``csrc/mm_sm90_fp32.cu``; every other FP32 shape): one ascending fma.rn.f32 chain per output from +0
(``alloy.primitives.fma32_f32``, G = 1).

The tile configurations (:func:`x3_tile`, :func:`tile`, functions of M only) decide ownership and staging, never
an element's arithmetic, so every configuration gives the same bits (``tests/test_fp32_tiles_gpu.py`` checks them
against independent oracles of both programs).
"""

from __future__ import annotations

from functools import lru_cache

import torch

#: (max M, (BM, BN, BK, TM, TN, stages, lookahead)) -> the compiled ffma configuration with those constants.
#: Speed only: chosen on H100 at K 2048, N 256 by the sweep in project-x kernels/section51_h100.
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

#: (max M, (RW, LW, LC, BN, stages)) -> the compiled x3 configuration (row warpgroups, lane warpgroups, lane CTAs,
#: tile columns, pipeline stages). Speed only: chosen on H100 at K 2048, N 256 (Qwen3.5-35B-A3B's router) by
#: project-x kernels/section51_h100 (every configuration bit-equal to the independent oracle at every M).
X3_TILES = (
    (64, (1, 2, 4, 8, 4)),
    (128, (1, 2, 4, 16, 4)),
    (256, (1, 2, 4, 32, 4)),
    (512, (1, 4, 2, 32, 4)),
    (812, (1, 4, 2, 64, 4)),
    (1 << 62, (2, 2, 2, 64, 2)),
)

@lru_cache(None)
def _index(cfg: tuple) -> int:
    from ._extension import extension_fp32

    return [tuple(c) for c in extension_fp32().configs()].index(tuple(cfg))


@lru_cache(None)
def _index_x3(cfg: tuple) -> int:
    from ._extension import extension_fp32

    return [tuple(c) for c in extension_fp32().configs_x3()].index(tuple(cfg))


@lru_cache(4096)
def tile(M: int) -> int:
    """The ffma configuration index for a launch of M rows (a function of M only)."""
    for m, cfg in TILES:
        if M <= m:
            return _index(cfg)
    raise AssertionError


@lru_cache(4096)
def x3_tile(M: int) -> int:
    """The x3 configuration index for a launch of M rows (a function of M only)."""
    for m, cfg in X3_TILES:
        if M <= m:
            return _index_x3(cfg)
    raise AssertionError


def describe(cfg: int, x3: bool = False) -> str:
    from ._extension import extension_fp32

    if x3:
        rw, lw, lc, bn, st = extension_fp32().configs_x3()[cfg]
        return (f"x3 tensor-core split, tile {64 * rw}x{bn}, {lw} lane warpgroup(s), {lc} lane CTA(s), "
                f"{st} TMA stages")
    bm, bn, bk, tm, tn, st, lk = extension_fp32().configs()[cfg]
    return f"ffma chain, tile {bm}x{bn}, BK {bk}, {tm}x{tn} per thread, {st} cp.async stages, {lk} chunks ahead"


def supported(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (a.dtype is torch.float32 and b.dtype is torch.float32 and a.dim() == 2 and b.dim() == 2
            and a.is_cuda and b.is_cuda and a.shape[1] == b.shape[0] and a.shape[0] > 0 and b.shape[1] > 0
            and a.shape[1] > 0)


def uses_x3(K: int, N: int) -> bool:
    """The program of a (K, N) shape: x3 when its constraints hold (the operands are made contiguous first)."""
    return K % 1024 == 0 and N % 64 == 0


_TICKETS: dict = {}


def workspace(device: torch.device, cfg: int, M: int, N: int):
    """(ws, tickets) for an x3 launch: the lane-CTA partials (LC * M * N fp32; a 1-element dummy at LC = 1) and the
    tile tickets (int32, zero, left zero by the kernel; one buffer per device and stream)."""
    from ._extension import extension_fp32

    rw, _, lc, bn, _ = extension_fp32().configs_x3()[cfg]
    ws = torch.empty(lc * M * N if lc > 1 else 1, device=device, dtype=torch.float32)
    tiles = (N // bn) * -(-M // (64 * rw))
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    tk = _TICKETS.get(key)
    if tk is None or tk.numel() < tiles:
        tk = torch.zeros(max(tiles, 4096), device=device, dtype=torch.int32)
        _TICKETS[key] = tk
    return ws, tk


def mm_fp32(a: torch.Tensor, b: torch.Tensor, *, cfg: int | None = None, x3: bool | None = None) -> torch.Tensor:
    """``a[M, K] @ b[K, N]`` in FP32 (``b = W.t()``): the x3 program when the shape allows it, else the ffma chain."""
    from ._extension import extension_fp32

    M, K = a.shape
    w = b.t()
    if x3 is None:
        x3 = uses_x3(K, w.shape[0])
    if a.stride(1) != 1 or (x3 and (a.stride(0) % 4 or a.data_ptr() % 16)):
        a = a.contiguous()
    if w.stride(1) != 1 or (x3 and (w.stride(0) % 4 or w.data_ptr() % 16)):
        w = w.contiguous()
    c = torch.empty((M, w.shape[0]), device=a.device, dtype=torch.float32)
    if x3:
        k = x3_tile(M) if cfg is None else cfg
        ws, tk = workspace(a.device, k, M, w.shape[0])
        extension_fp32().run_x3(a, w, c, ws, tk, k)
    else:
        extension_fp32().run(a, w, c, tile(M) if cfg is None else cfg)
    return c


__all__ = ["TILES", "X3_TILES", "describe", "mm_fp32", "supported", "tile", "uses_x3", "workspace", "x3_tile"]
