"""FP32 ``mm`` on sm90 (the MoE router's ``route_score_fp32``): FP32 operands, FP32 accumulation, FP32 output.

The router's declared operand dtype is FP32, "never quantized" (``ops/moe/spec.ROUTER_DTYPE``), both runtimes pin
the IEEE FP32 matmul policy (``runtimes/precision.pin_fp32_ieee``), and the reference oracle is an IEEE FP32
matmul (``ops/moe/reference.ref_route_score``). The vendored Triton kernel truncates the operands to TF32 (13 of
24 significand bits lost), which violates the contract.

Two programs, chosen by the shape (K, N) only: never by M, and never by an operand's layout or address:

``x3`` (``csrc/mm_sm90_fp32x3.cuh``; K % 1024 == 0, N % 64 == 0; an operand whose rows are not 16-byte aligned is
copied to an aligned buffer first, the program never depends on an address): the router's production
program, on tensor cores. Every FP32 operand is split EXACTLY into three bf16 parts (h = rz(x), m = rz(x - h),
l = rz(x - h - m); h + m + l == x for finite |x| >= 2^-110), each K16 block is the 9 partial products as 9 wgmma
K16 steps on one FP32 accumulator, K is cut in 64-term units dealt round robin to 8 lanes (unit u -> lane u % 8),
and the 8 lanes are folded by the adjacent add.rn.f32 tree. The operands reach the tensor cores whole (no
truncation), every product is exact, the accumulator is FP32: the FP32 contract, with the tensor-core FP32
accumulation of every sm90 GEMM. Alloy reducer ``x3_wgmma_bf16_lanes8``; schedule_policy rule 3 (one segment,
G = 1) with lanes(8).

The router's A operand is the BF16 hidden state, whose FP32 value is the BF16 value: ``mm_fp32`` takes it as BF16
(:func:`supported`), and x3 then loads it as BF16, widens it in the kernel and issues 4 of the 9 steps of a block:
the m and l parts of a BF16 value are +0, and a step whose A operand is all +0 returns its accumulator (measured
on the device; ``csrc/mm_sm90_fp32x3.cuh`` "BF16 A"). Same lanes, units and fold; the bits of the FP32 program on
``a.float()`` (``tests/test_fp32_tiles_gpu.py``, every configuration, signed zeros, inf / NaN), without the FP32
copy of A.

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
#: Speed only: chosen on H100 at K 2048, N 256 by a tile sweep.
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
#: tile columns, pipeline stages). Speed only: chosen on H100 at K 2048, N 256 (Qwen3.5-35B-A3B's router) by a
#: tile sweep (every configuration bit-equal to the independent oracle at every M).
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
    """``a @ b`` is this module's: FP32 operands, or a BF16 ``a`` standing for its exact FP32 values."""
    return ((a.dtype is torch.float32 or a.dtype is torch.bfloat16) and b.dtype is torch.float32
            and a.dim() == 2 and b.dim() == 2
            and a.is_cuda and b.is_cuda and a.shape[1] == b.shape[0] and a.shape[0] > 0 and b.shape[1] > 0
            and a.shape[1] > 0)


def uses_x3(K: int, N: int) -> bool:
    """The program of a (K, N) shape: x3 when its constraints hold (the operands are made contiguous first)."""
    return K % 1024 == 0 and N % 64 == 0


#: Eager ticket buffers, one per (device index, stream): int32, zero, left zero by every launch. Never handed to a
#: launch that is being captured into a CUDA graph (see :func:`_tickets`).
_TICKETS: dict = {}
_STATS = {"aligned_copies": 0, "graph_tickets": 0}

#: x3 reads its operands as 16-byte vectors (TMA / cp.async): the base and the row pitch must be 16-byte aligned.
X3_ALIGN = 16


def stats() -> dict:
    """Counters of this module's layout work: operands copied to an aligned buffer for x3, and ticket buffers
    allocated for a captured launch. Neither is a numeric path."""
    return dict(_STATS)


def _tickets(device: torch.device, tiles: int) -> torch.Tensor:
    """A zeroed int32 buffer of at least ``tiles`` tickets that no other launch can be using.

    The x3 kernel counts the lane CTAs of a tile on its ticket and resets it; a ticket that is not zero on entry,
    or that two launches count on at once, makes a CTA fold partials that are not published yet (wrong numbers, no
    error). So every pointer handed to a launch must stay valid, zero and exclusive for as long as the launch can
    run:

    * a launch being captured into a CUDA graph gets its OWN buffer, allocated inside the capture: it lives in
      that graph's private pool for the graph's lifetime and its zero fill is a node of the graph, so every replay
      starts from zero whatever stream it replays on. The graph never holds a pointer into the eager cache, which
      can therefore grow (and a capture never grows or reuses another graph's buffer);
    * an eager launch takes the buffer of its (device, stream): launches on one stream are ordered, so the buffer
      is exclusive, and a buffer replaced by a larger one is released by the allocator in stream order.
    """
    if torch.cuda.is_current_stream_capturing():
        _STATS["graph_tickets"] += 1
        return torch.zeros(tiles, device=device, dtype=torch.int32)
    key = (device.index if device.index is not None else torch.cuda.current_device(),
           torch.cuda.current_stream(device).cuda_stream)
    tk = _TICKETS.get(key)
    if tk is None or tk.numel() < tiles:
        tk = torch.zeros(max(tiles, 4096, 2 * (0 if tk is None else tk.numel())), device=device, dtype=torch.int32)
        _TICKETS[key] = tk
    return tk


def workspace(device: torch.device, cfg: int, M: int, N: int):
    """(ws, tickets) for an x3 launch: the lane-CTA partials (LC * M * N fp32; a 1-element dummy at LC = 1) and the
    tile tickets (int32, zero, left zero by the kernel; :func:`_tickets` says whose)."""
    from ._extension import extension_fp32

    rw, _, lc, bn, _ = extension_fp32().configs_x3()[cfg]
    if lc == 1:  # one lane CTA: nothing to fold, the kernel reads neither buffer
        return (torch.empty(1, device=device, dtype=torch.float32), torch.empty(1, device=device, dtype=torch.int32))
    ws = torch.empty(lc * M * N, device=device, dtype=torch.float32)
    tiles = (N // bn) * -(-M // (64 * rw))
    return ws, _tickets(device, tiles)


def _x3_operand(t: torch.Tensor) -> torch.Tensor:
    """``t`` as x3 can load it: unit inner stride, base and row pitch 16-byte aligned; the same values.

    ``contiguous()`` is not enough: a contiguous view that starts inside its storage (``buf[1:].view(M, K)``) is
    returned as is, base 4 bytes off. Such an operand is COPIED to a fresh allocation (the CUDA allocator's blocks
    are 512-byte aligned). The program stays x3: it is chosen by (K, N) alone, never by an operand's address.
    """
    per = X3_ALIGN // t.element_size()  # elements per 16 bytes: 4 (fp32), 8 (a BF16 A)
    if t.stride(1) == 1 and t.stride(0) % per == 0 and t.data_ptr() % X3_ALIGN == 0:
        return t
    _STATS["aligned_copies"] += 1
    c = t.clone(memory_format=torch.contiguous_format)
    if c.data_ptr() % X3_ALIGN or c.stride(0) % per:  # K % 1024 == 0, a fresh block: cannot happen
        raise RuntimeError(f"x3 operand copy is not {X3_ALIGN}-byte aligned (ptr % {X3_ALIGN} = "
                           f"{c.data_ptr() % X3_ALIGN}, row pitch {c.stride(0)} elements)")
    return c


def _unit_rows(t: torch.Tensor) -> torch.Tensor:
    """``t`` with unit inner stride: as given, or a real copy. ``contiguous()`` is not that: torch calls a ``[K, 1]``
    view of a ``[1, K]`` tensor contiguous (a size-1 dimension's stride is ignored) and returns it with its inner
    stride ``K``, which the kernel refuses ("unit inner strides"). One row's backward ``x.t() @ g`` is that view."""
    return t if t.stride(1) == 1 else t.clone(memory_format=torch.contiguous_format)


def mm_fp32(a: torch.Tensor, b: torch.Tensor, *, cfg: int | None = None, x3: bool | None = None) -> torch.Tensor:
    """``a[M, K] @ b[K, N]`` in FP32 (``b = W.t()``): the x3 program when the shape allows it, else the ffma chain.

    ``a`` is FP32, or BF16 standing for ``a.float()`` (exact): x3 runs its BF16-A kernel (the same bits, fewer
    steps), ffma is handed the widened copy."""
    from ._extension import extension_fp32

    M, K = a.shape
    w = b.t()
    if x3 is None:
        x3 = uses_x3(K, w.shape[0])
    if not x3 and a.dtype is not torch.float32:
        a = a.to(torch.float32)
    if x3:
        a, w = _x3_operand(a), _x3_operand(w)
    else:  # ffma loads any row pitch and base (vector or scalar loads of the same values)
        a, w = _unit_rows(a), _unit_rows(w)
    c = torch.empty((M, w.shape[0]), device=a.device, dtype=torch.float32)
    if x3:
        k = x3_tile(M) if cfg is None else cfg
        ws, tk = workspace(a.device, k, M, w.shape[0])
        extension_fp32().run_x3(a, w, c, ws, tk, k)
    else:
        extension_fp32().run(a, w, c, tile(M) if cfg is None else cfg)
    return c


__all__ = ["TILES", "X3_TILES", "describe", "mm_fp32", "stats", "supported", "tile", "uses_x3", "workspace",
           "x3_tile"]
