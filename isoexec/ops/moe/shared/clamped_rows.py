"""Clamped SwiGLU and ordered post-down route weights shared by BF16 and FP8 expert programs."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _swiglu(Gate, Up, Out, I: tl.constexpr, G_STRIDE: tl.constexpr, U_STRIDE: tl.constexpr,
            BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(Gate + row * G_STRIDE + k, k < I, 0.).to(tl.float32)
    up = tl.load(Up + row * U_STRIDE + k, k < I, 0.).to(tl.float32)
    gate = tl.where(gate > 10., 10., gate)
    up = tl.where(up < -10., -10., up)
    up = tl.where(up > 10., 10., up)
    silu = tl.div_rn(gate, 1. + libdevice.exp(-gate))
    tl.store(Out + row * I + k, silu * up, k < I)


@triton.jit
def _read_root(Roots, row, cols, n, WIDTH: tl.constexpr, PEERS: tl.constexpr):
    if PEERS:
        base = tl.load(Roots + row // n).to(tl.pointer_type(tl.float32))
        row = row % n
    else:
        base = Roots
    return tl.load(base + row * WIDTH + cols, cols < WIDTH, 0.)


@triton.jit
def _combine(Roots, Rows, Weights, Out, WIDTH: tl.constexpr, TOPK: tl.constexpr, SLOTS: tl.constexpr,
             BLOCK: tl.constexpr, PEERS: tl.constexpr = False, PEER_SPAN: tl.constexpr = 0,
             HOME_SLOTS: tl.constexpr = False):
    # Read expert-major roots through slots in ascending global expert ID, then the shared root.
    tok = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    span = PEER_SPAN if PEER_SPAN else tl.num_programs(0) * SLOTS
    acc = tl.full((BLOCK,), 0., tl.float32)
    for slot in tl.static_range(TOPK):
        if HOME_SLOTS:
            row = tok * SLOTS + slot
        else:
            row = tl.load(Rows + tok * SLOTS + slot).to(tl.int64)
        root = _read_root(Roots, row, col, span, WIDTH, PEERS)
        w = tl.load(Weights + tok * TOPK + slot)
        acc = acc + root * w
    shared = tl.full((BLOCK,), 0., tl.float32)
    if HOME_SLOTS:
        # Returned roots are already in token/slot order. The local shared expert is a separate row.
        shared = tl.load(Rows + tok * WIDTH + col, col < WIDTH, 0.).to(tl.float32)
    elif SLOTS > TOPK:
        row = tl.load(Rows + tok * SLOTS + TOPK).to(tl.int64)
        shared = _read_root(Roots, row, col, span, WIDTH, PEERS)
    tl.store(Out + tok * WIDTH + col, acc + shared, col < WIDTH)


def swiglu(gu):
    """BF16 or FP32 gate|up roots ``[R, 2I]`` -> BF16 ``[R, I]`` (reference path)."""
    return swiglu_parts(*gu.chunk(2, dim=-1))


def swiglu_parts(gate, up):
    """Clamp and multiply the two projections without packing weights or concatenating their outputs."""
    if (gate.ndim != 2 or up.shape != gate.shape or gate.dtype != up.dtype or gate.device != up.device or
            gate.stride(1) != 1 or up.stride(1) != 1 or gate.dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError("clamped SwiGLU expects equal row-contiguous BF16 or FP32 projections")
    rows, inter = gate.shape
    h = torch.empty((rows, inter), dtype=torch.bfloat16, device=gate.device)
    if rows:
        block = 512
        _swiglu[(rows, triton.cdiv(inter, block))](gate, up, h, inter, gate.stride(0), up.stride(0),
                                                   block, enable_fp_fusion=False)
    return h


def fold_expert_roots(roots, rows, weights, width):
    """Read BF16 or FP32 expert rows in slot order and return the once-rounded BF16 result."""
    tokens, slots = rows.shape
    top_k = weights.shape[1]
    out = torch.empty((tokens, width), dtype=torch.bfloat16, device=roots.device)
    if tokens:
        _combine[(tokens, triton.cdiv(width, 256))](roots, rows, weights, out, width, top_k, slots, 256,
                                                    enable_fp_fusion=False)
    return out



def fold_returned_roots(roots, weights, shared):
    """FP32 returned expert roots [T, K, H] folded on their token home, with the local BF16 shared expert."""
    tokens, top_k, width = roots.shape
    if (roots.dtype != torch.float32 or weights.dtype != torch.float32 or shared.dtype != torch.bfloat16 or
            not roots.is_contiguous() or not weights.is_contiguous() or not shared.is_contiguous() or
            weights.shape != (tokens, top_k) or shared.shape != (tokens, width)):
        raise ValueError("invalid returned expert rows, scores or shared expert rows")
    out = torch.empty_like(shared)
    if tokens:
        _combine[(tokens, triton.cdiv(width, 256))](roots, shared, weights, out, width, top_k, top_k, 256,
                                                    HOME_SLOTS=True, enable_fp_fusion=False)
    return out
