"""Clamped SwiGLU and ordered post-down route weights shared by BF16 and FP8 expert programs."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _swiglu(GU, Out, I: tl.constexpr, BLOCK: tl.constexpr):
    # ``glm_fp8_swiglu`` alone (BF16 rows), the unfused form used by the reference path
    row = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(GU + row * (2 * I) + k, k < I, 0.).to(tl.float32)
    up = tl.load(GU + row * (2 * I) + I + k, k < I, 0.).to(tl.float32)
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
             BLOCK: tl.constexpr, PEERS: tl.constexpr = False, PEER_SPAN: tl.constexpr = 0):
    # Read expert-major roots through slots in ascending global expert ID, then the shared root.
    tok = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    span = PEER_SPAN if PEER_SPAN else tl.num_programs(0) * SLOTS
    acc = tl.full((BLOCK,), 0., tl.float32)
    for slot in tl.static_range(TOPK):
        row = tl.load(Rows + tok * SLOTS + slot).to(tl.int64)
        root = _read_root(Roots, row, col, span, WIDTH, PEERS)
        w = tl.load(Weights + tok * TOPK + slot)
        acc = acc + root * w
    shared = tl.full((BLOCK,), 0., tl.float32)
    if SLOTS > TOPK:
        row = tl.load(Rows + tok * SLOTS + TOPK).to(tl.int64)
        shared = _read_root(Roots, row, col, span, WIDTH, PEERS)
    tl.store(Out + tok * WIDTH + col, acc + shared, col < WIDTH)


def swiglu(gu):
    """BF16 or FP32 gate|up roots ``[R, 2I]`` -> BF16 ``[R, I]`` (reference path)."""
    rows, inter = gu.shape[0], gu.shape[1] // 2
    h = torch.empty((rows, inter), dtype=torch.bfloat16, device=gu.device)
    if rows:
        _swiglu[(rows, triton.cdiv(inter, 256))](gu, h, inter, 256, enable_fp_fusion=False)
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
