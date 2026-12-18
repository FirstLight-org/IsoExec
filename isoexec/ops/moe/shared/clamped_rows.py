"""Clamped SwiGLU and ordered post-down route weights shared by BF16 and FP8 expert programs."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from isoexec.core.triton_nonftz import div_rn


@triton.jit
def _swiglu(Gate, Up, Out, I: tl.constexpr, G_STRIDE: tl.constexpr, U_STRIDE: tl.constexpr,
            BLOCK: tl.constexpr, PRESERVE_SUBNORMALS: tl.constexpr = False):
    row = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(Gate + row * G_STRIDE + k, k < I, 0.).to(tl.float32)
    up = tl.load(Up + row * U_STRIDE + k, k < I, 0.).to(tl.float32)
    gate = tl.where(gate > 10., 10., gate)
    up = tl.where(up < -10., -10., up)
    up = tl.where(up > 10., 10., up)
    den = 1. + libdevice.exp(-gate)
    silu = div_rn(gate, den) if PRESERVE_SUBNORMALS else tl.div_rn(gate, den)
    tl.store(Out + row * I + k, silu * up, k < I)


@triton.jit
def _swiglu_backward(Gate, Up, DY, DG, DU, I: tl.constexpr, GS: tl.constexpr, US: tl.constexpr,
                     DS: tl.constexpr, WRITE_GATE: tl.constexpr, WRITE_UP: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < I
    gate = tl.load(Gate + row * GS + col, mask, 0.).to(tl.float32)
    up = tl.load(Up + row * US + col, mask, 0.).to(tl.float32)
    dy = tl.load(DY + row * DS + col, mask, 0.).to(tl.float32)
    g = tl.where(gate > 10., 10., gate)
    den = 1. + libdevice.exp(-g)
    # The pinned PyTorch clamp autograd returns zero exactly at either finite boundary.
    if WRITE_UP:
        s = div_rn(g, den)
        du = tl.where((up > -10.) & (up < 10.), dy * s, 0.)
        tl.store(DU + row * I + col, du, mask)
    if WRITE_GATE:
        u = tl.where(up < -10., -10., tl.where(up > 10., 10., up))
        sigmoid = div_rn(1., den)
        # Match the ATen FP32 SiLU backward, including the compiled contraction and the
        # multiplication by the other branch before SiLU backward sees its incoming grad.
        dg = ((dy * u) * sigmoid) * tl.fma(g, 1. - sigmoid, 1.)
        tl.store(DG + row * I + col, tl.where(gate < 10., dg, 0.), mask)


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


def swiglu_parts(gate, up, *, preserve_subnormals=False):
    """Clamp and multiply the two projections without packing weights or concatenating their outputs."""
    if (gate.ndim != 2 or up.shape != gate.shape or gate.dtype != up.dtype or gate.device != up.device or
            gate.stride(1) != 1 or up.stride(1) != 1 or gate.dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError("clamped SwiGLU expects equal row-contiguous BF16 or FP32 projections")
    rows, inter = gate.shape
    h = torch.empty((rows, inter), dtype=torch.bfloat16, device=gate.device)
    if rows and inter:
        block = 512
        _swiglu[(rows, triton.cdiv(inter, block))](gate, up, h, inter, gate.stride(0), up.stride(0),
                                                   block, preserve_subnormals, enable_fp_fusion=False,
                                                   **({"enable_reflect_ftz": False} if preserve_subnormals else {}))
    return h


class _ClampedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        if gate.dtype != torch.bfloat16:
            raise ValueError("the training binding expects the rounded BF16 projection operands")
        ctx.save_for_backward(gate, up)
        return swiglu_parts(gate, up, preserve_subnormals=True)

    @staticmethod
    def backward(ctx, dy):
        gate, up = ctx.saved_tensors
        need_gate, need_up = ctx.needs_input_grad
        if torch.is_grad_enabled():
            # Preserve higher-order autograd with the registered PyTorch definition.
            gate, up = gate.view_as(gate), up.view_as(up)
            inputs = [v for v, need in ((gate, need_gate), (up, need_up)) if need]
            y = (torch.nn.functional.silu(gate.float().clamp_max(10.)) * up.float().clamp(-10., 10.)).bfloat16()
            result = iter(torch.autograd.grad(y, inputs, dy, create_graph=True))
            return next(result) if need_gate else None, next(result) if need_up else None
        if dy.stride(1) != 1:
            dy = dy.contiguous()
        dg = torch.empty_like(dy, memory_format=torch.contiguous_format) if need_gate else None
        du = torch.empty_like(dy, memory_format=torch.contiguous_format) if need_up else None
        rows, width = gate.shape
        if rows and width:
            block = 512
            _swiglu_backward[(rows, triton.cdiv(width, block))](
                gate, up, dy, dg, du, width, gate.stride(0), up.stride(0), dy.stride(0), need_gate, need_up,
                block, enable_fp_fusion=False, enable_reflect_ftz=False,
            )
        return dg, du


def swiglu_parts_training(gate, up):
    """Clamped BF16 gate/up, one output rounding and separate exact gate/up adjoints."""
    return _ClampedSwiGLU.apply(gate, up)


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
