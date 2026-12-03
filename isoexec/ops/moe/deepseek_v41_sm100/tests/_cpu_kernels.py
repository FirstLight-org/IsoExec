"""CPU stand-ins of the CUDA kernels under the V4.1 BF16 MoE trainer, for multi-process Gloo tests of its distributed
layer (the fixed-order exchange, TP homes, the replicated-gradient sums) without a GPU.

Each stand-in states the kernel's contract, not its arithmetic: routing is router_sm100's own torch reference
(``route_reference`` / ``route_backward_reference``, the declared program), every GEMM is one float64 chain per
output rounded once (to FP32, then to the kernel's output dtype), the plan is a stable counting sort, the fold one
FP32 chain per token in canonical slot order. What the tests rely on is what the kernels guarantee too: every output
row depends only on its own input row and its expert's weights (so a row has the same bits on any owner, at any EP
degree), and nothing depends on the batch it shares a launch with. ``installed()`` patches the module attributes the
trainer looks up at call time and restores them on exit.
"""
from __future__ import annotations

import contextlib
from types import SimpleNamespace

import torch


def _mm(a, b):
    """``a [M, K] @ b [K, N]`` -> FP32: one float64 product chain per output, rounded once; row-independent."""
    if a.size(0) == 0 or b.size(1) == 0:
        return torch.zeros((a.size(0), b.size(1)), dtype=torch.float32)
    return (a.double().unsqueeze(2) * b.double().unsqueeze(0)).sum(1).float()


def _segments(offsets):
    b = [int(v) for v in offsets.tolist()]
    return list(zip(b[:-1], b[1:]))


# ------------------------------------------------------------------------------------------- moe_sm100.ops
def route(indices, num_experts):
    """moe_sm100's exact-rank plan: grouped rows expert-major, an expert's rows in flat route order (stable)."""
    T, S = indices.shape
    flat = indices.reshape(-1).long()
    order = torch.argsort(flat, stable=True)                    # grouped row j -> flat route order[j]
    counts = torch.bincount(flat, minlength=num_experts)
    offsets = torch.zeros(num_experts + 1, dtype=torch.int32)
    offsets[1:] = counts.cumsum(0).to(torch.int32)
    restore = torch.empty(T * S, dtype=torch.int32)
    restore[order] = torch.arange(T * S, dtype=torch.int32)
    restore = restore.view(T, S)
    grouped = SimpleNamespace(offsets=offsets, rows=T * S, tiles=None, total=None)
    return SimpleNamespace(grouped=grouped, indices=indices, inverse=order.to(torch.int32), restore=restore,
                           combine_rows=restore.clone())


def dispatch(x, probs, plan):
    k = plan.indices.size(1)
    src = plan.inverse.long()
    return x.index_select(0, torch.div(src, k, rounding_mode="floor")).contiguous(), probs.reshape(-1)[src].contiguous()


def fc1(x, weight, plan, *, out=None):
    out = torch.empty((x.size(0), weight.size(1)), dtype=x.dtype)
    for e, (lo, hi) in enumerate(_segments(plan.offsets)):
        if hi > lo:
            out[lo:hi] = _mm(x[lo:hi], weight[e].t()).to(x.dtype)
    return out


def fc2(x, down, plan, *, leaves=8, out=None):
    out = torch.empty((x.size(0), down.size(1)), dtype=torch.float32)
    for e, (lo, hi) in enumerate(_segments(plan.offsets)):
        if hi > lo:
            out[lo:hi] = _mm(x[lo:hi], down[e].t()).to(x.dtype).float()      # a BF16-valued root, stored FP32
    return out


def _fold(rows_f32, combine_rows, dtype=torch.bfloat16):
    T = combine_rows.size(0)
    out = torch.empty((T, rows_f32.size(1)), dtype=dtype)
    for t in range(T):
        idx = combine_rows[t].long()
        acc = rows_f32[idx[0]].clone()
        for j in idx[1:]:
            acc = acc + rows_f32[j]
        out[t] = acc.to(dtype)
    return out


def combine(rows, plan, *, dtype=torch.bfloat16, out=None):
    return _fold(rows, plan.combine_rows, dtype)


# ------------------------------------------------------------------------------- deepseek_v41_sm100.rows
def fold_rows(rows_f32, combine_rows):
    return _fold(rows_f32, combine_rows)


def dgrad(rows_bf16, w, offsets, out=None):
    if out is None:
        out = torch.empty((rows_bf16.size(0), w.size(2)), dtype=torch.float32)
    for e, (lo, hi) in enumerate(_segments(offsets)):
        if hi > lo:
            out[lo:hi] = _mm(rows_bf16[lo:hi], w[e])
    return out


def wgrad(dy_bf16, x_bf16, offsets, groups):
    out = torch.zeros((groups, dy_bf16.size(1), x_bf16.size(1)), dtype=torch.float32)
    for e, (lo, hi) in enumerate(_segments(offsets)[:groups]):
        if hi > lo:
            out[e] = _mm(dy_bf16[lo:hi].t(), x_bf16[lo:hi])
    return out


# ------------------------------------------------------------------------------------------ router_sm100
def route_fused(x, router_w, *, routing, top_k, n_group=1, topk_group=1, expert_bias=None, routed_scale=1.0,
                num_shared=0, mask=None, return_logits=False, renorm="eps"):
    from isoexec.ops.moe.router_sm100.reference import route_reference

    logits = _mm(x, router_w.t())
    idx, w = route_reference(logits, routing=routing, top_k=top_k, n_group=n_group, topk_group=topk_group,
                             expert_bias=expert_bias, routed_scale=routed_scale, num_shared=num_shared, mask=mask,
                             renorm=renorm)
    return (idx, w, logits) if return_logits else (idx, w)


def route_backward(dp, x, router_w, logits, *, routing, top_k, n_group=1, topk_group=1, expert_bias=None,
                   routed_scale=1.0, num_shared=0, mask=None, seg_t=None, renorm="eps"):
    from isoexec.ops.moe.router_sm100.reference import route_backward_reference

    if logits.size(0) == 0:
        return (x.new_empty(x.shape), torch.zeros(router_w.shape, dtype=torch.float32),
                torch.empty((0, top_k)), torch.empty((0, top_k + num_shared), dtype=torch.int32))
    return route_backward_reference(dp, x, router_w, logits, routing=routing, top_k=top_k, n_group=n_group,
                                    topk_group=topk_group, expert_bias=expert_bias, routed_scale=routed_scale,
                                    num_shared=num_shared, mask=mask, seg_t=seg_t, renorm=renorm)


@contextlib.contextmanager
def installed():
    """Patch the trainer's kernel entry points with the CPU stand-ins (module attributes, restored on exit)."""
    from isoexec.ops.moe.deepseek_v41_sm100 import rows
    from isoexec.ops.moe.moe_sm100 import ops as base
    from isoexec.ops.moe.router_sm100 import ops as router

    here = globals()
    patches = [(base, name, here[name]) for name in ("route", "dispatch", "fc1", "fc2", "combine")]
    patches += [(rows, name, here[name]) for name in ("fold_rows", "dgrad", "wgrad")]
    patches += [(rows, "bind_device", lambda t: None)]
    patches += [(router, name, here[name]) for name in ("route_fused", "route_backward")]
    saved = [(module, name, getattr(module, name)) for module, name, _ in patches]
    try:
        for module, name, fn in patches:
            setattr(module, name, fn)
        yield
    finally:
        for module, name, fn in saved:
            setattr(module, name, fn)
