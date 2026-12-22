"""Trainer routing, shared-expert and combination stages around the expert GEMM provider.
Router projection uses the installed autograd-aware MM override; placement-aware callers supply collective operations."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import torch.nn.functional as F

from isoexec.core.linear import packed_view
from isoexec.ops.moe.carriers import ExpertOutputs, RoutingResult
from isoexec.schema import Mlp as MlpSpec
from isoexec.ops.collectives.trainer import _identity, row_parallel_trainer
from isoexec.ops.mm.trainer import mm_trainer


class _RouteScoreBF16A(torch.autograd.Function):
    """``x.float() @ w.T`` for a BF16 ``x``, with the provider handed ``x`` itself (its BF16-A kernel: the bits of
    the FP32 GEMM on ``x.float()``, without the FP32 copy of the hidden state and without the partial products
    that are zero for a BF16 value).

    The backward is the one autograd derives for ``torch.mm(x.float(), w.t())``, call for call (``mm``'s
    ``grad @ mat2.T`` and, for a transposed-contiguous ``mat2``, ``(grad.T @ mat1).T``; then the cast's
    ``grad.to(x.dtype)``), so both gradients keep their bits (``tests/router_modes_gpu.py``)."""

    @staticmethod
    def forward(ctx, x, w):  # noqa: D102
        from isoexec.ops.mm import mm_batch_invariant as V

        ctx.save_for_backward(x, w)
        return V.matmul_persistent(x, w.t())

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):  # noqa: D102
        x, w = ctx.saved_tensors
        gx = torch.mm(grad, w).to(x.dtype) if ctx.needs_input_grad[0] else None
        gw = torch.mm(grad.t(), x.to(torch.float32)) if ctx.needs_input_grad[1] else None
        return gx, gw


def route_score_fp32(x: torch.Tensor, router_w: torch.Tensor) -> torch.Tensor:
    """Router scores ``x.float() @ router_w.float().T`` through the installed ``matmul_persistent`` provider,
    preserving autograd.

    One implementation for every caller and every autograd mode: the engine (no grad / inference mode), the
    trainer's scoring forward (no grad), its update forward (grad) and an activation-checkpoint recompute all
    reach the same installed provider with the same operands, so they score the same bits and select the same
    experts. Nothing here may branch on ``torch.is_grad_enabled()``, the batch size or an operand's address: a
    no-grad fast path that bypasses the installed provider (the stock persistent kernel, or a BF16-A ``tl.dot``)
    scores in TF32 while the grad path runs the FP32 x3 program, and changes top-k membership between
    rollout and update (``moe_sm90/tests/test_router_geometry_gpu.py``).

    The one branch is on the install and the operand dtype, the same in every mode: a provider that declares
    ``_isoexec_fp32_bf16_a`` (sm90 ``fp32_tiles``) takes a BF16 ``x`` as it is and computes the FP32 GEMM of its
    exact values, bit for bit the ``torch.mm`` below, without materialising ``x.float()``.
    """
    from isoexec.ops.mm import mm_batch_invariant as V

    w = router_w.to(torch.float32)
    if (x.dtype is torch.bfloat16 and x.dim() == 2 and x.is_cuda
            and getattr(V.matmul_persistent, "_isoexec_fp32_bf16_a", False)):
        return _RouteScoreBF16A.apply(x.contiguous(), w)
    return torch.mm(x.to(torch.float32).contiguous(), w.t())


def chain_sum_by_id_torch(ex: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``((ex[id0] + ex[id1]) + ...) + ex[id_{k-1}]`` per row, ids ascending (plain torch; any device)."""
    by_id = torch.gather(ex, -1, torch.argsort(idx, dim=-1))
    s = by_id[..., 0]
    for j in range(1, by_id.size(-1)):
        s = s + by_id[..., j]
    return s


class _ChainSumById(torch.autograd.Function):
    """The id-ordered chain sum. Forward: one fused kernel on CUDA (``moe_router_o2_kernel.chain_sum_by_id``),
    else the torch chain; both are the same IEEE additions in the same order. Backward: d s / d ex_j = 1, the
    incoming gradient broadcast over the k terms (what ``torch.sum``'s backward gives)."""

    @staticmethod
    def forward(ctx, ex, idx):
        ctx.k = ex.size(-1)
        fused = None
        if ex.is_cuda and ex.dim() == 2 and ex.dtype == torch.float32:
            from isoexec.ops.moe.moe_sm90.moe_router_o2_kernel import chain_sum_by_id

            fused = chain_sum_by_id(ex, idx)
        return fused if fused is not None else chain_sum_by_id_torch(ex, idx)

    @staticmethod
    def backward(ctx, g):
        return g.unsqueeze(-1).expand(*g.shape, ctx.k), None


def renorm_selected(vals: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Softmax over the selected top-k scores with the policy's normaliser (schedule_policy rule 2: a sum over
    data-selected coordinates is one FP32 chain from the first selected term in ascending expert ID):
    ``ex = exp(vals - amax(vals))``, ``s = ((ex[id0] + ex[id1]) + ...) + ex[id_{k-1}]``, ``p = ex / s``.
    The column order of ``vals``/``idx`` (selection order) is kept; only the sum's order is the id order.
    Differentiable. The engine's fused O2 router computes the same bits."""
    m = torch.amax(vals, dim=-1, keepdim=True)
    ex = torch.exp(vals - m)
    return ex / _ChainSumById.apply(ex, idx).unsqueeze(-1)


def route_mechanics_megatron(logits: torch.Tensor, spec: MlpSpec, want_scores_full: bool = True) -> RoutingResult:
    """Select sorted top-k experts and normalize their scores with :func:`renorm_selected` (the policy chain)."""
    from isoexec.ops.mm.mm_batch_invariant import softmax_batch_invariant

    vals, idx = torch.topk(logits, k=spec.top_k, dim=1, sorted=True)
    probs = renorm_selected(vals, idx)
    full = softmax_batch_invariant(logits, -1, torch.float32) if want_scores_full else None
    return RoutingResult(indices=idx.to(torch.int32), probs=probs.contiguous(), scores_full=full)


def route_mechanics_softmax(logits: torch.Tensor, spec: MlpSpec, want_scores_full: bool = True) -> RoutingResult:
    """Keep the original full-softmax mass of the selected experts."""
    from isoexec.ops.mm.mm_batch_invariant import softmax_batch_invariant

    full = softmax_batch_invariant(logits, -1, torch.float32)
    probs, indices = torch.topk(full, k=spec.top_k, dim=-1, sorted=True)
    return RoutingResult(indices.to(torch.int32), probs.contiguous(), full if want_scores_full else None)


def shared_glu_epilogue(inter: torch.Tensor) -> torch.Tensor:
    """Apply the shared GLU epilogue, preserving the SiLU, zero-offset, and product rounding steps."""
    x_glu, x_linear = torch.chunk(inter, 2, dim=-1)
    return F.silu(x_glu) * (x_linear + 0.0)


def shared_expert_glu(
    x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, *, epilogue=shared_glu_epilogue, mm=mm_trainer
) -> torch.Tensor:
    """Compute the shared expert's fused gate/up projection and GLU activation. ``mm`` is the
    projection's GEMM, ``y = x @ w.T``; an arch package that owns it passes its own."""
    inter = mm(x, packed_view(gate, up))
    return epilogue(inter)


def shared_expert_gate_score(x: torch.Tensor, expert_gate: torch.Tensor, *, mm=mm_trainer) -> torch.Tensor:
    """``torch.sigmoid(F.linear(x, gate_weight))`` -> ``[T, 1]`` in ``x.dtype`` (bf16), the shared
    expert's already-rounded gate. Same sharing rule as ``shared_expert_glu``."""
    logits = mm(x, expert_gate)  # F.linear(x, gate_weight) -> aten::mm chain (N=1, Triton)
    return torch.sigmoid(logits)


def shared_expert_megatron(
    x,
    gate,
    up,
    down,
    expert_gate,
    *,
    row_parallel=row_parallel_trainer,
    glu_epilogue=shared_glu_epilogue,
    tp_copy=_identity,
    mm=mm_trainer,
    gate_mm=mm_trainer,
) -> torch.Tensor:
    """Compute the shared expert and its optional BF16 sigmoid gate with trainer operators.
    ``mm`` / ``gate_mm`` are the fc1 and gate GEMMs (``y = x @ w.T``)."""
    h = shared_expert_glu(tp_copy(x), gate, up, epilogue=glu_epilogue, mm=mm)
    y = row_parallel(h, down)
    if expert_gate is not None:
        y = y * shared_expert_gate_score(x, expert_gate, mm=gate_mm)
    return y


def combine_fixed_order(routed: ExpertOutputs, shared: torch.Tensor | None) -> torch.Tensor:
    """``moe_combine_backward.fused_combine`` (what the trainer's rebound ``unpermute`` runs:
    ascending-expert k-order fp32 sum, no rounding) then mcore ``MoELayer.postprocess``'s
    ``output + shared_expert_output`` (fp32 + bf16 -> fp32). The bf16 round is the residual seam's."""
    from isoexec.ops.moe import fused_combine

    if routed.layout != "permuted":
        raise ValueError(f"combine_fixed_order expects permuted expert rows, got layout {routed.layout!r}")
    T = routed.routing.indices.shape[0]
    from isoexec.ops.moe import build_combine_rows

    rows = cast(Callable[..., torch.Tensor], build_combine_rows)(routed.extra, T, rows=routed.combine_rows)
    out = cast(Callable[..., torch.Tensor], fused_combine)(routed.rows, routed.extra, T, rows=rows)
    if shared is not None:
        out = out + shared
    return out


__all__ = [
    "combine_fixed_order",
    "chain_sum_by_id_torch",
    "renorm_selected",
    "route_mechanics_megatron",
    "route_score_fp32",
    "shared_expert_gate_score",
    "shared_expert_glu",
    "shared_expert_megatron",
    "shared_glu_epilogue",
]
