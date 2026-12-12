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


#: Rows up to which the no-grad router takes the narrow launch geometry of the same kernel.
ROUTER_NARROW_ROWS = 1024


def route_score_fp32(x: torch.Tensor, router_w: torch.Tensor) -> torch.Tensor:
    """Compute router scores with the trainer's deterministic FP32 GEMM, preserving autograd.

    Without grad on SM90, where aten::mm is the batch-invariant persistent kernel, small batches launch that same
    kernel with a narrower tile (``FP32_NARROW_CONFIG``): same K chain per element, same bits, more SMs.
    """
    w = router_w.to(torch.float32)
    if (not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2
            and x.size(0) > ROUTER_BF16A_ROWS and x.stride(1) == 1 and torch.cuda.get_device_capability(x.device) == (9, 0)
            and _persistent_mm_installed()):
        # The exact BF16->FP32 widening in registers instead of a materialised [T, H] FP32 copy: same
        # operand values into the same TF32 chain (isoexec/ops/moe/router_score.py).
        from isoexec.ops.moe.router_score import router_score_bf16a

        return router_score_bf16a(x, w.contiguous(), router_config(x.size(0), w.size(0)))
    a = x.to(torch.float32).contiguous()
    if (not torch.is_grad_enabled() and a.is_cuda
            and torch.cuda.get_device_capability(a.device) == (9, 0) and _persistent_mm_installed()):
        from isoexec.ops.mm import mm_batch_invariant as V

        # The persistent kernel itself: install_mm_sm90 wraps V.matmul_persistent (bf16 only; fp32 falls through).
        stock = getattr(V, "_isoexec_stock_matmul_persistent", V.matmul_persistent)
        return stock(a, w.t(), config=router_config(a.size(0), w.size(0)))
    return torch.mm(a, w.t())


# Above this many rows the in-register widening beats the cast + persistent kernel (H100: 4096 rows 23 vs
# 48 us of kernels; at 512 rows 17 vs 14 us, where the non-persistent tile loop costs more than the copy).
ROUTER_BF16A_ROWS = 1024


def router_config(m: int, n: int) -> dict:
    """Launch geometry of the no-grad FP32 router product on SM90 (measured on H100 for N = 256 experts).

    Geometry only: every element is the same chain of TF32 k8 WGMMA atoms in ascending K from a zero
    accumulator, whatever BLOCK_M/N/K and stages (``tests/test_router_geometry_gpu.py``), so all of these have the
    bits of the trainer's default geometry."""
    base = {"GROUP_SIZE_M": 8, "num_stages": 4, "num_warps": 4, "BLOCK_SIZE_M": 64, "BLOCK_SIZE_K": 64}
    if m <= 256:
        return {**base, "BLOCK_SIZE_N": 8}
    if m <= 512:
        return {**base, "BLOCK_SIZE_N": 16}
    if m <= ROUTER_NARROW_ROWS:
        return {**base, "BLOCK_SIZE_N": 64}
    if m <= 12288:
        return {**base, "BLOCK_SIZE_N": 128}
    return {**base, "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "num_warps": 8}


def _persistent_mm_installed() -> bool:
    """Whether aten::mm is served by the vendored persistent kernel (the MoE invariance install)."""
    from isoexec.ops.moe.moe_sm90 import moe_batch_invariant

    return moe_batch_invariant._matmul_invariance_lib is not None


def chain_sum_by_id_torch(ex: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``((ex[id0] + ex[id1]) + ...) + ex[id_{k-1}]`` per row, ids ascending (plain torch; any device)."""
    by_id = torch.gather(ex, -1, torch.argsort(idx, dim=-1))
    s = by_id[..., 0]
    for j in range(1, by_id.size(-1)):
        s = s + by_id[..., j]
    return s


class _ChainSumById(torch.autograd.Function):
    """The id-ordered chain sum. Forward: one fused kernel on SM90 CUDA (``moe_router_o2_kernel.chain_sum_by_id``),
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
