"""BF16 expert projections over individually registered weights and the dense GEMM's FP32 reduction tree."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os

import torch

from isoexec.ops.mm.mm_sm100 import segments

from ._extension import extension
from .ops import GroupedPlan
from .owner_layout import projection_layout


def grouped_leaves(width, k, paired, target_batch):
    if not segments.supported(k, width) or width % (64 if paired else 8):
        return None
    leaves = segments.schedule(k, 1, segments.Region(width, target_batch)).G
    return leaves if leaves in (1, 2, 4) and k % (64 * leaves) == 0 else None


_QUALIFIED = {(True, 2048, 4096, 1), (True, 2048, 4096, 2), (False, 4096, 2048, 1)}


@lru_cache(maxsize=256)
def measured_actor_projection(capability, width, k, paired, leaves, target_batch):
    """Select by the actual matrix and reduction tree. Multiple deployment declarations may produce that tree."""
    return (capability == (10, 0) and (paired, width, k, leaves) in _QUALIFIED
            and grouped_leaves(width, k, paired, target_batch) == leaves)


def token_tile_for(capability, *, width, k, paired, leaves, target_batch, routes, experts):
    """Sparse BF16 projections qualified with the declared logical K leaves on SM100."""
    if routes <= 0 or not measured_actor_projection(capability, width, k, paired, leaves, target_batch):
        return 0
    if routes <= 8 * experts:
        return 32
    if routes <= 16 * experts:
        return 64
    if routes <= 128 * experts:
        return 128
    return 0


@dataclass
class _TrainingMaps:
    signature: tuple
    forward: torch.Tensor
    input_gradient: tuple | None = None
    weight_pointers: torch.Tensor | None = None


@dataclass
class ExpertLinear:
    """TMA descriptors for one or two same-shaped projections per expert, in expert-major order."""

    maps: torch.Tensor
    weights: tuple
    experts: int
    width: int
    k: int
    paired: bool
    leaves: int
    token_tile: int
    target_batch: int | None
    training_maps: _TrainingMaps | None = None

    @classmethod
    def bind(cls, parameters, *, paired: bool, target_batch: int | None, token_tile=None, map_store=None):
        weights = tuple(parameters)
        projections = 2 if paired else 1
        if not weights or len(weights) % projections:
            raise ValueError("expected a complete set of grouped expert weights")
        first = weights[0]
        if first.ndim != 2 or not first.is_cuda or first.dtype != torch.bfloat16:
            raise ValueError("expected BF16 CUDA projection weights [out_features, in_features]")
        width, k = first.shape
        # Paired gate/up are two declared regions with the same geometry.
        leaves = grouped_leaves(width, k, paired, target_batch)
        if leaves is None:
            raise ValueError(f"unsupported grouped BF16 projection geometry {(width, k, paired, target_batch)}")
        if token_tile is None:
            token_tile = int(os.environ.get("ISOEXEC_GROUPED_BF16_TOKEN_TILE", "0"))
        if token_tile not in (0, 16, 32, 64, 128):
            raise ValueError("ISOEXEC_GROUPED_BF16_TOKEN_TILE must be 0, 16, 32, 64, or 128")
        if token_tile == 128 and (leaves > 2 or width % 512):
            token_tile = 0
        if width % 256:
            token_tile = 0
        box = 128 if token_tile else 64
        record = None
        if map_store is None:
            maps = extension().projection_maps(weights, box)
        else:
            # Stream-local publication preserves the order of map upload and kernel consumption.
            # The actual autograd edges remain the current microbatch's named weight aliases.
            key = (first.device, torch.cuda.current_stream(first.device).cuda_stream, paired, box, width, k)
            signature = tuple((w.data_ptr(), w.stride()) for w in weights)
            record = map_store.get(key)
            if record is None or record.signature != signature:
                maps = extension().projection_maps(weights, box)
                record = map_store[key] = _TrainingMaps(signature, maps)
            maps = record.forward
        return cls(maps, weights, len(weights) // projections, width, k, paired, leaves, token_tile, target_batch,
                   record)

    def refresh(self, parameters):
        """Retarget descriptors at the same device address, including any graph already using that table."""
        weights = tuple(parameters)
        if len(weights) != len(self.weights) or any(w.shape != (self.width, self.k) or
                w.dtype != torch.bfloat16 or w.device != self.maps.device for w in weights):
            raise ValueError("the expert region geometry changed across weight refresh")
        self.maps.copy_(extension().projection_maps(weights, 128 if self.token_tile else 64))
        self.weights = weights

    def __call__(self, rows: torch.Tensor, plan: GroupedPlan):
        """Project sorted rows. The one BF16 store follows the FP32 adjacent-pair tree."""
        if torch.is_grad_enabled() and (rows.requires_grad or any(w.requires_grad for w in self.weights)):
            return _Linear.apply(rows, plan, self, *self.weights)
        return self.forward(rows, plan)

    def forward(self, rows: torch.Tensor, plan: GroupedPlan, *, clamped_swiglu=False):
        if (rows.dtype != torch.bfloat16 or rows.device != self.maps.device or rows.ndim != 2
                or rows.shape != (plan.rows, self.k) or not rows.is_contiguous() or plan.experts != self.experts
                or plan.tiles.device != rows.device or plan.total.device != rows.device):
            raise ValueError("grouped projection operands disagree with the bound weights and row plan")
        if clamped_swiglu and (torch.is_grad_enabled() or not self.paired or not self.token_tile):
            raise ValueError("the clamped fused projection needs a sparse token tile and inference mode")
        n = self.width * (2 if self.paired and not clamped_swiglu else 1)
        out = rows.new_empty((plan.rows, n))
        if plan.rows:
            extension().segmented_linear(rows, self.maps, plan.tiles, plan.total, out, self.leaves, self.width,
                                         self.token_tile, clamped_swiglu)
        return out


class _Linear(torch.autograd.Function):
    """Grouped forward with the existing BF16 provider's dgrad and wgrad on each expert's token slice."""

    @staticmethod
    def forward(ctx, rows, plan, projection, *weights):
        from isoexec.ops.mm.wgrad import fusable

        ctx.save_for_backward(rows, plan.offsets, plan.tiles, *weights)
        ctx.target_batch = getattr(projection, "target_batch", None)
        ctx.training_bounds = getattr(plan, "training_bounds", None)
        ctx.training_maps = getattr(projection, "training_maps", None)
        layouts = getattr(plan, "training_layouts", None)
        ctx.work = layouts[0 if projection.paired else 1] if layouts else None
        ctx.width, ctx.fields, ctx.leaves = projection.width, 2 if projection.paired else 1, projection.leaves
        # Only the explicit segmented linear's backward uses Megatron's fused wgrad sink.
        ctx.sinks = [fusable(w) if ctx.leaves > 1 and w.requires_grad else None for w in weights]
        return projection.forward(rows, plan)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        from isoexec.ops.mm.wgrad import weight_grad

        rows, offsets, route_tiles, *weights = ctx.saved_tensors
        bounds = ctx.training_bounds if ctx.training_bounds is not None else offsets.tolist()
        use_dx = use_dw = use_tma = False
        work = ctx.work
        if work is None and rows.is_cuda:
            cap = torch.cuda.get_device_capability(rows.device)
            fields, k = ctx.fields, rows.size(1)
            if measured_actor_projection(cap, ctx.width, k, fields == 2, ctx.leaves, ctx.target_batch):
                counts = tuple(end - start for start, end in zip(bounds, bounds[1:]))
                sms = torch.cuda.get_device_properties(rows.device).multi_processor_count
                work = projection_layout(counts, k, fields * ctx.width, fields, sms)
        if work is not None and work.grouped:
            use_dx, use_dw, use_tma = work.dx, True, work.dx_tma
        dx_override = os.environ.get("ISOEXEC_GROUPED_BF16_DGRAD")
        dw_override = os.environ.get("ISOEXEC_GROUPED_BF16_WGRAD")
        grouped_dx = None
        if (use_dx if dx_override is None else dx_override == "1") and ctx.needs_input_grad[0]:
            from .grouped_dgrad import input_grad

            grouped_dx = input_grad(dy, weights, bounds, ctx.fields, ctx.width, offsets=offsets,
                                    use_tma=use_tma, map_record=ctx.training_maps, route_tiles=route_tiles)
        dx = grouped_dx if grouped_dx is not None else (torch.empty_like(rows) if ctx.needs_input_grad[0] else None)
        grouped_dw = None
        if (use_dw if dw_override is None else dw_override == "1") and any(ctx.needs_input_grad[3:]):
            from .grouped_wgrad import weight_grads

            grouped_dw = weight_grads(rows, dy, bounds, ctx.fields, ctx.width, ctx.needs_input_grad[3:], ctx.sinks,
                                      offsets=offsets, route_tiles=route_tiles)
        dweights = [None] * len(weights) if grouped_dw is None else grouped_dw
        if (dx is None or grouped_dx is not None) and (grouped_dw is not None or not any(ctx.needs_input_grad[3:])):
            return dx, None, None, *dweights
        for e, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
            if lo == hi:
                continue
            x = rows[lo:hi]
            for field in range(ctx.fields):
                i = e * ctx.fields + field
                w = weights[i]
                grad = dy[lo:hi, field * ctx.width:(field + 1) * ctx.width].contiguous()
                if dx is not None and grouped_dx is None:
                    if ctx.leaves > 1:
                        # Match _MmFn.backward even in a runtime that overrides the default mm overload.
                        part = torch.ops.aten.mm.out(grad, w, out=torch.empty_like(x))
                    else:
                        part = torch.mm(grad, w)
                    if field:
                        dx[lo:hi].add_(part)
                    else:
                        dx[lo:hi].copy_(part)
                if grouped_dw is None and ctx.needs_input_grad[3 + i]:
                    dweights[i] = (weight_grad(grad, x, w, ctx.sinks[i]) if ctx.leaves > 1
                                   else torch.mm(grad.t(), x))
        return dx, None, None, *dweights
