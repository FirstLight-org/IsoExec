"""Bind GLM's clamped SwiGLU and post-down FP32 weighting to the shared grouped BF16 linear kernel."""
import os
from dataclasses import replace
from itertools import accumulate

import torch

from isoexec.ops.moe.moe_sm100 import ops
from isoexec.ops.moe.moe_sm100.grouped_linear import (ExpertLinear, actor_gradient_plan, actor_workload, dominant_owner,
                                                      grouped_leaves, measured_actor_projection, token_tile_for)
from isoexec.ops.moe.shared.clamped_rows import fold_expert_roots, swiglu

from . import seams


def _geometry(w, target_batch):
    cache = w.cache.setdefault("grouped_bf16_geometry", {})
    if target_batch in cache:
        return cache[target_batch]
    first = w.experts[0].gate.master
    shapes = None
    if first is not None and first.is_cuda and first.dtype == torch.bfloat16 and first.ndim == 2:
        width, hidden = first.shape
        layouts = ((width, hidden, True), (hidden, width, False))
        leaves = tuple(grouped_leaves(n, k, paired, target_batch) for n, k, paired in layouts)
        if None not in leaves and all(
                p.master is not None and p.master.shape == shape and p.master.device == first.device
                and p.master.dtype == torch.bfloat16 and p.master.is_contiguous()
                for expert in w.experts for p, shape in
                ((expert.gate, (width, hidden)), (expert.up, (width, hidden)), (expert.down, (hidden, width)))):
            shapes = tuple((*layout, leaf) for layout, leaf in zip(layouts, leaves))
    cache[target_batch] = shapes
    return shapes


def supports(x, w, target_batch):
    if (not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2 or
            torch.cuda.get_device_capability(x.device) != (10, 0)):
        return False
    geometry = _geometry(w, target_batch)
    return (geometry is not None and x.shape[1] == geometry[0][1]
            and x.device == w.experts[0].gate.master.device)


def supports_training_owner(x, w, target_batch):
    if (target_batch != 128 or not x.is_cuda or not actor_workload(x.size(0), len(w.experts)) or
            not supports(x, w, target_batch)):
        return False
    geometry = _geometry(w, target_batch)
    capability = torch.cuda.get_device_capability(x.device)
    for width, k, paired, leaves in geometry:
        plan = actor_gradient_plan(capability, width=width, k=k, paired=paired, leaves=leaves,
                                   rows=x.size(0), experts=len(w.experts), target_batch=target_batch)
        if not any(plan):
            return False
    return True


def _layout(w, target_batch, routes, route_experts, peak=0):
    geometry = _geometry(w, target_batch)
    if geometry is None:
        raise ValueError("unsupported grouped BF16 expert bank")
    requested = os.environ.get("ISOEXEC_GROUPED_BF16_TOKEN_TILE")
    if requested is not None:
        return tuple(int(requested) if n % 256 == 0 else 0 for n, _, _, _ in geometry)
    capability = torch.cuda.get_device_capability(w.experts[0].gate.master.device)
    return tuple(token_tile_for(capability, width=n, k=k, paired=paired, leaves=leaf,
                                target_batch=target_batch, routes=routes, peak=peak,
                                experts=len(w.experts) if route_experts is None else route_experts)
                 for n, k, paired, leaf in geometry)


def prepared(w, target_batch, routes, *, route_experts=None):
    bank = w.cache.get("grouped_bf16", {})
    return (target_batch, _layout(w, target_batch, routes, route_experts)) in bank


def _weights(w, target_batch, *, routes=0, route_experts=None, peak=0):
    tiles = _layout(w, target_batch, routes, route_experts, peak)
    bank = w.cache.setdefault("grouped_bf16", {})
    key = (target_batch, tiles)
    if key not in bank:
        gate_up = [p.master for e in w.experts for p in (e.gate, e.up)]
        down = [e.down.master for e in w.experts]
        bank[key] = (ExpertLinear.bind(gate_up, paired=True, target_batch=target_batch, token_tile=tiles[0]),
                     ExpertLinear.bind(down, paired=False, target_batch=target_batch, token_tile=tiles[1]))
    return bank[key]


def refresh(w):
    # Graphs for several token capacities and schedules may coexist in a serving engine.
    # Retarget every resident map in place so even a graph captured at an earlier shape sees current weights.
    w.cache.pop("grouped_bf16_geometry", None)
    bank = w.cache.get("grouped_bf16", {})
    if bank:
        gate_up = [p.master for e in w.experts for p in (e.gate, e.up)]
        down = [e.down.master for e in w.experts]
        for gu, d in bank.values():
            gu.refresh(gate_up)
            d.refresh(down)


def project_experts(grouped, plan, w, target_batch, *, route_experts=None):
    """Evaluate the projections on rows in stable expert order."""
    bounds = plan.training_bounds
    peak = max(b - a for a, b in zip(bounds, bounds[1:])) if bounds else 0
    gate_up, down = _weights(w, target_batch, routes=plan.rows, route_experts=route_experts, peak=peak)
    if gate_up.token_tile and not torch.is_grad_enabled():
        h = gate_up.forward(grouped, plan, clamped_swiglu=True)
    else:
        gu = gate_up(grouped, plan)
        if torch.is_grad_enabled():
            h = seams.Bf16MasterProjections._swiglu(*gu.chunk(2, dim=1))
        else:
            h = swiglu(gu)
    return down(h, plan)


def _grouped_roots(x, plan, w, target_batch):
    # inverse[g] identifies the incoming slot of grouped row g, in the owner's stable token order.
    src = plan.inverse.long() // plan.indices.shape[1]
    return project_experts(x.index_select(0, src), plan.grouped, w, target_batch)


def dominant_training_roots(grouped, active, counts, w, target_batch):
    """Project a highly skewed receive batch in its existing stable per-expert order."""
    experts = len(w.experts)
    if not dominant_owner(len(grouped), experts, max(counts)) or not supports(grouped, w, target_batch):
        return None
    capability = torch.cuda.get_device_capability(grouped.device)
    if not all(measured_actor_projection(capability, *shape, target_batch)
               for shape in _geometry(w, target_batch)):
        return None
    # A single source defines both the TMA row map and AD's named-gradient intervals.
    # No expert is partitioned across calls: its full ordered token reduction stays intact.
    sizes = [0] * experts
    for expert, count in zip(active, counts, strict=True):
        sizes[expert] = count
    bounds = tuple(accumulate(sizes, initial=0))
    offsets = torch.tensor(bounds, device=grouped.device, dtype=torch.int32)
    plan = replace(ops.make_plan(offsets, len(grouped)), training_bounds=bounds)
    return project_experts(grouped, plan, w, target_batch)


def owner_roots(rows, local_ids, w, target_batch):
    if not rows.shape[0]:
        return rows.float()
    plan = ops.route(local_ids.reshape(-1, 1).to(torch.int32).contiguous(), len(w.experts))
    result = _grouped_roots(rows, plan, w, target_batch)
    return result.index_select(0, plan.restore.view(-1).long()).float()


def local_moe(x, w, target_batch):
    if not x.shape[0]:
        return x
    ids, scores = seams.route(x, w)
    # Evaluate the single shared expert in the same grouped launch. Its contribution remains last.
    shared = torch.full_like(ids[:, :1], w.count)
    indices = torch.cat((ids, shared), dim=1)
    plan = ops.route(indices, len(w.experts))
    roots = _grouped_roots(x, plan, w, target_batch)
    return fold_expert_roots(roots, plan.restore, scores.contiguous(), x.shape[1])
