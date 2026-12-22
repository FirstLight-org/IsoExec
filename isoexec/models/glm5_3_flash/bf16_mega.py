"""Bind the released BF16 expert holders to schedule-driven persistent MegaMoE during engine preparation."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import torch

from isoexec.ops.collectives.node_local import group_agrees, symmetric_admission
from isoexec.ops.moe.deepgemm_sm100.mega_ep import home_slice
from isoexec.ops.moe.deepseek_v41_sm100 import mega
from isoexec.ops.moe.shared.packing import packed_slices
from isoexec.ops.mm.packed_proj import restore_packed_views

from . import parallel, seams

if TYPE_CHECKING:
    from isoexec.ops.moe.moe_sm100.sparse_slots import SlotProjections


def _parameters(weights):
    for expert in weights.experts:
        yield expert.gate.master
        yield expert.up.master
        yield expert.down.master


@dataclass
class BoundExperts:
    weights: seams.MoeWeights
    workspace: mega.Workspace
    schedule: mega.ExpertSchedule
    gate_up: torch.Tensor
    down: torch.Tensor
    router: torch.Tensor
    bias: torch.Tensor
    slots: SlotProjections | None = None

    def refresh(self, live):
        """Copy changed storages into every address held by a captured router or expert graph."""
        w = self.weights
        if (live.ids, live.top_k) != (w.ids, w.top_k):
            raise ValueError("BF16 expert ownership or top-k changed across an engine weight update")
        destinations = [self.router, self.bias]
        for gu, down in zip(self.gate_up.unbind(), self.down.unbind(), strict=True):
            destinations.extend((*gu.chunk(2), down))
        sources = [live.router, live.bias, *_parameters(live)]
        restored = restore_packed_views(sources, destinations)
        w.router, w.bias, w.experts = live.router, live.bias, live.experts
        return restored

    def __call__(self, x):
        n = x.shape[0]
        if not n:
            return x
        ws = self.workspace
        # A single token has no cross-token expert reuse; the router guarantees
        # distinct slots. Pool larger calls and distributed ownership in MegaMoE.
        if self.slots is not None and n == 1:
            return self.slots.with_router(x, lambda row: seams.route(row, self.weights))
        if ws.replicated:
            # Every rank holds every row: route all of them here (row-independent, the same bits on every rank) and
            # let each rank's experts read the rows locally; home ranks combine and push their rows to every peer.
            ids, scores = seams.route(x, self.weights)
            return mega.experts_replicated(ws, x, ids, scores, self.gate_up, self.down, limit=LIMIT,
                                           schedule=self.schedule)
        lo, hi = home_slice(n, ws.world, ws.rank)
        home = x[lo:hi]
        ids, scores = seams.route(home, self.weights) if lo < hi else (None, None)
        return mega.experts(ws, home, ids, scores, self.gate_up, self.down, limit=LIMIT,
                            schedule=self.schedule, width=(n + ws.world - 1) // ws.world,
                            out_rows=n if ws.world > 1 else None)


#: Colocated TP = EP engines run the replicated-input MegaMoE (``ISOEXEC_GLM53_MEGA_REPLICATED=0``: the dispatch
#: protocol with the byte gather). Both give the same bits.
REPLICATED_ENV = "ISOEXEC_GLM53_MEGA_REPLICATED"


def replicated_mode() -> bool:
    return os.environ.get(REPLICATED_ENV, "1") != "0"


#: The experts' SwiGLU clamp (``seams``' activation limit), a template constant of the MegaMoE kernel.
LIMIT = 10.0


class Plan(NamedTuple):
    """The persistent MegaMoE workspace an engine prepares (``prepare``) and the schedule its kernels compile for."""
    schedule: mega.ExpertSchedule
    replicated: bool
    rows_per_rank: int
    fp32_returns: bool


def plan(experts: int, hidden: int, intermediate: int, world: int, max_tokens: int, target_batch: int) -> Plan | None:
    """The MegaMoE an engine of ``world`` EP ranks (1: no EP group) prepares for steps of at most ``max_tokens`` rows,
    or None where the post-down schedule does not realize this geometry. Host integers and the environment only:
    ``prepare`` applies it before any allocation, and ``prebuilt_sweep`` derives the engine's MegaMoE kernels from it
    (the device, expert map and group checks are ``prepare``'s)."""
    if experts % world or hidden % 256 or intermediate % 128:
        return None
    try:
        schedule = mega.ExpertSchedule.post_down(hidden, intermediate, target_batch)
    except ValueError:
        return None
    # (``ISOEXEC_GLM53_MEGA_REPLICATED=force`` also runs it on one rank: a debugging aid for every path but the peers)
    replicated = (world > 1 and replicated_mode()) or os.environ.get(REPLICATED_ENV) == "force"
    return Plan(schedule, replicated, (max_tokens + world - 1) // world, world > 1 and not replicated)


def prepare(w, tp, ep, target_batch, max_tokens):
    """All ranks agree on eligibility before any symmetric allocation; cross-host groups use ordered NCCL."""
    if ep is not None and (ep.rollout_token_limit is not None or not parallel.colocated_tp_ep(tp, ep)):
        return None
    world = ep.size if ep is not None else 1
    group = ep.comm.group if ep is not None else None
    ref = w.experts[0].gate.master
    intermediate, hidden = w.experts[0].gate.shape
    placed = None
    if (ref is not None and ref.is_cuda and ref.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(ref.device) == (10, 0)):
        placed = plan(w.count, hidden, intermediate, world, max_tokens, target_batch)
        if placed is not None and ep is not None:
            try:
                mega.check_expert_map(ep.emap, world, ep.rank)
            except ValueError:
                placed = None
    if not group_agrees(group, placed is not None):
        return None
    if group is not None and not symmetric_admission(group).symmetric:
        return None
    schedule, replicated = placed.schedule, placed.replicated
    ws = mega.Workspace.prepare(group, ref.device, w.count, w.top_k, hidden, intermediate,
                                rows_per_rank=placed.rows_per_rank, fp32_returns=placed.fp32_returns,
                                replicated=replicated)
    banks = len(w.experts)
    gu = packed_slices([p.master for e in w.experts for p in (e.gate, e.up)], (banks, 2 * intermediate, hidden))
    down = packed_slices([e.down.master for e in w.experts], (banks, hidden, intermediate))
    if (schedule, LIMIT) not in ws.warm_schedules:
        (mega.warm_replicated if replicated else mega.warm)(ws, gu, down, LIMIT, schedule=schedule)
    # (The router's launch plan of every step size is compiled by the engine's kernel warm, ``prebuilt_sweep``'s
    # ``glm_router`` signature, which launches the production router at every row count of a step.)
    slots = None
    if world == 1 and banks == w.count + 1:
        from isoexec.ops.moe.moe_sm100.sparse_slots import SlotProjections

        sms = torch.cuda.get_device_properties(ref.device).multi_processor_count
        if SlotProjections.fills_projection_wave(hidden, intermediate, w.top_k, schedule, sms):
            slots = SlotProjections.bind(gu, down, w.top_k, schedule, limit=LIMIT)
    bound = BoundExperts(w, ws, schedule, gu, down, w.router.detach(), w.bias.detach(), slots)
    if slots is not None:
        # Initialize both streams, tensor maps, dependent launches and the router
        # before the engine's first piecewise capture. Updates reuse their storage.
        with torch.inference_mode():
            bound(gu.new_zeros((1, hidden)))
    return bound
