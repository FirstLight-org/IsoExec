"""Bind the released BF16 expert holders to schedule-driven persistent MegaMoE during engine preparation."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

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
            return mega.experts_replicated(ws, x, ids, scores, self.gate_up, self.down, limit=10.0,
                                           schedule=self.schedule)
        lo, hi = home_slice(n, ws.world, ws.rank)
        home = x[lo:hi]
        ids, scores = seams.route(home, self.weights) if lo < hi else (None, None)
        return mega.experts(ws, home, ids, scores, self.gate_up, self.down, limit=10.0,
                            schedule=self.schedule, width=(n + ws.world - 1) // ws.world,
                            out_rows=n if ws.world > 1 else None)


#: Colocated TP = EP engines run the replicated-input MegaMoE (``ISOEXEC_GLM53_MEGA_REPLICATED=0``: the dispatch
#: protocol with the byte gather). Both give the same bits.
REPLICATED_ENV = "ISOEXEC_GLM53_MEGA_REPLICATED"


def replicated_mode() -> bool:
    return os.environ.get(REPLICATED_ENV, "1") != "0"


#: (router shape, bias, top-k, device, rows) whose every launch plan is compiled in this process
_ROUTER_WARM: set = set()


def warm_router(w, rows: int) -> None:
    """Compile (or load from the JIT cache) every router launch plan a step of 1..``rows`` rows can form, at engine
    preparation: the MegaGate's plan (gate warps, CTA pair, waves) and the two-launch path's GEMM layout both follow
    the row count, so an eager prefill at a new size would otherwise compile on the serving path. Every row count is
    launched once on zeros (values never matter); it also leaves each size warm for graph capture."""
    key = (tuple(w.router.shape), w.bias is not None, w.top_k, str(w.router.device), int(rows))
    if key in _ROUTER_WARM or torch.cuda.is_current_stream_capturing():
        return
    with torch.inference_mode():
        x = torch.zeros((rows, w.router.shape[1]), dtype=torch.bfloat16, device=w.router.device)
        for t in range(1, rows + 1):
            seams.route(x[:t], w)
    torch.cuda.synchronize(w.router.device)
    _ROUTER_WARM.add(key)


def prepare(w, tp, ep, target_batch, max_tokens):
    """All ranks agree on eligibility before any symmetric allocation; cross-host groups use ordered NCCL."""
    if ep is not None and (ep.rollout_token_limit is not None or not parallel.colocated_tp_ep(tp, ep)):
        return None
    world = ep.size if ep is not None else 1
    group = ep.comm.group if ep is not None else None
    ref = w.experts[0].gate.master
    intermediate, hidden = w.experts[0].gate.shape
    schedule = None
    if (ref is not None and ref.is_cuda and ref.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(ref.device) == (10, 0) and w.count % world == 0
            and hidden % 256 == 0 and intermediate % 128 == 0):
        try:
            schedule = mega.ExpertSchedule.post_down(hidden, intermediate, target_batch)
            if ep is not None:
                mega.check_expert_map(ep.emap, world, ep.rank)
        except ValueError:
            schedule = None
    if not group_agrees(group, schedule is not None):
        return None
    if group is not None and not symmetric_admission(group).symmetric:
        return None
    # (``ISOEXEC_GLM53_MEGA_REPLICATED=force`` also runs it on one rank: a debugging aid for every path but the peers)
    replicated = (world > 1 and replicated_mode()) or os.environ.get(REPLICATED_ENV) == "force"
    ws = mega.Workspace.prepare(group, ref.device, w.count, w.top_k, hidden, intermediate,
                                rows_per_rank=(max_tokens + world - 1) // world,
                                fp32_returns=world > 1 and not replicated, replicated=replicated)
    banks = len(w.experts)
    gu = packed_slices([p.master for e in w.experts for p in (e.gate, e.up)], (banks, 2 * intermediate, hidden))
    down = packed_slices([e.down.master for e in w.experts], (banks, hidden, intermediate))
    if (schedule, 10.0) not in ws.warm_schedules:
        (mega.warm_replicated if replicated else mega.warm)(ws, gu, down, 10.0, schedule=schedule)
    # The router's launch plans for every step size (replicated: all of a step's rows; else a home slice of them)
    warm_router(w, max_tokens if replicated else (max_tokens + world - 1) // world)
    slots = None
    if world == 1 and banks == w.count + 1:
        from isoexec.ops.moe.moe_sm100.sparse_slots import SlotProjections

        sms = torch.cuda.get_device_properties(ref.device).multi_processor_count
        if SlotProjections.fills_projection_wave(hidden, intermediate, w.top_k, schedule, sms):
            slots = SlotProjections.bind(gu, down, w.top_k, schedule, limit=10.0)
    bound = BoundExperts(w, ws, schedule, gu, down, w.router.detach(), w.bias.detach(), slots)
    if slots is not None:
        # Initialize both streams, tensor maps, dependent launches and the router
        # before the engine's first piecewise capture. Updates reuse their storage.
        with torch.inference_mode():
            bound(gu.new_zeros((1, hidden)))
    return bound
