"""The low-bit MoE (``mega_lowbit``) at EP > 1 over the fixed-order NCCL exchange, bitwise the symmetric-memory
MegaMoE: owners run EP = 1 MegaMoE on received routes (outputs are row-local), home folds the canonical combine."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from isoexec.ops.moe import ep_fixed_order as epf

from . import mega_lowbit as ml
from .mega import chunks

#: The function computed: the low-bit MegaMoE's (the transport is not part of the program identity).
IMPLEMENTATION = ml.IMPLEMENTATION
TRANSPORT = "fixed_order_nccl"
#: Home rows per step of ``combine_statement`` (bounds FP64 temporaries; rows are independent, so bits never change).
COMBINE_ROWS = 1024


class RoutedWorkspace(ml.Workspace):
    """EP = 1 low-bit MegaMoE without the shared expert (an owner's routed experts, k = 1), pooled apart."""

    _POOLS: dict = {}
    num_shared = 0


def workspaces(device, n_local: int, hidden: int, intermediate: int, rows_per_rank=None, shared_rows=None):
    """``(routed, shared)`` EP = 1 workspaces of an owner, pooled per device and geometry (``shared_rows``: the
    shared one's capacity, home rows only)."""
    routed = RoutedWorkspace.prepare(None, device, n_local, 1, hidden, intermediate, rows_per_rank)
    shared = ml.Workspace.prepare(None, device, n_local, 1, hidden, intermediate,
                                  rows_per_rank if shared_rows is None else shared_rows)
    return routed, shared


@dataclass
class FixedOrder:
    """The fixed-order transport of one EP group: ``comm`` (``DistComm`` or ``SimComm``), map, k, EP = 1 workspaces."""

    comm: Any
    emap: epf.ExpertMap
    top_k: int
    routed: RoutedWorkspace
    shared: ml.Workspace
    routed_act: str = "native"

    @classmethod
    def prepare(cls, comm, emap, top_k, device, hidden, intermediate, *, routed_act="native", rows_per_rank=None,
                shared_rows=None):
        n_local = sum(1 for e in emap.local_experts(comm.rank) if e < emap.E)
        return cls(comm, emap, int(top_k), *workspaces(device, n_local, hidden, intermediate, rows_per_rank,
                                                       shared_rows), routed_act=routed_act)

    @property
    def world(self) -> int:
        return self.comm.size

    @property
    def rank(self) -> int:
        return self.comm.rank

    @property
    def group(self):
        return getattr(self.comm, "group", None)

    @property
    def hidden(self) -> int:
        return self.routed.hidden

    def warm(self, packed, limit) -> None:
        """Compile every tile geometry of both workspaces outside capture (local: not a collective)."""
        for ws in (self.routed, self.shared):
            if not ws.warmed:
                ml.warm(ws, packed, limit, routed_act=self.routed_act)

    def experts(self, x, ids, weights, packed, *, limit, with_slots=False):
        return experts(self, x, ids, weights, packed, limit=limit, with_slots=with_slots)

    def experts_with_outputs(self, x, ids, weights, packed, *, limit, width=None, keep=False):
        """``lowbit_training.experts_with_outputs``'s contract (``width`` unused); ``keep``: also ``Received``."""
        return experts(self, x, ids, weights, packed, limit=limit, with_slots=True, keep=keep)


@dataclass
class Received:
    """One forward exchange as the owner holds it: route plan, received BF16 rows, owner-local ids (-1: none)."""

    routes: Any
    rows: torch.Tensor
    lids: torch.Tensor


def route_rows(comm, emap, x, ids, k) -> Received:
    """Ship each routed (token, slot) BF16 row and owner-local id to its expert's owner. COLLECTIVE. Ids travel as
    id + 1, so a masked static-capacity slot (zero on the wire) reads -1."""
    T, dev = x.size(0), x.device
    rid = ids[:, :k].long() if T else torch.empty((0, k), dtype=torch.int64, device=dev)
    owner_tab, local_tab = emap.tables(comm.rank, dev)
    live = rid >= 0
    plan = torch.where(live, rid, torch.full_like(rid, emap.E))     # no expert: planned home, computed nowhere
    lid1 = torch.where(live, local_tab.index_select(0, plan.reshape(-1)).view_as(plan) + 1,
                       torch.zeros_like(plan)).to(torch.int32)
    rt = epf._plan_routes(plan, owner_tab, comm)
    rows, lid1_recv = epf.dispatch_all(rt, comm, x, lid1.reshape(-1))
    return Received(rt, rows, lid1_recv - 1)


def _check(fo: FixedOrder, x, packed):
    n_local = sum(1 for e in fo.emap.local_experts(fo.rank) if e < fo.emap.E)
    if fo.emap.size != fo.world or fo.routed.E != n_local or fo.shared.E != n_local:
        raise ValueError("the fixed-order transport's workspaces and map disagree with its EP group")
    if x.dtype != torch.bfloat16 or x.dim() != 2 or x.size(1) != fo.hidden:
        raise ValueError("the low-bit fixed-order exchange takes BF16 rows [T, H]")
    if not isinstance(packed, ml.Packed):
        raise TypeError("the low-bit fixed-order exchange runs mega_lowbit.Packed operands")


def experts(fo: FixedOrder, x, ids, weights, packed, *, limit, with_slots=False, keep=False):
    """The low-bit MoE over the fixed-order exchange (COLLECTIVE, also with no rows). Returns ``[T, H]`` bf16;
    ``with_slots``: also unweighted ``y_e [k, T, H]`` (id -1 slots undefined); ``keep``: also ``Received``."""
    _check(fo, x, packed)
    comm, emap, k = fo.comm, fo.emap, fo.top_k
    T, H = x.shape
    dev = x.device
    x = x.contiguous()
    with torch.no_grad():
        if T:
            cid = ids[:, :k] if ids.dtype == torch.int32 else ids[:, :k].to(torch.int32)
            w = weights[:, :k]
        else:
            cid = torch.empty((0, k), dtype=torch.int32, device=dev)
            w = torch.empty((0, k), dtype=torch.float32, device=dev)
        got = route_rows(comm, emap, x, cid, k)
        mine = routed_outputs(fo.routed, got.rows, got.lids, packed, limit=limit, routed_act=fo.routed_act)
        back = epf.ret(got.routes, comm, mine)                          # send-buffer order, read via home_rows
        index = got.routes.home_rows()
        shared = shared_outputs(fo.shared, x, packed, limit=limit, routed_act=fo.routed_act)
        y = combine(cid, w, back, index, shared)
        if not with_slots:
            return y
        ye = back.index_select(0, index.reshape(-1).long()).view(T, k, H).transpose(0, 1).contiguous()
        return (y, ye, got) if keep else (y, ye)


def routed_outputs(ws: RoutedWorkspace, x, lids, packed, *, limit, routed_act="native"):
    """Each received row's unweighted BF16 FC2 output from the kernel's combine buffer (id -1: undefined)."""
    R, H = x.shape
    out = torch.empty((R, H), dtype=torch.bfloat16, device=x.device)
    if R == 0:
        return out
    ids = lids.to(torch.int32).view(R, 1).contiguous()
    ones = torch.ones((R, 1), dtype=torch.float32, device=x.device)
    start = 0
    for per in chunks(R, ws.cap):
        take = min(R, start + per) - start
        if take <= 0:
            break
        sl = slice(start, start + take)
        ml.experts(ws, x[sl], ids[sl], ones[sl], packed, limit=limit, routed_act=routed_act)
        out[sl].copy_(ml.expert_outputs(ws, take)[0])
        start += take
    return out


def shared_outputs(ws: ml.Workspace, x, packed, *, limit, routed_act="native"):
    """The shared expert of the home rows ``x [T, H]``: the kernel's shared slot (k = 1, every routed id -1), BF16."""
    T, H = x.shape
    out = torch.empty((T, H), dtype=torch.bfloat16, device=x.device)
    if T == 0:
        return out
    none = torch.full((T, 1), -1, dtype=torch.int32, device=x.device)
    zero = torch.zeros((T, 1), dtype=torch.float32, device=x.device)
    start = 0
    for per in chunks(T, ws.cap):
        take = min(T, start + per) - start
        if take <= 0:
            break
        sl = slice(start, start + take)
        ml.experts(ws, x[sl], none[sl], zero[sl], packed, limit=limit, routed_act=routed_act)
        out[sl].copy_(ml.expert_outputs(ws, take)[1])
        start += take
    return out


def combine(ids, weights, rows, index, shared):
    """MegaMoE's canonical combine (rule 2) over ``rows[index]``: ``moe_sm100.combine_lowbit`` on the device,
    ``combine_statement`` on the host."""
    if not rows.is_cuda:
        return combine_statement(ids, weights, rows, index, shared)
    from isoexec.ops.moe.moe_sm100.ops import combine_lowbit
    ids = ids if ids.dtype == torch.int32 else ids.to(torch.int32)
    weights = weights if weights.stride(-1) == 1 else weights.contiguous()
    index = index if index.dtype == torch.int32 and index.is_contiguous() else index.to(torch.int32).contiguous()
    return combine_lowbit(rows.contiguous(), index, ids, weights.float(), shared.contiguous())


def combine_statement(ids, weights, rows, index, shared, *, block=COMBINE_ROWS):
    """``combine`` as torch IEEE ops (``lowbit_reference.fma_rn_ftz``) on host or device: the kernel's cross-check."""
    from .lowbit_reference import fma_rn_ftz
    T, k = ids.shape
    H = shared.size(1)
    out = torch.empty((T, H), dtype=torch.bfloat16, device=shared.device)
    if T == 0:
        return out
    ids = ids.long()
    key = torch.where(ids < 0, torch.full_like(ids, torch.iinfo(torch.int64).max), ids)
    order = torch.argsort(key, dim=1, stable=True)
    sid, sw, srow = ids.gather(1, order), weights.float().gather(1, order), index.long().gather(1, order)
    for lo in range(0, T, block):
        hi = min(T, lo + block)
        acc = torch.zeros((hi - lo, H), dtype=torch.float32, device=out.device)
        for j in range(k):
            y = rows.index_select(0, srow[lo:hi, j]).float()
            acc = torch.where(sid[lo:hi, j:j + 1] >= 0, fma_rn_ftz(sw[lo:hi, j:j + 1], y, acc), acc)
        out[lo:hi] = (acc.to(torch.bfloat16).float() + shared[lo:hi].float()).to(torch.bfloat16)
    return out


__all__ = ["COMBINE_ROWS", "FixedOrder", "IMPLEMENTATION", "Received", "RoutedWorkspace", "TRANSPORT", "combine",
           "combine_statement", "experts", "route_rows", "routed_outputs", "shared_outputs", "workspaces"]
