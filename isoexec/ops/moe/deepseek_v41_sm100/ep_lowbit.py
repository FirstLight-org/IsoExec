"""The low-bit MoE (``mega_lowbit``) at EP > 1 over the fixed-order NCCL exchange (``moe/ep_fixed_order``): the same
function as the FP8 x FP4 MegaMoE over symmetric memory, for EP groups the peer admission refuses (ranks on several
hosts, ranks sharing a GPU), under ``ISOEXEC_DS_EP_EXCHANGE=fixed_order``, and for a trainer forward without a MegaMoE
workspace. The precedent is the BF16 recipe (``ep.py``): MegaMoE is the one-host fast path, the fixed-order exchange of
the same program the path everywhere else, with identical bits.

One rank's forward over its home rows ``x [T, H]`` and the router's table (``ids`` / ``weights``, k routed slots):

1. plan every routed (token, slot) route to the owner of its expert (``ExpertMap``); a slot with id -1 (a padding row,
   ``mega.skip_rows``) is planned to stay home and is computed nowhere;
2. ship each route's BF16 token row and its owner-local expert id in one all-to-all (``route_rows``:
   ``ep_fixed_order.dispatch_all``; the id travels as ``id + 1`` so that a masked static-capacity slot, zero on the
   wire, reads as -1);
3. the owner runs the low-bit MegaMoE at EP = 1 over its local experts on the received rows as a k = 1 batch without the
   shared expert (``RoutedWorkspace``) and reads each row's unweighted BF16 expert output from the kernel's combine
   buffer (``mega_lowbit.expert_outputs``). Per (token, expert) that output depends only on the token row and the
   expert's bytes: FlashInfer's MXFP8 quantization of the row (row-local), one FP32 K chain for FC1, TRT-LLM-gen's
   unweighted clamped SwiGLU and FC2-input quantizer, one K chain for FC2 rounded once to BF16 -- none of it depends on
   block_m, the row's pool position, k, the expert count or the EP degree (``mega_lowbit``), so it is MegaMoE's value;
4. the rows travel back home unchanged (``ep_fixed_order.ret``);
5. home computes the shared expert of its rows with the same kernel (``ml.Workspace`` with k = 1 and every routed id -1:
   the shared slot of the combine buffer) and folds MegaMoE's canonical combine (``combine``: policy rule 2,
   ``acc = fma.rn.ftz(w, y_e, acc)`` from +0 in ascending GLOBAL expert id, ``bf16(acc)``, then ``bf16(routed +
   shared)``) with the kernel's own instructions in its order (``moe_sm100.combine_lowbit``, the weighted variant of
   the SM100 fixed-order fold; on the host, ``combine_statement``: the same rounding statement evaluated by torch's
   IEEE ops, ``lowbit_reference.fma_rn_ftz``).

Outputs are bitwise ``mega_lowbit.experts`` at EP = 1 on the same rows and at EP = W over symmetric memory
(``tests/_lowbit_fixed_order_child.py``). No atomics, nothing reduced in transit. Forward only; the
trainer's straight-through backward (``lowbit_training``) takes this transport through ``FixedOrder`` (its per-slot
``y_e`` are those of ``experts_with_outputs``) and keeps what each owner received (``Received``, ``keep=True``), as
native's dispatcher keeps its permuted tokens: the backward ships only the output gradients and the dX rows.

Captured steps: the exchange runs the static-capacity routes (``DistComm.static_routes``: every peer slot fixed, no host
sync) and both EP = 1 workspaces are warmed before capture (``warm``), as the BF16 fixed-order path.
"""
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
#: Home rows per step of ``combine_statement`` (bounds its FP64 temporaries, about 8 x rows x H x 8 bytes); rows are
#: independent, so the step size never changes bits.
COMBINE_ROWS = 1024


class RoutedWorkspace(ml.Workspace):
    """The low-bit MegaMoE at EP = 1 WITHOUT the shared expert (``num_shared = 0``): an owner's local experts over
    received routes, k = 1. Pooled apart from ``ml.Workspace`` (the pool key has no shared-expert count)."""

    _POOLS: dict = {}
    num_shared = 0


def workspaces(device, n_local: int, hidden: int, intermediate: int, rows_per_rank=None, shared_rows=None):
    """``(routed, shared)``: the two EP = 1 workspaces of an owner of ``n_local`` routed experts (pooled per device
    and geometry, shared by every layer; local memory, no rendezvous; created outside CUDA graph capture).
    ``shared_rows``: the shared workspace's capacity (it runs on home rows only: the widest home slice), else
    ``rows_per_rank``; a wider call runs in chunks."""
    routed = RoutedWorkspace.prepare(None, device, n_local, 1, hidden, intermediate, rows_per_rank)
    shared = ml.Workspace.prepare(None, device, n_local, 1, hidden, intermediate,
                                  rows_per_rank if shared_rows is None else shared_rows)
    return routed, shared


@dataclass
class FixedOrder:
    """The fixed-order transport of one EP group (any hosts): ``comm`` (``ep_fixed_order.DistComm`` of the group, or a
    ``SimComm``), the expert map, k, and this rank's EP = 1 workspaces (``workspaces``). The packed operands are this
    rank's routed experts in ``emap.local_experts(rank)`` order and the shared expert (``mega_lowbit.pack``)."""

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
        """``lowbit_training.experts_with_outputs``'s contract over this transport: ``(y [T, H], y_e [k, T, H])``
        (``width`` is MegaMoE's agreed row count; the exchange needs none); ``keep``: also the ``Received`` rows."""
        return experts(self, x, ids, weights, packed, limit=limit, with_slots=True, keep=keep)


@dataclass
class Received:
    """One forward exchange as an owner holds it: ``routes`` the route plan (``ep_fixed_order._Routes``, this rank's
    send side: ``home_rows`` reads returned rows), ``rows [R, H]`` bf16 the token rows this rank received for its
    routed experts and ``lids [R]`` int32 their owner-local expert ids (-1: none), in receive order."""

    routes: Any
    rows: torch.Tensor
    lids: torch.Tensor


def route_rows(comm, emap, x, ids, k) -> Received:
    """Plan every routed (token, slot) of ``ids [T, >= k]`` (global ids, -1 = none: planned home, computed
    nowhere) to its expert's owner and ship each route's BF16 row with its owner-local id, one all-to-all after the
    count exchange (``ep_fixed_order.dispatch_all``). COLLECTIVE: every EP rank calls it, also with no rows."""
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
    """EP = ``fo.world`` over the fixed-order exchange, the low-bit MegaMoE's function. ``x [T, H]`` bf16 this rank's
    home rows; ``ids`` int32 ``[T, >= k]`` (first k columns: global routed expert ids, -1 = none) and ``weights`` fp32
    ``[T, >= k]`` (the routed scale included): the router's table (None when T = 0). COLLECTIVE: every EP rank calls
    it, also with no rows. Returns ``[T, H]`` bf16; ``with_slots``: also ``y_e [k, T, H]`` bf16, each routed slot's
    unweighted expert output (a slot with id -1 holds undefined bytes); ``keep``: also the ``Received`` exchange."""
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
    """The owner's expert outputs: ``x [R, H]`` bf16 received rows, ``lids [R]`` int32 owner-local expert ids (-1:
    none). Returns ``[R, H]`` bf16, each row's unweighted BF16 FC2 output read from the kernel's combine buffer (rows
    with id -1: undefined). One EP = 1 MegaMoE call per workspace chunk."""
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
    """MegaMoE's canonical combine (policy rule 2; native's finalize, then the runner's add): per token, the routed
    slots in ascending GLOBAL expert id (id -1 skipped, equal ids in slot order: the kernel's lane order),
    ``acc = fma.rn.ftz(w, y_e, acc)`` from +0 in FP32, ``routed = bf16(acc)``, ``out = bf16(routed + shared)``.
    ``ids [T, k]`` global expert ids, ``weights [T, k]`` fp32, ``rows [N, H]`` bf16 expert outputs read through
    ``index [T, k]`` (the row of each slot), ``shared [T, H]`` bf16. On the device: one launch of
    ``moe_sm100.combine_lowbit`` (the kernel's instructions in its order); on the host: ``combine_statement``."""
    if not rows.is_cuda:
        return combine_statement(ids, weights, rows, index, shared)
    from isoexec.ops.moe.moe_sm100.ops import combine_lowbit
    ids = ids if ids.dtype == torch.int32 else ids.to(torch.int32)
    weights = weights if weights.stride(-1) == 1 else weights.contiguous()
    index = index if index.dtype == torch.int32 and index.is_contiguous() else index.to(torch.int32).contiguous()
    return combine_lowbit(rows.contiguous(), index, ids, weights.float(), shared.contiguous())


def combine_statement(ids, weights, rows, index, shared, *, block=COMBINE_ROWS):
    """``combine`` as torch IEEE ops: each FMA is ``lowbit_reference.fma_rn_ftz`` (the exact FP64 product of an FP32
    weight and a BF16 value, the TwoSum-repaired RN32 sum, FTZ in and out), one op per kernel (no contraction, no
    FTZ): the rounding statement, runnable on the host and the device (the kernel's cross-check)."""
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
