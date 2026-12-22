"""Expert parallelism of the GLM FP8 MoE (``ue8m0.py``) on ``isoexec/ops/moe/ep_fixed_order.py``.

Every rank holds its own token rows and the experts an ``ExpertMap`` gives it (any owner per global expert id;
the shared expert at ``"home"`` or on one rank). One rank's forward:

1. route at home (ids ascending, the shared expert's id ``E`` appended as the last slot);
2. ship every route's BF16 token row and owner-local expert index to the owner (``all_to_all_single``: bytes);
3. the owner runs the single-rank expert program (``ue8m0.expert_rows``) on what it received as a k = 1 batch over
   its local experts and returns the FP32 roots in receive order (bytes);
4. the home rank folds each token's slots with the single-rank combine, reading the returned rows in place.

A root depends only on its token row and its expert's weights, never on the owner, the EP degree, the expert-to-rank
map, the other rows of the batch or the tile; the fold is the single-rank fold of the same values in the same
order. So the output is bitwise the EP = 1 forward of the concatenated batch for every degree and map, including
uneven ownership and ranks without tokens or without routes.

Transport: only ``comm`` (``ep_fixed_order.DistComm``: NCCL ``all_to_all_single``; ``SimComm`` in one-process
tests). Nothing here maps a peer's memory, so a group that spans hosts runs the same code; nothing is reduced in
transit. ``local``: this rank's ``PackedExperts`` in ``ExpertMap.local_experts(rank)`` order.
"""
import os

import torch

from isoexec.ops.moe import ep_fixed_order as epf
from isoexec.ops.moe.router_sm100.ops import GROUPED, route_fused

from . import ue8m0 as single


def contiguous_map(experts, size, shared="home"):
    """Consecutive global expert ids per rank, as even as the counts allow (rank r owns
    ``[ceil(r E / size), ceil((r + 1) E / size))``); the counts need not divide."""
    return epf.ExpertMap([e * size // experts for e in range(experts)] + [-1 if shared == "home" else int(shared)],
                         size)


def _exchange_mode(comm, emap, mode):
    if mode is None:
        mode = os.getenv("ISOEXEC_GLM53_EP_OVERLAP", "serial")
    if mode in ("dispatch_packed_full", "replicated_decode", "replicated_direct", "replicated_nccl"):
        mode = "dispatch_packed"  # the engine selects the full decode capacity before building the exchange
    if mode not in ("serial", "split", "dispatch", "return", "dispatch_dense", "dispatch_packed"):
        raise ValueError(f"unknown GLM EP overlap mode {mode!r}")
    if comm.size == 1 or not emap.shared_home or not hasattr(comm, "a2a_into_async"):
        return "serial"
    return mode


def _shared_rows(x, local, options):
    # Basic slices view the live model weights, including after an in-place trainer sync.
    def last(w):
        return single.mm.Ue8m0Weight(w.codes[-1:], w.exponents[-1:], w.scales[-1:])

    shared = single.PackedExperts(local.ids[-1:], last(local.gate_up), last(local.down))
    lids = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
    roots, dest = single.expert_rows(x, None, lids, shared, **options)
    return roots.index_select(0, dest)


def _dense_shared_rows(x, local, options):
    """A home expert has one input row per token in order. Its two FP8 K chains need no route layout or gather."""
    from isoexec.ops.mm.glm_fp8_sm100 import ue8m0 as mm

    def project(a, scales, packed, segments):
        w = mm.Ue8m0Weight(packed.codes[-1], packed.exponents[-1], packed.scales[-1])
        return mm._project_local_codes(a, scales, w, segments=segments, dtype=torch.float32)

    if x.shape[0] == 0:
        return x.new_empty(x.shape, dtype=torch.float32)
    gate_segments, down_segments = options.get("segments", (1, 1))
    codes, scales = mm.quantize(x)
    gu = project(codes, scales, local.gate_up, gate_segments)
    codes, scales = mm._dg().glm_fp8_swiglu_quantize(gu)
    return project(codes, scales, local.down, down_segments)


def _exchange_split(x, scores, local, comm, send_rows, send_lids, send, recv, home_rows, mode, options):
    """The shared expert is independent of every routed row until the final ordered combine."""
    if send_rows.dtype != torch.bfloat16 or send_lids.dtype != torch.int64 or scores.dtype != torch.float32:
        raise TypeError("GLM EP requires BF16 dispatch rows, int64 local expert IDs and FP32 route weights")
    nrecv, nsend = sum(recv), sum(send)
    rows = x.new_empty((nrecv, x.shape[1]))
    lids = send_lids.new_empty(nrecv)
    incoming_rows = comm.a2a_into_async(rows, send_rows, send, recv)
    incoming_ids = comm.a2a_into_async(lids, send_lids, send, recv)
    shared = None
    if mode == "dispatch":
        shared = _shared_rows(x, local, options)
    elif mode in ("dispatch_dense", "dispatch_packed"):
        shared = _dense_shared_rows(x, local, options)
    incoming_rows.wait()
    incoming_ids.wait()
    roots, dest = single.expert_rows(rows, None, lids, local, **options)
    if roots.dtype != torch.float32:
        raise TypeError("GLM EP returns the unweighted FP32 down-projection root")
    send_back = roots.index_select(0, dest)
    # NCCL fills the prefix directly. The local expert writes only to the suffix.
    table = roots.new_empty((nsend + x.shape[0], x.shape[1]))
    if mode == "split":
        shared = _shared_rows(x, local, options)
    returning = comm.a2a_into_async(table[:nsend], send_back, recv, send)
    if mode == "split":
        returning.wait()
    elif mode == "return":
        shared = _shared_rows(x, local, options)
    if shared.dtype != table.dtype:
        raise TypeError("GLM shared and routed roots must have the same FP32 encoding")
    table[nsend:].copy_(shared)
    home = home_rows()
    if home.shape[1] == scores.shape[1]:
        shared_slot = nsend + torch.arange(x.shape[0], dtype=torch.int32, device=x.device)[:, None]
        home = torch.cat((home.int(), shared_slot), dim=1)
    if mode != "split":
        returning.wait()
    return single.combine(table, home.contiguous(), scores, x.shape[1], glue=options.get("glue", "native"))


def ep_moe_forward(x, router_weight, bias, local, schedule, *, emap, comm, overlap=None, **options):
    """The GLM MoE forward of this rank's tokens at EP = ``comm.size`` (bitwise ``ue8m0.moe`` on the concatenated
    batch). Collective: every rank of the group calls it, also with zero tokens."""
    tokens, width = x.shape
    top_k, experts = schedule.top_k, emap.E
    if local.ids != tuple(emap.local_experts(comm.rank)):
        raise ValueError("local experts differ from this rank's placement")
    owner_tab, local_tab = emap.tables(comm.rank, x.device)
    if tokens:
        ids, scores = route_fused(x, router_weight, routing=GROUPED, top_k=top_k, expert_bias=bias, routed_scale=2.5)
    else:
        ids = torch.empty((0, top_k), dtype=torch.int64, device=x.device)
        scores = torch.empty((0, top_k), dtype=torch.float32, device=x.device)
    mode = _exchange_mode(comm, emap, overlap)
    if mode == "dispatch_packed" and hasattr(comm, "counts_device") and not getattr(comm, "static_routes", False):
        from .ep_pack import pack
        rows, lids, send, recv, home = pack(x, ids, owner_tab, local_tab, comm)
        return _exchange_split(x, scores, local, comm, rows, lids, send, recv, lambda: home, mode, options)
    if mode != "serial":
        rt = epf._plan_routes(ids, owner_tab, comm)
        token = torch.div(rt.order, top_k, rounding_mode="floor")
        send_rows = epf._mask_send(rt, x.index_select(0, token))
        send_lids = epf._mask_send(rt, local_tab.index_select(0, ids.reshape(-1).long().index_select(0, rt.order)))
        return _exchange_split(x, scores, local, comm, send_rows, send_lids, rt.send, rt.recv, rt.home_rows, mode, options)
    ids_ext = torch.cat([ids.long(), ids.new_full((tokens, 1), experts, dtype=torch.int64)], dim=1)
    rt = epf._plan_routes(ids_ext, owner_tab, comm)
    rows, lids = epf.dispatch_all(rt, comm, x.contiguous(), local_tab.index_select(0, ids_ext.reshape(-1)))
    n = rows.shape[0]
    roots, dest = single.expert_rows(rows, None, lids, local, **options)
    back = epf.ret(rt, comm, roots.index_select(0, dest) if n else roots)     # receive order -> send-buffer order
    if not tokens:
        return torch.empty_like(x)
    return single.combine(back, rt.home_rows().contiguous(), scores, width, glue=options.get("glue", "native"))


# --------------------------------------------------------------------------------------- size classes ---
# Fixed-shape exchange for captured CUDA graphs without full-capacity padding.
#
# A captured graph cannot read the per-peer route counts, so its exchange has a fixed per-peer capacity.
# ``ep_fixed_order``'s ``static_routes`` takes the largest possible one (every rank sends all its T (k + 1) rows to
# every peer: about 1.125 EP times the rows peers own, and every owner runs the expert program on the dummy rows).
# Here the capacity is a SIZE CLASS chosen per step OUTSIDE the graph:
#
#   outside   router (ids, route weights) and ``choose_capacity``: every rank counts its routed routes per owner,
#             the ranks exchange their largest count (integers), and all take the smallest capacity of the ladder
#             (``capacity_ladder``: a function of the token bucket, top_k and the group size only) that holds the
#             group's largest count; none fits -> the full capacity T k (the fallback graph).
#   inside    ``ep_moe_forward_capacity`` (one captured graph per capacity): every rank sends exactly ``capacity``
#             rows to every peer -- its routes owned by that peer in route order, then zero rows on that peer's
#             local expert 0 -- the owner runs the expert program on what it received plus its own tokens' shared
#             expert rows (the shared expert at home never crosses ranks), and returns ``capacity`` roots per peer.
#
# The capacity decides which rows are padding and nothing else: a root depends only on its token row and its
# expert's weights, so the output is the EP = 1 bits for every capacity that holds the counts. Every rank derives
# the capacity from the same exchanged integers by the same rule. All ranks enter with the same token count T
# (the engine's padded bucket).

LADDER_FACTORS = (1.25, 1.5, 2.0, 2.5, 3.0, 5.0, 8.0)


def capacity_ladder(tokens, top_k, size, factors=LADDER_FACTORS):
    """Per-peer row capacities, ascending, the last one the full capacity ``tokens * top_k``: multiples of the mean
    routed rows per peer ``tokens * top_k / size``, rounded up to a multiple of 16."""
    full = tokens * top_k
    ladder = sorted({min(full, -(-int(-(-tokens * top_k * f // size)) // 16) * 16) for f in factors} - {full})
    return tuple(ladder) + (full,)


def choose_capacity(ids, emap, comm, ladder, *, measure_largest=True):
    """Choose the smallest rung that holds every peer's routes. Ranks agree on the largest count by a collective
    outside graph capture. With a single guaranteed rung, callers may skip measurement and receive (capacity, None)."""
    # Even if every route targets one peer, this bucket fits. The engine needs only its choice.
    if not measure_largest and len(ladder) == 1 and ladder[0] == ids.numel():
        return ladder[0], None
    owner_tab, _ = emap.tables(comm.rank, ids.device)
    owner = owner_tab.index_select(0, ids.reshape(-1).long())
    counts = torch.zeros(comm.size, dtype=torch.int64, device=ids.device).scatter_add_(0, owner, torch.ones_like(owner))
    mine = counts.max().reshape(1).expand(comm.size).contiguous()          # my largest count, told to every peer
    largest = max(int(v) for v in comm.counts(mine)) if comm.size > 1 else int(mine[0])
    for capacity in ladder:
        if capacity >= largest:
            return capacity, largest
    raise ValueError("the ladder's last capacity is the full capacity tokens * top_k")


def ep_moe_forward_capacity(x, ids, scores, local, schedule, *, emap, comm, capacity, overlap=None, **options):
    """The MoE after the router with a fixed per-peer capacity (no host synchronisation: capturable in a CUDA graph;
    ``choose_capacity`` gives a capacity that holds this step's counts). Bitwise ``ue8m0.moe`` on the concatenated
    batch. The shared expert is computed at home. Collective."""
    tokens, width = x.shape
    top_k, size = schedule.top_k, comm.size
    if not emap.shared_home:
        raise ValueError("size classes: the shared expert is computed at home")
    if local.ids != tuple(emap.local_experts(comm.rank)):
        raise ValueError("local experts differ from this rank's placement")
    owner_tab, local_tab = emap.tables(comm.rank, x.device)
    mode = _exchange_mode(comm, emap, overlap)
    if mode == "dispatch_packed":
        from .ep_pack import pack
        rows, lids, send, recv, home = pack(x, ids, owner_tab, local_tab, comm, capacity)
        return _exchange_split(x, scores, local, comm, rows, lids, send, recv, lambda: home, mode, options)
    flat = ids.reshape(-1).long()
    n = flat.shape[0]
    owner = owner_tab.index_select(0, flat)
    sorted_owner, order = torch.sort(owner, stable=True)                    # routes grouped by owner, route order
    counts = torch.zeros(size, dtype=torch.int64, device=x.device).scatter_add_(0, owner, torch.ones_like(owner))
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(capacity, device=x.device)
    valid = (slot[None, :] < counts[:, None]).reshape(-1)                   # [size * capacity]
    pick = order.index_select(0, (starts[:, None] + slot[None, :]).clamp(max=max(n - 1, 0)).reshape(-1))
    token = torch.div(pick, top_k, rounding_mode="floor")
    send_rows = torch.where(valid[:, None], x.index_select(0, token), torch.zeros((), dtype=x.dtype, device=x.device))
    send_lids = torch.where(valid, local_tab.index_select(0, flat.index_select(0, pick)), torch.zeros_like(pick))
    splits = [capacity] * size
    def home_rows():
        position = torch.empty_like(order)
        position[order] = sorted_owner * capacity + (torch.arange(n, device=x.device) - starts.index_select(0, sorted_owner))
        return position.view(tokens, top_k)

    if mode != "serial":
        return _exchange_split(x, scores, local, comm, send_rows, send_lids, splits, splits, home_rows, mode, options)
    rows = comm.a2a(send_rows, splits, splits)
    lids = comm.a2a(send_lids, splits, splits)
    # the owner's batch: what it received, then its own tokens through the shared expert (the last local expert)
    shared = torch.full((tokens,), local.count - 1, dtype=torch.int64, device=x.device)
    roots, dest = single.expert_rows(torch.cat([rows, x.contiguous()]), None, torch.cat([lids, shared]), local, **options)
    back = comm.a2a(roots.index_select(0, dest[:size * capacity]), splits, splits)         # send-buffer order
    table = torch.cat([back, roots.index_select(0, dest[size * capacity:])])
    home = torch.cat([home_rows(),
                      size * capacity + torch.arange(tokens, device=x.device)[:, None]], dim=1).int()
    return single.combine(table, home.contiguous(), scores, width, glue=options.get("glue", "native"))


def ep_moe_forward_classes(x, router_weight, bias, local, schedule, *, emap, comm, ladder=None, **options):
    """The eager composition of the three steps: the router, ``choose_capacity``, ``ep_moe_forward_capacity``.
    Returns ``(output, capacity, largest count)``. An engine runs the first two outside its captured graphs and
    replays the graph of the chosen capacity."""
    tokens = x.shape[0]
    ids, scores = route_fused(x, router_weight, routing=GROUPED, top_k=schedule.top_k, expert_bias=bias, routed_scale=2.5)
    ladder = capacity_ladder(tokens, schedule.top_k, comm.size) if ladder is None else tuple(ladder)
    if ladder[-1] != tokens * schedule.top_k:
        raise ValueError("the last capacity is the full capacity tokens * top_k")
    capacity, largest = choose_capacity(ids, emap, comm, ladder)
    out = ep_moe_forward_capacity(x, ids, scores, local, schedule, emap=emap, comm=comm, capacity=capacity, **options)
    return out, capacity, largest


# ------------------------------------------------------------------------------------------- training ---

class SelfComm:
    """The EP = 1 transport: one rank, every route local, nothing moved."""
    rank, size = 0, 1

    def counts_device(self, send):
        return send

    def counts(self, send):
        return send.tolist()

    def a2a(self, x, send_splits, recv_splits):
        return x

    def sum(self, x):
        return x


class _EPMoe(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, router_weight, bias, gate_up, down, local, schedule, emap, comm):
        tokens, width = x.shape
        top_k, experts = schedule.top_k, emap.E
        with torch.no_grad():
            x = x.contiguous()
            owner_tab, local_tab = emap.tables(comm.rank, x.device)
            if tokens:
                ids, scores, logits = route_fused(x, router_weight, routing=GROUPED, top_k=top_k, expert_bias=bias,
                                                  routed_scale=2.5, return_logits=True)
                ids_ext = torch.cat([ids.long(), ids.new_full((tokens, 1), experts, dtype=torch.int64)], dim=1)
            else:
                scores = logits = None
                ids_ext = torch.empty((0, top_k + 1), dtype=torch.int64, device=x.device)
            rt = epf._plan_routes(ids_ext, owner_tab, comm)
            rows, lids = epf.dispatch_all(rt, comm, x, local_tab.index_select(0, ids_ext.reshape(-1)))
            roots, dest = single.expert_rows(rows, None, lids, local)
            back = epf.ret(rt, comm, roots.index_select(0, dest) if rows.shape[0] else roots)
            out = single.combine(back, rt.home_rows().contiguous(), scores, width) if tokens else torch.empty_like(x)
        ctx.state = (x, router_weight, bias, local, schedule, emap, comm, rt, rows, lids, back, scores, logits,
                     gate_up.dtype, down.dtype)
        return out

    @staticmethod
    def backward(ctx, dout):
        from isoexec.ops.moe.router_sm100 import ops as router

        (x, router_weight, bias, local, schedule, emap, comm, rt, rows, lids, back, scores, logits,
         gate_up_dtype, down_dtype) = ctx.state
        tokens, width = x.shape
        top_k, slots = schedule.top_k, schedule.top_k + 1
        need_weights = ctx.needs_input_grad[3] or ctx.needs_input_grad[4]
        with torch.no_grad():
            d = dout.float()
            if tokens:
                # the gradient of every route's root: dOut * route weight (the shared expert's slot: dOut)
                weight = torch.cat([scores, torch.ones((tokens, 1), dtype=scores.dtype, device=x.device)], dim=1)
                droot = (d[:, None, :] * weight[:, :, None]).reshape(tokens * slots, width)
            else:
                droot = torch.empty((0, width), dtype=torch.float32, device=x.device)
            (owner_droot,) = epf.dispatch(rt, comm, droot)                      # FP32 rows, bytes
            # weight gradients are stored in the master dtype by the kernel when both masters are BF16
            direct = gate_up_dtype == down_dtype == torch.bfloat16
            owner_dx, d_gate_up, d_down = single.expert_rows_backward(
                rows, lids, owner_droot, local, weight_grads=need_weights,
                grad_dtype=torch.bfloat16 if direct else torch.float32)
            dx_rows = epf.ret(rt, comm, owner_dx)                               # send-buffer order
            dw_router = torch.zeros_like(router_weight, dtype=torch.float32)
            if tokens:
                home = rt.home_rows().long()                                     # [T, slots]
                # route-weight gradient: <dOut, root> per routed slot, then the router's own backward
                dp = torch.stack([(back.index_select(0, home[:, s]) * d).sum(dim=1) for s in range(top_k)], dim=1)
                dxr, dw_router, _, _ = router.route_backward(dp.contiguous(), x, router_weight, logits, routing=GROUPED,
                                                              top_k=top_k, expert_bias=bias, routed_scale=2.5)
                dx = dxr.float()
                for s in range(slots):                                           # one chain per token, fixed slot order
                    dx = dx + dx_rows.index_select(0, home[:, s])
            else:
                dx = torch.empty((0, width), dtype=torch.float32, device=x.device)
            if comm.size > 1:
                # replicated parameters: summed over the EP group in fixed rank order (owned experts stay local)
                dw_router = comm.sum(dw_router)
                if need_weights and emap.shared_home:
                    d_gate_up[-1].copy_(comm.sum(d_gate_up[-1]))
                    d_down[-1].copy_(comm.sum(d_down[-1]))
            if need_weights:
                d_gate_up, d_down = d_gate_up.to(gate_up_dtype), d_down.to(down_dtype)
        return dx.to(x.dtype), dw_router.to(router_weight.dtype), None, d_gate_up, d_down, None, None, None, None


def ep_moe_train(x, router_weight, bias, gate_up, down, local, schedule, *, emap=None, comm=None):
    """The GLM MoE with autograd at EP = ``comm.size`` (``comm=None``: one rank holding every expert).

    ``gate_up [G, 2I, H]`` / ``down [G, H, I]``: this rank's MASTER weights (BF16 / FP32, local experts in
    ``ExpertMap.local_experts(rank)`` order, the shared expert last); ``local = PackedExperts.from_masters(gate_up,
    down, ids)``, refreshed by the caller after every optimizer step. The forward runs ``local`` and is bit for bit
    ``ep_moe_forward`` / ``ue8m0.moe`` -- the engine's forward once it derived its operands from the synced masters
    with the same function. Gradients (straight through the quantizers, BF16 operands, FP32 accumulation;
    ``ue8m0.expert_rows_backward``): ``x``, ``router_weight``, ``gate_up``, ``down``. The router's gradient and, with
    the shared expert at home, the shared expert's weight gradients are summed over the EP group in fixed rank order
    here: do not reduce them over the same group again. ``dx`` and the owned experts' gradients are the single-rank
    bits at every EP degree when every rank's tokens are a contiguous slice of the batch in rank order."""
    if comm is None:
        comm = SelfComm()
        emap = contiguous_map(schedule.experts, 1) if emap is None else emap
    return _EPMoe.apply(x, router_weight, bias, gate_up, down, local, schedule, emap, comm)
