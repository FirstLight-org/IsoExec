"""TP and EP transports of the hosted GLM-5.3-Flash layers: ONE interface, two realizations each.

    TP   ``gather(x)``  every rank's tensor in rank order (bytes; nothing is reduced in transit)
         ``merge(root)`` the K-shard FP32 roots of a row-parallel projection merged in the declared fixed order
                         (rank order, adjacent-pair tree: the FP8 kernel's ``ue8m0.tp_merge``)
         ``sum(x)``      rank-ordered FP32 sum of per-rank partial gradients, one rounding (``collectives.ordered_sum``)
         (``leaf_tree(root, tp)``: KDA o_proj completes the adjacent-pair FP32 tree, then rounds once)
         sequence parallelism (trainer, ``Placement.sp``): the same three, each keeping this rank's equal
         contiguous token chunk -- ``gather_rows(x)`` (the chunks concatenated in rank order, bytes),
         ``sum_scatter(x)`` (this rank's rows of ``sum``: the rank-ordered FP32 sum, one rounding) and
         ``merge_bf16_root_scattered(root)`` (this rank's rows of the KDA tree's BF16 root)
    EP   the transport of ``ops/moe/ep_fixed_order`` (``counts``, ``counts_device``, ``a2a``, ``sum``)

* NCCL: ``DistTp`` / ``ep_fixed_order.DistComm`` over a ``torch.distributed`` group (what the runtimes hand over in
  ``Placement.tp.group`` / ``.ep.group``).
* multiplexed: ``SimTp`` / ``ep_fixed_order.SimComm`` -- logical ranks as threads of one process on one card, moving
  the same tensors through shared slots between barriers (NCCL refuses several ranks on one physical GPU). A
  ``Placement`` axis whose ``group`` already IS such a transport is used as it is.

Token rows under EP (who is the home of a row):

* with autograd (trainer): the TP ranks of a group hold the same ``T`` rows; TP rank ``r`` is the home of rows
  ``[T r // tp, T (r + 1) // tp)`` (V4.1's canonical partition). The EP group spans TP groups and data-parallel
  replicas, so an EP rank's rows are a contiguous slice of the concatenated batch in EP-rank order; counts differ
  between ranks (a replica's microbatch is its own) and may be zero -- ``ep_moe_train`` sizes its exchange per step.
* without autograd (engine; a trainer's no-grad forward): EP rank ``r`` of ``ep`` is the home of rows
  ``[r C, (r + 1) C)`` with ``C = ceil(T / ep)``, zero rows appended so that EVERY rank enters the exchange with
  exactly ``C`` rows (what the fixed-capacity exchange of captured graphs requires); the padding rows' outputs are
  dropped.

Completed rows travel back as bytes (``gather``); the backward of the split gathers the home ranks' dx the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


# ------------------------------------------------------------------------------------------------- TP transports
class DistTp:
    """A TP group over ``torch.distributed`` (NCCL)."""

    def __init__(self, group) -> None:
        import torch.distributed as dist

        self.group = group
        self.rank, self.size = dist.get_rank(group), dist.get_world_size(group)

    def gather(self, x):
        import torch.distributed as dist

        x = x.contiguous()
        parts = [torch.empty_like(x) for _ in range(self.size)]
        dist.all_gather(parts, x, group=self.group)
        return parts

    def merge_bf16_root(self, root):
        """Complete the declared adjacent-pair tree over rank-ordered FP32 nodes."""
        import torch.distributed as dist
        from isoexec.ops.kda.glm_sm100.engine import tree_combine_stacked

        if self.size not in (1, 2, 4, 8):
            raise ValueError("KDA subtrees require a power-of-two TP group of at most eight ranks")
        node = root.contiguous()
        if not node.numel():
            return torch.empty_like(node, dtype=torch.bfloat16)
        if self.size == 1:
            return tree_combine_stacked(node.unsqueeze(0))
        if node.is_cuda and node.ndim == 2 and node.shape[1] % 8 == 0:
            from isoexec.ops.collectives.pik_bootstrap import ensure_pik

            ensure_pik()
            from pik.owner import lamport_all_reduce

            combined = lamport_all_reduce(node.unsqueeze(0), self.group, torch.bfloat16)
            if combined is not None:
                return combined
        # One rank-major receive buffer, directly consumed by the existing tree kernel.
        rows = node.new_empty((self.size, *node.shape))
        dist.all_gather_into_tensor(rows.view(-1), node.view(-1), group=self.group)
        return tree_combine_stacked(rows)

    def merge(self, root):
        from isoexec.ops.mm.glm_fp8_sm100.ue8m0 import tp_merge

        return tp_merge(root, self.group)

    def sum(self, x):
        from isoexec.ops.collectives.ordered_sum import ordered_sum

        return ordered_sum(x, self.group)

    def sum_once(self, x):
        """``sum(x)`` in one exchange round: the owners' element ranges span the tensor (the bits are ``sum``'s --
        the chunking of ``ordered_sum`` only bounds its scratch). For the small concatenations of ``copy_many``."""
        from isoexec.ops.collectives.ordered_sum import ordered_sum

        return ordered_sum(x, self.group, chunk_elements=max(1, x.numel()))

    # ---- sequence parallelism: this rank keeps rows [rank T / size, (rank + 1) T / size)
    def gather_rows(self, x):
        """Every rank's chunk concatenated in rank order along rows (bytes: P2P staging or NCCL all-gather)."""
        from isoexec.ops.collectives.tp_bytes import _gather_dim0

        return _gather_dim0(x, self.size, self.group)

    def sum_scatter(self, x):
        """This rank's rows of ``sum(x)``: the rank-ordered FP32 sum of the ranks' partials, one rounding
        (``ordered_sum.ordered_sum_scatter``: one all-to-all of the row chunks, no all-gather)."""
        from isoexec.ops.collectives.ordered_sum import ordered_sum_scatter

        sp_rows(x.shape[0], self.size, "sum_scatter")
        return ordered_sum_scatter(x, self.group)

    def sum_scatter_and_sum(self, x, flat):
        """``(sum_scatter(x), sum(flat))`` from ONE all-to-all: rank ``r`` receives every rank's partial of its rows
        of ``x`` and every rank's whole ``flat`` (one dtype), and sums each in rank order (``sum_partials``: the bits
        of ``sum_scatter`` and of ``sum``, element by element, one rounding) -- the whole ``flat`` on every rank
        alike, no all-gather. For a small ``flat`` beside the rows (KDA's f_a / g_a / output-norm partials)."""
        import torch.distributed as dist

        from isoexec.ops.collectives.ordered_sum import sum_partials

        rows = sp_rows(x.shape[0], self.size, "sum_scatter")
        if not x.numel() or x.dtype != flat.dtype:
            return self.sum_scatter(x), self.sum(flat)
        flat = flat.reshape(1, -1)
        send = torch.cat([x.contiguous().view(self.size, -1), flat.expand(self.size, -1)], 1)
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=self.group)  # received[r]: rank r's partials for this rank
        own, whole = sum_partials(received.unbind(0)).split([send.shape[1] - flat.shape[1], flat.shape[1]])
        return own.view(rows, *x.shape[1:]), whole

    def merge_bf16_root_scattered(self, root):
        """This rank's rows of ``merge_bf16_root(root)``: the ranks' FP32 subtree roots of its rows completed by the
        same balanced adjacent-pair tree (pik's ``tree_reduce_scatter``: the tree the Lamport and legacy merges
        share), one rounding. A reduce-scatter's bytes instead of an all-reduce's."""
        from isoexec.ops.collectives.pik.allreduce import tree_reduce_scatter

        if self.size not in (1, 2, 4, 8):
            raise ValueError("KDA subtrees require a power-of-two TP group of at most eight ranks")
        rows = sp_rows(root.shape[0], self.size, "merge_bf16_root_scattered")
        node = root.contiguous()
        if not node.numel():
            return node.new_empty((rows, *node.shape[1:]), dtype=torch.bfloat16)
        return tree_reduce_scatter(node, group=self.group).to(torch.bfloat16)


class SimTp:
    """A TP group multiplexed on one card: ``world`` is an ``ep_fixed_order.SimWorld`` of the group's size
    (``comm``: the rank's exchange on it; default a plain ``SimComm``)."""

    def __init__(self, world, rank: int, comm=None) -> None:
        from isoexec.ops.moe.ep_fixed_order import SimComm

        self._comm = SimComm(world, rank) if comm is None else comm
        self.rank, self.size = rank, world.size

    def gather(self, x):
        x = x.contiguous()
        return [part.clone() for part in self._comm._exchange([x] * self.size)]

    def merge(self, root):
        from isoexec.ops.mm.glm_fp8_sm100.ops import merge_partials

        if root.dtype != torch.float32:
            raise ValueError("K shards are merged in FP32")
        return merge_partials(torch.stack(self.gather(root)))          # what ``tp_merge`` does after its all_gather

    def sum(self, x):
        from isoexec.ops.collectives.ordered_sum import sum_partials

        return sum_partials(self.gather(x))

    def gather_rows(self, x):
        return torch.cat(self.gather(x), 0)

    def _exchange_rows(self, x, what):
        rows = sp_rows(x.shape[0], self.size, what)
        x = x.contiguous()
        return [part.clone() for part in self._comm._exchange(list(x.split(rows, 0)))]

    def sum_scatter(self, x):
        from isoexec.ops.collectives.ordered_sum import sum_partials

        return sum_partials(self._exchange_rows(x, "sum_scatter"))

    def merge_bf16_root_scattered(self, root):
        from isoexec.ops.kda.glm_sm100.engine import tree_combine

        return tree_combine(self._exchange_rows(root, "merge_bf16_root_scattered"))


class _Raw:
    """Device memory at an address as CUDA array interface (unowned)."""

    def __init__(self, pointer: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (pointer, False), "version": 2}


def _raw_bytes(t):
    """The bytes of ``t`` as a uint8 view that does NOT keep ``t``'s memory alive (the caller guarantees the
    address stays valid while the view is used: a tensor of a captured graph at replay)."""
    nbytes = t.numel() * t.element_size()
    if not nbytes:
        return torch.empty(0, dtype=torch.uint8, device=t.device)
    return torch.as_tensor(_Raw(t.data_ptr(), nbytes), device=t.device)


class Multiplex:
    """Logical ranks of one or several groups as threads of ONE process on one card. One logical rank runs at a
    time (it holds ``lock``, as if the kernels and their caches were entered by a process of its own) and yields
    at a collective; an error on one rank breaks every barrier, so the others stop instead of waiting.

        mux = Multiplex(); tpw, epw = mux.world(4), mux.world(4)
        results = mux.run([lambda r=r: rank_body(mux.tp(tpw, r), mux.ep(epw, r)) for r in range(4)])
    """

    def __init__(self) -> None:
        import threading

        self.lock = threading.Lock()
        self.worlds: list = []

    def world(self, size: int):
        from isoexec.ops.moe.ep_fixed_order import SimWorld

        self.worlds.append(SimWorld(size))
        return self.worlds[-1]

    def ep(self, world, rank: int):
        """The EP transport (``ep_fixed_order.SimComm``) of ``rank`` on ``world``."""
        from isoexec.ops.moe.ep_fixed_order import SimComm

        from . import graphs

        mux = self

        class Comm(SimComm):
            def _exchange(self, parts):
                # A collective of the multiplexed transport is a barrier between threads, not a kernel. Eagerly: the
                # rank yields, the tensors pass through the world's slots. While a decode step is being captured
                # (``graphs.Chain``) it is a host break of the chain: the segment ends before the rank yields (so
                # no capture is open while another rank runs), and what arrives is COPIED, inside the barrier
                # (every rank has finished its segment, none has resumed), into rows of this rank's own that the
                # next segment captured -- a replay passes the same tensors (fixed addresses, refilled by the
                # segment before) through the barrier and lands them at the same addresses.
                world_, landing = self.world, []

                def host():
                    torch.cuda.synchronize()
                    mux.lock.release()
                    try:
                        world_.slots[self.rank] = parts
                        world_.barrier.wait()
                        got = [world_.slots[src][self.rank] for src in range(self.size)]
                        if captured:
                            if not landing:
                                landing.extend(torch.empty_like(t) for t in got)
                            for mine, theirs in zip(landing, got):
                                mine.copy_(theirs)
                            torch.cuda.synchronize()
                            got = landing
                        world_.barrier.wait()
                        return got
                    finally:
                        mux.lock.acquire()

                captured = graphs.capturing()
                if captured and not all(isinstance(p, torch.Tensor) for p in parts):
                    raise RuntimeError("a captured step exchanges tensors only (counts are read in a host break)")
                return graphs.cut(host)

            def a2a(self, x, send_splits, recv_splits):
                # Under a capture: the allocations of ``DistComm.a2a`` and nothing else. The receive buffer is
                # allocated INSIDE the capture (from the capture's pool, like ``x.new_empty`` there) and neither it
                # nor the send buffer is kept alive by the transport: the host break moves bytes between fixed
                # ADDRESSES (non-owning views, as NCCL holds raw pointers), so both are the graph's temporaries --
                # freed when the program drops them, reusable by what the same capture allocates later and by the
                # next graph of the pool. (``_exchange`` above would keep a clone of the send buffer alive in the
                # pool and a landing copy in ordinary memory for the life of the graph: memory of this multiplexed
                # realization that a rank over NCCL does not have, per graph and never shared.)
                if not graphs.capturing():
                    return super().a2a(x, send_splits, recv_splits)
                x = x.contiguous()
                send, recv = [int(v) for v in send_splits], [int(v) for v in recv_splits]
                out = x.new_empty((sum(recv),) + tuple(x.shape[1:]))
                row = x[0].numel() * x.element_size() if x.shape[0] else 0
                src, dst = _raw_bytes(x), _raw_bytes(out)
                send_at = [row * sum(send[:i]) for i in range(len(send) + 1)]
                recv_at = [row * sum(recv[:i]) for i in range(len(recv) + 1)]
                world_, me = self.world, self.rank

                def host():
                    torch.cuda.synchronize()
                    mux.lock.release()
                    try:
                        world_.slots[me] = (src, send_at)
                        world_.barrier.wait()
                        for peer in range(world_.size):       # inside the barrier: every rank's segment has ended
                            theirs, at = world_.slots[peer]
                            part = theirs[at[me]:at[me + 1]]
                            if part.numel() != recv_at[peer + 1] - recv_at[peer]:
                                raise RuntimeError(f"a2a: rank {peer} sends {part.numel()} bytes to rank {me}, which "
                                                   f"expects {recv_at[peer + 1] - recv_at[peer]}")
                            dst[recv_at[peer]:recv_at[peer + 1]].copy_(part)
                        torch.cuda.synchronize()
                        world_.barrier.wait()
                    finally:
                        mux.lock.acquire()

                graphs.cut(host)
                return out

        return Comm(world, rank)

    def tp(self, world, rank: int) -> SimTp:
        return SimTp(world, rank, self.ep(world, rank))

    def run(self, bodies):
        """``bodies[i]()`` on thread i; returns their results in order."""
        import threading

        out, err = [None] * len(bodies), [None] * len(bodies)
        device = torch.cuda.current_device() if torch.cuda.is_available() else None

        def body(i):
            self.lock.acquire()
            try:
                if device is not None:
                    torch.cuda.set_device(device)
                torch.autograd.set_multithreading_enabled(False)      # backward runs on this rank's thread
                out[i] = bodies[i]()
            except BaseException as exc:  # noqa: BLE001 -- re-raised below
                err[i] = exc
                from . import graphs

                graphs.observe(exc, f"multiplexed rank {i} of {len(bodies)}")     # GLM_CAPTURE_AFTER_OOM from here on
                for world in self.worlds:
                    world.barrier.abort()
            finally:
                self.lock.release()

        threads = [threading.Thread(target=body, args=(i,)) for i in range(len(bodies))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        first = [e for e in err if e is not None and not isinstance(e, threading.BrokenBarrierError)]
        broken = [e for e in err if e is not None]
        if first or broken:
            raise (first or broken)[0]
        return out


_TRANSPORT = ("gather", "merge", "sum")
_EP_TRANSPORT = ("a2a", "counts", "sum")
_COMMS: dict = {}


def tp_transport(axis) -> Any | None:
    """The TP transport of a ``Placement`` axis: None at size 1; the axis' own group when it is a transport
    (multiplexed); ``DistTp`` over a ``torch.distributed`` group."""
    if axis is None or axis.size == 1:
        return None
    group = axis.group
    if all(hasattr(group, name) for name in _TRANSPORT):
        tp = group
    else:
        tp = DistTp(group)
    if (tp.size, tp.rank) != (axis.size, axis.rank):
        raise ValueError(f"TP transport rank {tp.rank} of {tp.size} for placement rank {axis.rank} of {axis.size}")
    return tp


def ep_transport(axis):
    """The EP transport of a ``Placement`` axis: None at size 1; the axis' own group when it is a transport;
    one ``ep_fixed_order.DistComm`` per ``torch.distributed`` group otherwise."""
    if axis is None or axis.size == 1:
        return None
    group = axis.group
    if all(hasattr(group, name) for name in _EP_TRANSPORT):
        comm = group
    else:
        from isoexec.ops.moe.ep_fixed_order import DistComm

        hit = _COMMS.get(id(group))
        if hit is None or hit[0] is not group:
            hit = _COMMS[id(group)] = (group, DistComm(group))
        comm = hit[1]
    if (comm.size, comm.rank) != (axis.size, axis.rank):
        raise ValueError(f"EP transport rank {comm.rank} of {comm.size} for placement rank {axis.rank} of {axis.size}")
    return comm


@dataclass
class EpGroup:
    """One rank's expert parallelism: the FP8 kernel's ownership map (``ep.contiguous_map``: the ONLY map), this
    rank's local experts in its order (owned global ids ascending, the shared expert's id last: computed at home)
    and the transport."""
    size: int
    rank: int
    emap: Any
    comm: Any
    rollout_token_limit: int | None = None

    @staticmethod
    def of(experts: int, comm) -> "EpGroup | None":
        if comm is None:
            return None
        from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map

        return EpGroup(comm.size, comm.rank, contiguous_map(experts, comm.size), comm)

    @property
    def local(self) -> tuple[int, ...]:
        return tuple(self.emap.local_experts(self.rank))

    @property
    def owned(self) -> tuple[int, ...]:
        return self.local[:-1]


def colocated_tp_ep(tp, ep) -> bool:
    """Whether every EP member has the same replicated TP inputs."""
    import torch.distributed as dist
    from isoexec.ops.moe.ep_fixed_order import DistComm

    return (isinstance(tp, DistTp) and isinstance(ep.comm, DistComm) and tp.size == ep.size
            and set(dist.get_process_group_ranks(tp.group)) == set(dist.get_process_group_ranks(ep.comm.group)))


def owned_experts(experts: int, ep: int, rank: int) -> tuple[int, ...]:
    """Global ids of the routed experts EP rank ``rank`` of ``ep`` holds (``ep.contiguous_map``)."""
    from isoexec.ops.moe.glm_checkpoint_sm100.ep import contiguous_map

    return tuple(e for e in contiguous_map(experts, ep).local_experts(rank) if e < experts)


# ---------------------------------------------------------------------------------------- TP autograd pieces
class _Merge(torch.autograd.Function):
    """K-shard FP32 roots -> the complete FP32 root on every rank. Backward: every rank evaluates the same loss on
    the same complete root, so the gradient of the sum with respect to this rank's addend is the incoming gradient
    as it is (nothing crosses ranks)."""

    @staticmethod
    def forward(ctx, root, tp):
        return tp.merge(root)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def merge(root, tp):
    """``tp.merge`` with the backward of a sum of per-rank addends."""
    if torch.is_grad_enabled() and root.requires_grad:
        return _Merge.apply(root, tp)
    return tp.merge(root)


class _Copy(torch.autograd.Function):
    """A replicated activation entering per-rank consumers (this rank's attention heads): identity forward; backward
    sums the ranks' partial gradients in rank order, so everything behind it gets the same complete gradient on
    every rank."""

    @staticmethod
    def forward(ctx, x, tp):
        ctx.tp = tp
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return ctx.tp.sum(grad), None


def copy(x, tp):
    if tp is None or not (torch.is_grad_enabled() and x.requires_grad):
        return x
    return _Copy.apply(x, tp)


class _CopyMany(torch.autograd.Function):
    """``copy`` of several replicated tensors of one dtype that enter the same per-rank consumers (KDA's f_a, g_a
    and output-norm weight): identity forward; backward: ONE rank-ordered sum of the gradients' concatenation
    (``tp.sum_once``). The sum is elementwise, so each tensor receives the bits its own ``copy`` gives, from one
    exchange instead of one per tensor."""

    @staticmethod
    def forward(ctx, tp, *xs):
        ctx.tp = tp
        return tuple(x.view_as(x) for x in xs)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grads):
        flat = torch.cat([g.reshape(-1) for g in grads])
        total = getattr(ctx.tp, "sum_once", ctx.tp.sum)(flat)
        return (None, *(part.view(g.shape) for part, g in zip(total.split([g.numel() for g in grads]), grads)))


def copy_many(xs, tp):
    """``[copy(x, tp) for x in xs]`` with one exchange in backward for the tensors that need a gradient (one dtype)."""
    xs = list(xs)
    if tp is None or not torch.is_grad_enabled():
        return xs
    live = [i for i, x in enumerate(xs) if x.requires_grad]
    if len(live) < 2 or len({xs[i].dtype for i in live}) != 1:
        return [copy(x, tp) for x in xs]
    for i, y in zip(live, _CopyMany.apply(tp, *(xs[i] for i in live))):
        xs[i] = y
    return xs


class _LeafTree(torch.autograd.Function):
    """The ranks' FP32 subtree roots of KDA's row-parallel o_proj (``kda/glm_sm100/engine``: eight fixed leaves, a
    rank holds ``8 / tp`` aligned ones) -> the BF16 layer output on every rank: the roots gathered in rank order
    (bytes) and the SAME balanced adjacent-pair tree completed (``engine.tree_combine``), one rounding. Backward: as
    ``_Merge`` -- the complete root is a sum of per-rank addends."""

    @staticmethod
    def forward(ctx, root, tp):
        return _combine_bf16_root(root, tp)

    @staticmethod
    def backward(ctx, grad):
        return grad.float(), None


def leaf_tree(root, tp):
    """KDA's o_proj over the TP group: this rank's FP32 subtree root -> the BF16 output (the TP 1 bits)."""
    if root.dtype != torch.float32:
        raise ValueError("KDA o_proj subtree roots are FP32")
    if torch.is_grad_enabled() and root.requires_grad:
        return _LeafTree.apply(root, tp)
    return _combine_bf16_root(root, tp)


def _combine_bf16_root(root, tp):
    if isinstance(tp, DistTp):
        return tp.merge_bf16_root(root)
    from isoexec.ops.kda.glm_sm100.engine import tree_combine

    return tree_combine(tp.gather(root))


# ------------------------------------------------------------------------- sequence parallelism (trainer)
# Under ``Placement.sp`` the residual streams between the layers hold this rank's equal contiguous chunk of the packed
# tokens (Megatron's SP layout, which is ``train_spans`` at a token count TP divides). A layer gathers its normed
# input rows where a token-mixing or column-parallel stage reads every row, and its TP reduction keeps this rank's
# rows instead of completing every row on every rank. Each rank's rows are the bits of the replicated program: the
# gathers move bytes, and every reduction is elementwise in the rows (the same tree / the same rank order).

def sp_rows(tokens: int, size: int, what: str = "sequence parallelism") -> int:
    """Rows of each rank's chunk; refuses a token count the group does not divide (SkyRL pads each packed sequence
    to a multiple of TP)."""
    if tokens % size:
        raise ValueError(f"{what}: {tokens} packed tokens do not split into {size} equal chunks; the host pads each "
                         f"packed sequence to a multiple of TP")
    return tokens // size


def sp_span(tokens: int, tp) -> tuple[int, int]:
    rows = sp_rows(tokens, tp.size)
    return tp.rank * rows, (tp.rank + 1) * rows


class _SpGather(torch.autograd.Function):
    """This rank's chunk -> every row, for consumers that leave a per-rank partial input gradient (this rank's heads
    or features: what ``copy`` precedes without SP). Backward: this rank's rows of the rank-ordered sum
    (``tp.sum_scatter``) -- the rows ``copy``'s ``tp.sum`` gives them."""

    @staticmethod
    def forward(ctx, x, tp):
        ctx.tp = tp
        return tp.gather_rows(x)

    @staticmethod
    def backward(ctx, grad):
        return ctx.tp.sum_scatter(grad), None


def sp_gather(x, tp):
    """``_SpGather``: replaces ``copy`` at the input of a head- or feature-sharded stage under SP."""
    if torch.is_grad_enabled() and x.requires_grad:
        return _SpGather.apply(x, tp)
    return tp.gather_rows(x)


class _SpGatherReplicated(torch.autograd.Function):
    """This rank's chunk -> every row, for a stage whose input gradient is already COMPLETE and identical on every
    rank (it reads the rows with replicated weights and sums its head-local partials itself, as the sparse attention
    does through ``copy``). Backward: this rank's rows, nothing summed."""

    @staticmethod
    def forward(ctx, x, tp):
        ctx.tp = tp
        return tp.gather_rows(x)

    @staticmethod
    def backward(ctx, grad):
        a, b = sp_span(grad.shape[0], ctx.tp)
        return grad[a:b].contiguous(), None


class _SpGatherCopy(torch.autograd.Function):
    """``sp_gather(x)`` and ``copy_many(ws)`` of one stage (KDA: the rows its heads read, and f_a, g_a and the
    output-norm weight): forward the gathered rows and the tensors unchanged; backward ONE exchange
    (``tp.sum_scatter_and_sum``) gives this rank's rows of the summed input gradient and the whole summed gradient
    of each tensor -- the bits ``sp_gather`` and ``copy`` give them."""

    @staticmethod
    def forward(ctx, tp, x, *ws):
        ctx.tp = tp
        return (tp.gather_rows(x), *(w.view_as(w) for w in ws))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dx, *dws):
        flat = torch.cat([g.reshape(-1) for g in dws])
        rows, whole = ctx.tp.sum_scatter_and_sum(dx, flat)
        return (None, rows, *(part.view(g.shape) for part, g in zip(whole.split([g.numel() for g in dws]), dws)))


def sp_gather_copy(x, ws, tp):
    """``(sp_gather(x, tp), copy_many(ws, tp))``: one exchange in backward when ``x`` and the tensors of ``ws`` that
    take a gradient share x's dtype and the transport sums both at once (``DistTp``); otherwise the two apart."""
    ws = list(ws)
    live = [i for i, w in enumerate(ws) if w.requires_grad]
    if (torch.is_grad_enabled() and x.requires_grad and live and hasattr(tp, "sum_scatter_and_sum")
            and all(ws[i].dtype == x.dtype for i in live)):
        out = _SpGatherCopy.apply(tp, x, *(ws[i] for i in live))
        for i, y in zip(live, out[1:]):
            ws[i] = y
        return out[0], ws
    return sp_gather(x, tp), copy_many(ws, tp)


def sp_gather_replicated(x, tp):
    if torch.is_grad_enabled() and x.requires_grad:
        return _SpGatherReplicated.apply(x, tp)
    return tp.gather_rows(x)


class _SpCopy(torch.autograd.Function):
    """``copy`` of several replicated activations of every row under SP (the rows a TP group divides): identity
    forward. Backward: the per-rank partial gradients side by side along the last dim, this rank's rows of their
    rank-ordered sum (``tp.sum_scatter``) and every rank's rows gathered as bytes (``tp.gather_rows``). Each element
    is ``tp.sum``'s: the same partials added in the same rank order in FP32, one rounding. One reduce-scatter and one
    gather for all the tensors, in place of an all-reduce for each."""

    @staticmethod
    def forward(ctx, tp, *xs):
        ctx.tp, ctx.like = tp, [(x.shape[1], x.dtype, x.device) for x in xs]
        ctx.set_materialize_grads(False)
        return tuple(x.view_as(x) for x in xs)

    @staticmethod
    def backward(ctx, *grads):
        rows = next(g.shape[0] for g in grads if g is not None)
        parts = [g if g is not None else torch.zeros((rows, w), dtype=dt, device=dev)
                 for g, (w, dt, dev) in zip(grads, ctx.like)]
        both = parts[0] if len(parts) == 1 else torch.cat(parts, 1)
        full = ctx.tp.gather_rows(ctx.tp.sum_scatter(both))
        return None, *full.split([w for w, _, _ in ctx.like], 1)


def sp_copy(tp, *xs):
    """``copy`` of 2-D activations of every row that per-rank consumers read under SP (``_SpCopy``): one reduce-scatter
    and one gather in backward for all of them. The row count must split into equal TP chunks (``sp_rows``)."""
    if not (torch.is_grad_enabled() and any(x.requires_grad for x in xs)):
        return xs
    if any(x.ndim != 2 or x.shape[0] != xs[0].shape[0] or x.dtype != xs[0].dtype for x in xs):
        raise ValueError("sp_copy: 2-D tensors of one row count and dtype")
    sp_rows(xs[0].shape[0], tp.size, "sp_copy")
    return _SpCopy.apply(tp, *xs)


class _LeafTreeScattered(torch.autograd.Function):
    """``_LeafTree`` keeping this rank's rows: the ranks' FP32 subtree roots of those rows completed by the same
    tree, one rounding. Backward: the complete root is a sum of per-rank addends whose rows every rank read, so each
    rank's addend receives the gradient of every row -- the rows' gradients gathered as bytes."""

    @staticmethod
    def forward(ctx, root, tp):
        ctx.tp = tp
        return tp.merge_bf16_root_scattered(root)

    @staticmethod
    def backward(ctx, grad):
        return ctx.tp.gather_rows(grad.contiguous()).float(), None


def leaf_tree_scattered(root, tp):
    """KDA's o_proj over the TP group under SP: this rank's FP32 subtree root of every row -> the BF16 output of this
    rank's rows (those rows of ``leaf_tree``)."""
    if root.dtype != torch.float32:
        raise ValueError("KDA o_proj subtree roots are FP32")
    if torch.is_grad_enabled() and root.requires_grad:
        return _LeafTreeScattered.apply(root, tp)
    return tp.merge_bf16_root_scattered(root)


# -------------------------------------------------------------------------------------------- EP token rows
def train_spans(tokens: int, world: int) -> list[tuple[int, int]]:
    """Home rows of each TP rank under autograd: the canonical contiguous partition (ragged, possibly empty)."""
    return [(tokens * r // world, tokens * (r + 1) // world) for r in range(world)]


def engine_spans(tokens: int, world: int) -> tuple[list[tuple[int, int]], int]:
    """Home rows of each rank without autograd, and the common entry count ``C = ceil(tokens / world)``."""
    count = -(-tokens // world)
    return [(min(tokens, r * count), min(tokens, (r + 1) * count)) for r in range(world)], count


def _gather_rows(x, spans, tp, width=None):
    """Every rank's home rows -> all rows in order (each rank sends ``width`` rows: its own, zero padded)."""
    width = max(b - a for a, b in spans) if width is None else width
    if x.shape[0] != width:
        send = x.new_zeros((width, *x.shape[1:]))
        send[:x.shape[0]].copy_(x)
    else:
        send = x
    parts = tp.gather(send)
    return torch.cat([p[:b - a] for p, (a, b) in zip(parts, spans)], 0)


class _Scatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, spans, tp):
        ctx.spans, ctx.tp = spans, tp
        a, b = spans[tp.rank]
        return x[a:b].contiguous()

    @staticmethod
    def backward(ctx, grad):
        return _gather_rows(grad, ctx.spans, ctx.tp), None, None


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, spans, tp):
        ctx.span = spans[tp.rank]
        return _gather_rows(x, spans, tp)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.span
        return grad[a:b].contiguous(), None, None


def train_home(x, tp):
    """``(home rows of this rank, finish)``: ``finish(out_home)`` returns the completed rows of every rank in order.
    ``tp`` None (TP 1): every row is at home here."""
    if tp is None:
        return x, lambda out: out
    spans = train_spans(x.shape[0], tp.size)
    return _Scatter.apply(x, spans, tp), lambda out: _Gather.apply(out, spans, tp)


def engine_home(x, tp):
    """As ``train_home`` without autograd, every rank entering with the same row count (zero rows appended)."""
    if tp is None or tp.size == 1:
        return x, lambda out: out
    tokens = x.shape[0]
    spans, count = engine_spans(tokens, tp.size)
    a, b = spans[tp.rank]
    home = x.new_zeros((count, *x.shape[1:]))
    home[:b - a].copy_(x[a:b])
    return home, lambda out: _gather_rows(out, spans, tp, width=count)


__all__ = ["DistTp", "EpGroup", "Multiplex", "SimTp", "copy", "engine_home", "engine_spans", "ep_transport", "leaf_tree",
           "leaf_tree_scattered", "merge", "owned_experts", "sp_gather", "sp_gather_replicated", "sp_rows", "sp_span",
           "tp_transport", "train_home", "train_spans"]
