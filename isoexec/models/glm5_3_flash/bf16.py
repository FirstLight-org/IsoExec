"""Direct BF16 checkpoint execution with TP-sharded dense projections and expert-owned GLM rows."""
from dataclasses import dataclass, replace
from functools import lru_cache
import os

import torch

from isoexec.ops.collectives.tp_tree import make_row_parallel, make_row_parallel_rs
from isoexec.ops.mm.mm_sm100 import segments
from isoexec.ops.moe import ep_fixed_order
from isoexec.schema import Axis, Placement
from . import graphs, parallel, seams


@dataclass
class _ReplicatedProjectionPair:
    weight: torch.Tensor
    widths: tuple[int, int]
    region: segments.Region

    def __call__(self, x):
        from isoexec.ops.mm.sm100 import mm_linear

        return mm_linear(x, self.weight, self.region).split(self.widths, dim=-1)

    def refresh(self, left, right):
        from isoexec.ops.mm.packed_proj import restore_packed_views

        return restore_packed_views((left, right), self.weight.split(self.widths))


#: Weights whose K is sharded over TP (the row-parallel tree) and weights whose rows are (the logical region's width
#: is the whole weight's on every rank); ``prebuilt_sweep`` derives the engine's kernels from the same names.
ROW_PARALLEL = (".self_attn.o_proj", ".mlp.down_proj")
COLUMN_PARALLEL = (".mlp.gate_proj", ".mlp.up_proj", ".self_attn.q_b_proj")


@lru_cache(maxsize=128)
def region_cuts_k(n, k, width, target_batch):
    """True when the declared region of logical ``width`` cuts this ``[n, k]`` weight's K (``mm_sm100``'s region
    plan serves it); False: one chain, the shared BF16 provider (``seams.Bf16MasterProjections.linear``)."""
    return segments.supported(k, n) and segments.schedule(k, 1, segments.Region(width, target_batch)).G > 1


def bf16_wire_return(layout, comm, roots):
    """Return the owner's BF16 roots home (``ep_fixed_order.collect``) and widen them to FP32 there: the payload is
    the BF16 tensor the expert program wrote, so the transport is lossless by construction (half the bytes of
    widening before the exchange, the same FP32 values after it)."""
    if roots.dtype != torch.bfloat16:
        raise TypeError(f"the EP return carries the owner's BF16 roots, got {roots.dtype}")
    return ep_fixed_order.collect(layout, comm, roots).float()


class Bf16CheckpointProjections(seams.Bf16MasterProjections):
    """Use the declared row reduction on both hosts. The expert GEMMs use the shared BF16 provider."""

    def __init__(self, placement, d_max, target_batch):
        if placement is None:
            one = Axis(1, 0)
            placement = Placement(one, one, one, one, one, one, "engine", d_max, "fp32")
        self.persistent = None
        self.tp = placement.tp.size
        self.target_batch = target_batch
        self.mhc_region = self.region(24)
        requested = os.environ.get("ISOEXEC_GLM53_GROUPED_BF16")
        self.auto_training = placement.side == "trainer" and requested is None
        self.grouped = placement.side in ("engine", "trainer") if requested is None else requested == "1"
        tree = replace(placement, leaves=d_max, leaf_dtype="fp32")
        self.row_linear = make_row_parallel(tree, region_for_width=self.region)
        #: sequence parallelism (trainer): the same tree, keeping this rank's rows (``tp_tree.make_row_parallel_rs``)
        self.sp = placement.sp and placement.tp.size > 1
        self.row_linear_rs = make_row_parallel_rs(tree, region_for_width=self.region) if self.sp else None

    def prepare_engine_experts(self, w, tp, ep, max_tokens):
        from .bf16_mega import prepare

        if self.persistent is None:
            self.persistent = prepare(w, tp, ep, self.target_batch, max_tokens)
        else:
            self.persistent.refresh(w)

    def region(self, width):
        return segments.Region(width, self.target_batch)

    @staticmethod
    @lru_cache(maxsize=128)
    def _split(k, region):
        return segments.schedule(k, 1, region).G

    def linear(self, x, weight, tp=None, scatter=False):
        """``scatter`` (sequence parallelism, a row-parallel weight): this rank's rows of the merged output."""
        if weight.name.endswith(ROW_PARALLEL):
            if scatter:
                if self.row_linear_rs is None:
                    raise ValueError(f"{weight.name}: a scattered row-parallel output needs a sequence-parallel "
                                     "placement")
                return self.row_linear_rs(x, weight.master)
            return self.row_linear(x, weight.master)
        if scatter:
            raise ValueError(f"{weight.name}: only a row-parallel projection keeps this rank's rows")
        n, k = weight.shape
        # gate/up and q_b are column-parallel. Every rank schedules the logical region's width.
        width = n * self.tp if weight.name.endswith(COLUMN_PARALLEL) else n
        if region_cuts_k(n, k, width, self.target_batch):
            from isoexec.ops.mm.sm100 import mm_linear

            return mm_linear(x, weight.master, self.region(width))
        return super().linear(x, weight)

    def bind_replicated_pair(self, left, right):
        """Share one input read when both named weight matrices have the same declared K tree."""
        from isoexec.ops.mm.packed_proj import adjacent_rows

        nl, k = left.shape
        nr, kr = right.shape
        if k != kr or not all(segments.supported(k, width) for width in (nl, nr, nl + nr)):
            return None
        region = self.region(nl)
        groups = self._split(k, region)
        if groups <= 1 or self._split(k, self.region(nr)) != groups:
            return None
        joined = adjacent_rows((left.master, right.master))
        if joined is None:
            return None

        # The joined width selects a physical tile. The original logical region supplies the K tree.
        return _ReplicatedProjectionPair(joined, (nl, nr), region)

    def linear_heads(self, x, weight, tp):
        return self.linear(parallel.copy(x, tp), weight)

    def _grouped_for(self, x, w):
        if not self.grouped:
            return False
        from .grouped_bf16 import supports, supports_training_owner

        if self.auto_training:
            return torch.is_grad_enabled() and supports_training_owner(x, w, self.target_batch)
        return supports(x, w, self.target_batch)

    def _swiglu(self, gate, up):
        if (self.grouped and not self.auto_training and not torch.is_grad_enabled() and gate.is_cuda and gate.dtype == torch.bfloat16
                and torch.cuda.get_device_capability(gate.device) == (10, 0)):
            from isoexec.ops.moe.shared.clamped_rows import swiglu_parts

            return swiglu_parts(gate, up)
        return super()._swiglu(gate, up)

    def mlp(self, x, w, tp=None, sp=False):
        """A routed or shared expert holds its entire K axis. Dense gate/up hold this TP rank's features. ``sp``
        (the dense MLP under sequence parallelism): ``x`` and the output are this rank's chunk of the rows; the rows
        are gathered for gate / up (the partial dx summed into this rank's rows in rank order) and down_proj's tree
        keeps this rank's rows."""
        if sp:
            if tp is None or not w.down.name.endswith(ROW_PARALLEL):
                raise ValueError("sequence parallelism runs the TP-sharded dense MLP only")
            x = parallel.sp_gather(x, tp)
        else:
            x = parallel.copy(x, tp)
        gate, up = self.linear(x, w.gate), self.linear(x, w.up)
        if (torch.is_grad_enabled() and (gate.requires_grad or up.requires_grad)
                and gate.ndim == 2 and gate.stride(-1) == up.stride(-1) == 1
                and w.gate.name.endswith(".mlp.gate_proj") and gate.is_cuda and gate.dtype == torch.bfloat16
                and torch.cuda.get_device_capability(gate.device) == (10, 0)):
            from isoexec.ops.moe.shared.clamped_rows import swiglu_parts_training

            h = swiglu_parts_training(gate, up)
        else:
            h = self._swiglu(gate, up)
        return self.linear(h, w.down, tp, scatter=sp)

    def refresh(self, weights, derive=True):
        # Weight synchronization and trainer offload may replace a parameter's storage.
        for w in weights:
            if not isinstance(w, seams.MoeWeights):
                continue
            from . import grouped_bf16

            grouped_bf16.refresh(w)
        return 0

    def _moe(self, x, w):
        if not torch.is_grad_enabled() and self._grouped_for(x, w):
            from .grouped_bf16 import local_moe

            return local_moe(x, w, self.target_batch)
        return super()._moe(x, w)

    def _owned_roots(self, rows, local_ids, w):
        """FP32 widening of ``_owned_root_rows`` (exact)."""
        return self._owned_root_rows(rows, local_ids, w).float()

    def _owned_root_rows(self, rows, local_ids, w):
        """The owner's expert roots of its received rows, in receive order, as the BF16 tensor every path writes
        (each element one rounding of its expert's FP32 down-projection root). The EP return carries this tensor
        itself and the home widens it after receipt, so the wire is lossless by construction."""
        if not self.auto_training and self._grouped_for(rows, w):
            from .grouped_bf16 import owner_root_rows

            return owner_root_rows(rows, local_ids, w, self.target_batch)
        if not rows.shape[0]:
            return rows
        if self.auto_training and self._grouped_for(rows, w):
            from isoexec.ops.moe.moe_sm100 import ops
            from .grouped_bf16 import scheduled_training_roots

            route = ops.route(local_ids.reshape(-1, 1).int().contiguous(), len(w.experts))
            order = route.inverse.long()
            grouped = rows.index_select(0, order)
            bounds = tuple(route.grouped.offsets.tolist())
            root = scheduled_training_roots(grouped, bounds, w, self.target_batch, route.grouped)
            if root is not None:
                return torch.empty_like(rows).index_copy_(0, order, root)
            blocks = [(e, end - start) for e, (start, end) in enumerate(zip(bounds, bounds[1:])) if end > start]
        else:
            ids, order = local_ids.reshape(-1).sort(stable=True)
            unique, counts = torch.unique_consecutive(ids, return_counts=True)
            grouped = rows.index_select(0, order)
            blocks = zip(unique.tolist(), counts.tolist())
        chunks = []
        off = 0
        for local, count in blocks:
            end = off + count
            chunks.append(self.mlp(grouped[off:end], w.experts[local]))
            off = end
        # Each receive row occurs once. One placement also gives backward one gather over all roots.
        return torch.empty_like(rows).index_copy_(0, order, torch.cat(chunks))

    def _exchange(self, home, w, ep):
        if w.ids != ep.local:
            raise ValueError("GLM BF16 expert weights disagree with the EP ownership map")
        if home.shape[0]:
            ids, scores = seams.route(home, w)
        else:
            ids = home.new_empty((0, w.top_k), dtype=torch.int32)
            scores = home.new_empty((0, w.top_k), dtype=torch.float32)
        owners, local_ids = ep.emap.tables(ep.rank, home.device)
        layout = ep_fixed_order._plan_routes(ids, owners, ep.comm)
        rows, lids = ep_fixed_order.dispatch_all(layout, ep.comm, home, local_ids[ids.flatten().long()])
        roots = self._owned_root_rows(rows, lids, w)
        slots = bf16_wire_return(layout, ep.comm, roots).reshape(home.shape[0], w.top_k, home.shape[1])
        if not home.shape[0]:
            return home
        if not torch.is_grad_enabled() and self._grouped_for(home, w):
            from isoexec.ops.moe.shared.clamped_rows import fold_returned_roots

            return fold_returned_roots(slots, scores, self.mlp(home, w.experts[-1]))
        acc = torch.zeros_like(home, dtype=torch.float32)
        for i in range(w.top_k):
            acc = acc + slots[:, i] * scores[:, i:i + 1]
        return (acc + self.mlp(home, w.experts[-1]).float()).to(home.dtype)

    def _routed(self, x, w, ep, tp, sp=False):
        if torch.is_grad_enabled() and (x.requires_grad or w.router.requires_grad
                                        or any(p.trained for e in w.experts for p in (e.gate, e.up, e.down))):
            from .bf16_training import train_moe

            return train_moe(self, x, w, ep, tp, sp=sp)
        if sp:
            # The chunk IS this rank's home rows (``engine_home`` at a token count TP divides, no padding row).
            if ep is None:
                raise ValueError("GLM sequence parallelism needs EP > 1")
            return self._exchange(x, w, ep)
        if ep is None:
            return self._moe(x, w) if x.shape[0] else x
        if ep.rollout_token_limit is not None:
            from isoexec.ops.moe.expert_parallel import engine_home_exchange
            from isoexec.runtimes.vllm.vllm_plugin import engine_token_bound

            bound = engine_token_bound(x.shape[0], fallback=ep.rollout_token_limit)
            return engine_home_exchange(x, tp, bound, lambda home: self._exchange(home, w, ep))
        home, restore = parallel.engine_home(x, tp)
        return restore(self._exchange(home, w, ep))

    def moe(self, x, w, ep=None, tp=None, decode=False, sp=False):
        """``sp`` (the trainer under sequence parallelism): ``x`` is this rank's chunk of the rows, which are its home
        rows of the EP exchange; the output is the same chunk."""
        if sp:
            return self._routed(x, w, ep, tp, sp=True)
        if self.persistent is not None and not torch.is_grad_enabled() and w is self.persistent.weights:
            return self.persistent(x)
        mode = os.getenv("ISOEXEC_GLM53_EP_OVERLAP")
        if (not torch.is_grad_enabled() and ep is not None
                and ep.rollout_token_limit is None and ep.emap.shared_home
                and mode in ("replicated_decode", "replicated_direct", "replicated_nccl")
                and self._grouped_for(x, w)):
            from isoexec.ops.moe.glm_checkpoint_sm100 import replicated

            if 0 < x.shape[0] <= replicated.MAX_TOKENS and parallel.colocated_tp_ep(tp, ep):
                from .bf16_replicated import forward_routed

                # A descriptor created inside capture would copy stale host-side TMA pointers at replay.
                # The first, cold call runs outside capture, as does any pointer refresh after weight sync.
                from .grouped_bf16 import prepared

                if not graphs.capturing() or prepared(w, self.target_batch, x.shape[0] * (w.top_k + 1),
                                                      route_experts=w.count + 1):
                    ids, scores = seams.route(x, w)
                    return forward_routed(x, w, ep, self.target_batch, ids, scores,
                                          use_peers=mode != "replicated_nccl")
        if graphs.capturing():
            from .grouped_bf16 import prepared

            if (ep is None and not torch.is_grad_enabled() and self._grouped_for(x, w) and
                    prepared(w, self.target_batch, x.shape[0] * (w.top_k + 1))):
                # All expert counts, stable token offsets and launch bounds live on the GPU. A warm
                # descriptor table has a persistent address even across engine weight refreshes.
                return self._moe(x, w)
            # Keep the variable-size exchanges and expert runs in a host break. The next captured
            # segment always reads the same output address, including on later routes and batch shapes.
            out = torch.empty_like(x)
            graphs.cut(lambda: out.copy_(self._routed(x, w, ep, tp)))
            return out
        return self._routed(x, w, ep, tp)
