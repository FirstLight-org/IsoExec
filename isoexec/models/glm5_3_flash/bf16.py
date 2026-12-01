"""Direct BF16 checkpoint execution with TP-sharded dense projections and expert-owned GLM rows."""
from dataclasses import replace
from functools import lru_cache
import os

import torch

from isoexec.ops.collectives.tp_tree import make_row_parallel
from isoexec.ops.mm.mm_sm100 import segments
from isoexec.ops.moe import ep_fixed_order
from isoexec.schema import Axis, Placement
from . import graphs, parallel, seams


class Bf16CheckpointProjections(seams.Bf16MasterProjections):
    """Use the declared row reduction on both hosts. The expert GEMMs use the shared BF16 provider."""

    def __init__(self, placement, d_max, target_batch):
        if placement is None:
            one = Axis(1, 0)
            placement = Placement(one, one, one, one, one, one, "engine", d_max, "fp32")
        self.tp = placement.tp.size
        self.target_batch = target_batch
        self.mhc_region = self.region(24)
        self.grouped = os.environ.get("ISOEXEC_GLM53_GROUPED_BF16") == "1"
        self.row_linear = make_row_parallel(replace(placement, leaves=d_max, leaf_dtype="fp32"),
                                            region_for_width=self.region)

    def region(self, width):
        return segments.Region(width, self.target_batch)

    @staticmethod
    @lru_cache(maxsize=128)
    def _split(k, region):
        return segments.schedule(k, 1, region).G

    def linear(self, x, weight, tp=None):
        if weight.name.endswith((".self_attn.o_proj", ".mlp.down_proj")):
            return self.row_linear(x, weight.master)
        n, k = weight.shape
        # gate/up and q_b are column-parallel. Every rank schedules the logical region's width.
        column = weight.name.endswith((".mlp.gate_proj", ".mlp.up_proj", ".self_attn.q_b_proj"))
        region = self.region(n * self.tp if column else n)
        if segments.supported(k, n) and self._split(k, region) > 1:
            from isoexec.ops.mm.sm100 import mm_linear

            return mm_linear(x, weight.master, region)
        return super().linear(x, weight)

    def linear_heads(self, x, weight, tp):
        return self.linear(parallel.copy(x, tp), weight)

    def _swiglu(self, gate, up):
        if self.grouped and not torch.is_grad_enabled():
            from isoexec.ops.moe.shared.clamped_rows import swiglu_parts

            return swiglu_parts(gate, up)
        return super()._swiglu(gate, up)

    def mlp(self, x, w, tp=None):
        # A routed or shared expert holds its entire K axis. Dense gate/up hold this TP rank's features.
        x = parallel.copy(x, tp)
        h = self._swiglu(self.linear(x, w.gate), self.linear(x, w.up))
        return self.linear(h, w.down, tp)

    def refresh(self, weights, derive=True):
        # Weight synchronization and trainer offload may replace a parameter's storage.
        for w in weights:
            if isinstance(w, seams.MoeWeights) and "grouped_bf16" in w.cache:
                from .grouped_bf16 import _weights

                _weights(w, w.cache["grouped_bf16"][0], refresh=True)
        return 0

    def _moe(self, x, w):
        if self.grouped and not torch.is_grad_enabled():
            from .grouped_bf16 import local_moe

            return local_moe(x, w, self.target_batch)
        return super()._moe(x, w)

    def _owned_roots(self, rows, local_ids, w):
        if self.grouped:
            from .grouped_bf16 import owner_roots

            return owner_roots(rows, local_ids, w, self.target_batch)
        if not rows.shape[0]:
            return rows.float()
        ids, order = local_ids.reshape(-1).sort(stable=True)
        unique, counts = torch.unique_consecutive(ids, return_counts=True)
        grouped = rows.index_select(0, order)
        chunks = []
        off = 0
        for local, count in zip(unique.tolist(), counts.tolist()):
            end = off + count
            chunks.append(self.mlp(grouped[off:end], w.experts[local]))
            off = end
        # Each receive row occurs once. One placement also gives backward one gather over all roots.
        return torch.empty_like(rows).index_copy_(0, order, torch.cat(chunks)).float()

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
        roots = self._owned_roots(rows, lids, w)
        slots = ep_fixed_order.collect(layout, ep.comm, roots).reshape(home.shape[0], w.top_k, home.shape[1])
        if not home.shape[0]:
            return home
        if self.grouped and not torch.is_grad_enabled():
            from isoexec.ops.moe.shared.clamped_rows import fold_returned_roots

            return fold_returned_roots(slots, scores, self.mlp(home, w.experts[-1]))
        acc = torch.zeros_like(home, dtype=torch.float32)
        for i in range(w.top_k):
            acc = acc + slots[:, i] * scores[:, i:i + 1]
        return (acc + self.mlp(home, w.experts[-1]).float()).to(home.dtype)

    def _routed(self, x, w, ep, tp):
        if torch.is_grad_enabled() and (x.requires_grad or w.router.requires_grad
                                        or any(p.trained for e in w.experts for p in (e.gate, e.up, e.down))):
            from .bf16_training import train_moe

            return train_moe(self, x, w, ep, tp)
        if ep is None:
            return self._moe(x, w) if x.shape[0] else x
        if ep.rollout_token_limit is not None:
            from isoexec.ops.moe.expert_parallel import engine_home_exchange
            from isoexec.runtimes.vllm.vllm_plugin import engine_token_bound

            bound = engine_token_bound(x.shape[0], fallback=ep.rollout_token_limit)
            return engine_home_exchange(x, tp, bound, lambda home: self._exchange(home, w, ep))
        home, restore = parallel.engine_home(x, tp)
        return restore(self._exchange(home, w, ep))

    def moe(self, x, w, ep=None, tp=None, decode=False):
        if graphs.capturing():
            if (ep is None and self.grouped and not torch.is_grad_enabled() and
                    w.cache.get("grouped_bf16", (object(),))[0] == self.target_batch):
                # All expert counts, stable token offsets and launch bounds live on the GPU. A warm
                # descriptor table has a persistent address even across engine weight refreshes.
                return self._moe(x, w)
            # Keep the variable-size exchanges and expert runs in a host break. The next captured
            # segment always reads the same output address, including on later routes and batch shapes.
            out = torch.empty_like(x)
            graphs.cut(lambda: out.copy_(self._routed(x, w, ep, tp)))
            return out
        return self._routed(x, w, ep, tp)
