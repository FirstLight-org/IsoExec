"""Grouped BF16 expert projections for tokens already replicated across the complete EP group."""
import torch

from isoexec.ops.moe.glm_checkpoint_sm100 import compact, replicated, ue8m0
from isoexec.ops.moe.moe_sm100 import ops
from . import grouped_bf16


def forward_routed(x, w, ep, target_batch, ids, scores, *, use_peers):
    if w.ids != ep.local:
        raise ValueError("GLM BF16 expert weights disagree with the EP ownership map")
    owners, local = ep.emap.tables(ep.rank, x.device)
    # With alignment 1, 'ends' is a cumulative count. Only the live prefix gets GEMM tiles.
    ends, source, dest, rows = compact.layout(ids, owners, local, ep.rank, ep.size, len(w.experts), 1)
    offsets = torch.nn.functional.pad(ends, (1, 0))
    plan = ops.make_plan(offsets, source.numel())
    # Inactive capacity can safely alias token zero. No expert tile or return index reads that suffix.
    grouped = x.index_select(0, source.clamp_min(0))
    # The unpadded capacity covers every route on every owner. Relate it to the global bank
    # when choosing GEMM tiles. The live offsets still launch only the experts held here.
    roots = grouped_bf16.project_experts(grouped, plan, w, target_batch, route_experts=w.count + 1)
    if ep.size == 1:
        return ue8m0.combine(roots.float(), dest.view_as(rows), scores, x.shape[1], glue="triton")
    region = replicated._peer_region(ep, x.shape[1], w.top_k, x.device) if use_peers else None
    # The down projection already rounded to BF16 at the expert ABI. Both transports widen to FP32
    # before communicating; the combine reads original global-id slots and adds the shared root last.
    return replicated.finish_roots(roots, dest, rows, scores, ep, region, glue="triton")
