"""Count actual Megatron buffer layout and SkyRL disk-Adam chunk bytes for the BF16 four-node recipe."""

import argparse
import json
from collections import Counter
from inspect import signature
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import torch
from estimate_glm_flash_bf16_training_capacity import native_parameters, placed_parameters
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from skyrl.backends.skyrl_train.distributed.megatron.optimizer_offload_to_disk import DiskOptimizerStateStore

from isoexec.models.glm5_3_flash import config
from isoexec.ops.collectives.ordered_sum import ordered_sum


def symbolic_tensor(numel, dtype):
    return torch.empty(numel, dtype=dtype, device="meta")


def replica_fold_volume(named, dep):
    """Logical peer-address bytes of _Home.backward's ordered FP32 weight reductions."""
    world = dep.trainer.ep
    chunk = signature(ordered_sum).parameters["chunk_elements"].default
    if world <= 2 or world != dep.ranks:
        raise ValueError("this accounting requires one EP world spanning all hosts")
    counts = Counter()
    for name, p, _ in named:
        if not p.requires_grad or not getattr(p, "ep_replicated", False):
            continue
        if p.numel() < max(world, chunk):
            raise ValueError(f"{name} uses ordered_sum's smaller all-gather path")
        counts["weight_tensors"] += 1
        counts["fp32_input_bytes"] += p.numel() * 4
        counts["all_to_all_calls"] += ceil(p.numel() / (world * chunk))
        counts["all_gather_calls"] += ceil(p.numel() / (world * chunk))
        # Each block is padded to an integral number of columns per destination.
        padded = ceil(p.numel() / world) * world * 4
        counts["nonself_sent_bytes_per_rank"] += 2 * (padded // world) * (world - 1)
        counts["off_host_addressed_bytes_per_rank"] += 2 * (padded // world) * (world - dep.gpus_per_node)
    return dict(counts)


def partition_independent_chunks(store, elements, groups, unique_groups):
    # Equal groups may bridge zero padding. Distinct groups never do. A real
    # grouping lies between these two extremes for the occupied chunk intervals.
    store.dist_opt.model_param_group_index_map = groups
    chunks = store._build_chunks(elements)
    store.dist_opt.model_param_group_index_map = unique_groups
    disjoint_chunks = store._build_chunks(elements)

    def extents(plan):
        return [(c.start, c.end, c.main_on_disk) for c in plan]

    if extents(chunks) != extents(disjoint_chunks):
        raise ValueError("physical chunk extents depend on optimizer groups; use the actual optimizer groups")
    return chunks


def budget(checkpoint, dep, arm, param_rank, chunk_elements):
    raw = json.loads((checkpoint / "config.json").read_text())
    named = list(
        native_parameters(checkpoint, dep, param_rank)
        if arm == "native"
        else placed_parameters(raw, dep, "trainer", param_rank)
    )
    names = {p: n for n, p, role in named if p.requires_grad}
    frozen = sum(p.numel() * p.element_size() for n, p, role in named if not p.requires_grad)
    dp = dep.trainer.dp
    edp = dep.ranks // (dep.trainer.ep * dep.trainer.etp)
    if edp != 1:
        raise ValueError("the audited four-node recipe uses expert data parallel size one")
    ddp = DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=True)
    # SkyRL disables overlap_grad_reduce; this makes the native DDP set
    # bucket_size=None while preserving the per-param and end-of-bucket padding.
    layout = DistributedOptimizer.compute_full_param_layout(
        list(names), None, dp, ddp, expert_data_parallel_world_size=edp
    )
    uniform_groups = dict.fromkeys(names, (0, 0))
    distinct_groups = {p: (i, 0) for i, p in enumerate(names)}
    result = []
    for dp_rank in range(dp):
        totals = Counter()
        for key, plan in layout.layouts.items():
            opt_dp = edp if key.is_expert_parallel else dp
            opt_rank = 0 if key.is_expert_parallel else dp_rank
            total = plan.bucket_indices[-1][1]
            params = symbolic_tensor(total, key.param_dtype)
            grads = symbolic_tensor(total, key.grad_dtype)
            pg = SimpleNamespace(size=lambda n=opt_dp: n, rank=lambda i=opt_rank: i)
            buf = SimpleNamespace(
                param_data=params,
                param_dtype=key.param_dtype,
                grad_data=grads,
                num_optimizer_shards=plan.num_optimizer_shards,
                data_parallel_group=pg,
                buckets=[SimpleNamespace(offset=a, grad_data=grads[a:b]) for a, b in plan.bucket_indices],
                param_index_map=plan.param_index_map,
            )
            ranks = DistributedOptimizer._build_gbuf_range_map(buf)
            store = object.__new__(DiskOptimizerStateStore)
            store.dist_opt = SimpleNamespace(buffers=[buf], gbuf_ranges=[ranks])
            store.moment_dtype = torch.float32
            chunks = partition_independent_chunks(store, chunk_elements, uniform_groups, distinct_groups)
            totals["param_buffer_bytes"] += params.numel() * params.element_size()
            totals["grad_buffer_bytes"] += grads.numel() * grads.element_size()
            raw_elems = sum(p.numel() for p in plan.param_index_map)
            totals["padding_param_bytes"] += (total - raw_elems) * params.element_size()
            totals["ordinary_dp_grad_elements"] += 0 if key.is_expert_parallel else total
            totals["ordinary_dp_param_bytes"] += 0 if key.is_expert_parallel else total * params.element_size()
            category = "expert" if key.is_expert_parallel else "dense"
            totals[f"{category}_chunks"] += len(chunks)
            totals[f"{category}_file_bytes"] += sum(store._chunk_nbytes(c) for c in chunks)
            for c in chunks:
                totals["largest_chunk_gpu_state_bytes"] = max(
                    totals["largest_chunk_gpu_state_bytes"], store._chunk_nbytes(c)
                )
        totals["file_bytes"] = totals["expert_file_bytes"] + totals["dense_file_bytes"]
        totals["read_write_bytes_per_update"] = 2 * totals["file_bytes"]
        totals["frozen_param_bytes"] = frozen
        totals["pinned_disk_staging_bytes"] = (
            64 * 2**20 * (int(totals["expert_chunks"] > 0) + int(totals["dense_chunks"] > 0))
        )
        # A DP reduce-scatter / parameter all-gather exchanges (D-1)/D of
        # each full logical payload per participant for a ring implementation.
        totals["ordinary_dp_reduce_scatter_ring_sent_bytes"] = totals["ordinary_dp_grad_elements"] * 4 * (dp - 1) // dp
        totals["ordinary_dp_param_all_gather_ring_sent_bytes"] = totals["ordinary_dp_param_bytes"] * (dp - 1) // dp
        result.append(dict(dp_rank=dp_rank, **totals))
    return {
        "arm": arm,
        "materialized_model_rank": param_rank,
        "dp": dp,
        "edp": edp,
        "chunk_elements": chunk_elements,
        "scope": "official 45-layer meta registered tensors, pinned Megatron layout and SkyRL chunk planner",
        "physical_chunk_layout_group_independent": True,
        "home_weight_gradients_per_backward": replica_fold_volume(named, dep) if arm == "isoexec" else None,
        "dense_dp_ranks": result,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("arm", choices=("native", "isoexec"))
    ap.add_argument("--param-rank", type=int, default=0)
    ap.add_argument("--chunk-elements", type=int, default=16_000_000)
    ap.add_argument(
        "--deployment",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json",
    )
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    dep = config.Deployment.load(a.deployment)
    if a.chunk_elements < 1 or not 0 <= a.param_rank < dep.ranks:
        ap.error("invalid chunk size or model rank")
    a.output.write_text(json.dumps(budget(a.checkpoint, dep, a.arm, a.param_rank, a.chunk_elements), indent=2) + "\n")


if __name__ == "__main__":
    main()
