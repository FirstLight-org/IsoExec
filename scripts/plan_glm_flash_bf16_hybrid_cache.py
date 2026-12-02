"""Run the installed vLLM hybrid cache planner on the released BF16 geometry (CPU only)."""

import argparse
from collections import Counter
import json
from math import ceil, prod
from pathlib import Path
from types import SimpleNamespace

import torch
import vllm
from vllm.config import CacheConfig
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups, get_kv_cache_groups
from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config,
    get_max_concurrency_for_kv_cache_config,
    partial_hash_hits_enabled,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec, MambaSpec

from isoexec.ops.attention.glm_kpool_sm100.engine import PAGE, block_shapes
from isoexec.ops.kda.glm_sm100.engine import KdaStatePool
from isoexec.ops.kda.glm_sm100.record_layout import HEAD_DIM


def plan(model_config, tp, budget, max_length):
    model = model_config.get("text_config", model_config)
    kda = model["linear_attn_config"]
    heads = kda["num_heads"] // tp
    if heads * tp != kda["num_heads"] or kda["head_dim"] != HEAD_DIM:
        raise ValueError("unsupported head partition or state width")
    conv, record = KdaStatePool.state_shapes(tp, kda["num_heads"], kda["short_conv_kernel_size"])
    planes = block_shapes(fp8=False)
    sparse_page_bytes = sum(rows * cols * dtype.itemsize for rows, cols, dtype in planes.values())
    cache = CacheConfig(block_size=PAGE, mamba_cache_mode="align", enable_prefix_caching=True, prefix_match_unit=PAGE)
    cache.kv_cache_layout = "BLHNC"
    config = SimpleNamespace(
        cache_config=cache, kv_transfer_config=None,
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(max_model_len=max_length),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
    )
    register_all_kvcache_specs(config)
    results = {}
    for name, state, dtype, align_to_width in (
        ("scheduled_open_hash64", record, torch.uint8, False),
        ("scheduled_open_aligned", record, torch.uint8, True),
        ("registered_mla_mamba_align", record, torch.uint8, True),
        ("closed_matrix_only_counterfactual", (heads, HEAD_DIM, HEAD_DIM), torch.float32, True),
    ):
        content_bytes = prod(conv) * torch.bfloat16.itemsize + prod(state) * dtype.itemsize
        physical = ceil(content_bytes / sparse_page_bytes) * PAGE if align_to_width else PAGE
        page_size_padded = None
        if name == "registered_mla_mamba_align":
            # The platform aligns against the registered BF16 absorbed MLA
            # latent, independently of our selector's three private features.
            # This is get_head_size() for the released non-RoPE MLA config.
            if not model["mla_use_nope"] or model["qk_rope_head_dim"]:
                raise ValueError("registered MLA planner expects GLM absorbed non-RoPE geometry")
            latent_bytes = model["kv_lora_rank"] * torch.bfloat16.itemsize
            physical = ceil(content_bytes / (PAGE * latent_bytes)) * PAGE
            page_size_padded = physical * latent_bytes
        state_spec = MambaSpec(
            block_size=physical, shapes=(conv, state), dtypes=(torch.bfloat16, dtype), page_size_padded=page_size_padded,
            mamba_type=MambaAttentionBackendEnum.GDN_ATTN, mamba_cache_mode="align",
            num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=PAGE,
        )
        specs = {f"kda.{i}": state_spec for i in kda["kda_layers"]}
        for i in kda["full_attn_layers"]:
            for field, (rows, cols, plane_dtype) in planes.items():
                width = rows * cols * plane_dtype.itemsize // PAGE
                specs[f"sparse.{i}.{field}"] = MLAAttentionSpec(
                    block_size=PAGE, num_kv_heads=1, head_size=width, dtype=torch.uint8,
                )
        groups = get_kv_cache_groups(config, specs)
        allocation = get_kv_cache_config_from_groups(config, groups, budget)
        scheduling = generate_scheduler_kv_cache_config([allocation])
        scheduler, hash_size = resolve_kv_cache_block_sizes(scheduling, config)
        alignment = resolve_cache_hit_alignment_tokens(scheduling, config, scheduler, hash_size)
        concurrent = get_max_concurrency_for_kv_cache_config(config, allocation)
        tensors = allocation.kv_cache_tensors
        # In BLHNC every placement aliases the same device backing allocation from byte 0.
        assert all(not tensor.host_resident for tensor in tensors)
        arena_bytes, = {tensor.size for tensor in tensors}
        stride, = {tensor.block_stride for tensor in tensors}
        assert arena_bytes == allocation.num_blocks * stride <= budget
        results[name] = dict(
            kda_physical_block_tokens=physical, scheduler_alignment_tokens=scheduler,
            resolved_hash_tokens=hash_size, resolved_cache_hit_tokens=alignment,
            partial_hash_hits_enabled=partial_hash_hits_enabled(groups, hash_size),
            kda_state_bytes=state_spec.state_content_size_bytes, kda_checkpoint_blocks=1,
            groups=len(groups), manager_groups=dict(Counter(type(g.kv_cache_spec).__name__ for g in scheduling.kv_cache_groups)),
            logical_layers=len(specs), allocator_views=len(tensors), shared_device_arena_bytes=arena_bytes,
            physical_bytes_per_block=stride, num_physical_blocks=allocation.num_blocks,
            fractional_requests_at_max_length=concurrent, capacity_equivalent_tokens=int(concurrent * max_length),
        )
    return dict(vllm_version=vllm.__version__, tp=tp, budget_bytes_per_rank=budget, max_length=max_length,
                prefix_match_unit=PAGE, results=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model_config", type=Path)
    cli.add_argument("--tp", type=int, default=4)
    cli.add_argument("--budget", type=int, default=12 * 2**30)
    cli.add_argument("--max-length", type=int, default=2048)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    receipt = json.dumps(plan(json.loads(args.model_config.read_bytes()), args.tp, args.budget, args.max_length), indent=2)
    if args.output:
        args.output.write_text(receipt + "\n")
    else:
        print(receipt)
