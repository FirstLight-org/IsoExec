"""Replay GRPO GSM8K waves through vLLM's own scheduler and KV cache manager, on the CPU.

The engine's cache layers are registered as ``engine.bind_layer_state`` registers them on one rank, the
platform sizes the hybrid block (``Platform._align_hybrid_block_size``) and the arena is planned as
``EngineCore._initialize_kv_caches`` plans it. Each step then runs vLLM's ``Scheduler`` unchanged; the model's
output is one token for every request that completed its prompt. The replay reports what the scheduler
admitted (running requests, preemptions, steps), not a device measurement.

``resident`` adds GRPO groups of ``samples`` requests at a fixed total length and counts the requests that
hold their blocks at once before vLLM's allocator refuses the next one.
"""

from __future__ import annotations

import argparse
import json
from math import prod
from pathlib import Path


def _kda_shapes(heads: int, record_bytes: int | None):
    """One rank's (conv, records) page shapes; ``record_bytes`` replaces the built record for a projection."""
    from isoexec.ops.kda.glm_sm100.vllm_cache import native_state_shapes

    conv, records = native_state_shapes(heads)
    return conv, records if record_bytes is None else (heads, record_bytes)


def _vllm_config(checkpoint: Path, raw: dict, tp: int, storage: str, max_num_seqs: int, max_batched: int,
                 max_model_len: int, record_bytes: int | None, engine_patches: bool = True):
    from vllm.config import CacheConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig

    from isoexec.runtimes.vllm.registration import register_native_model_class
    from isoexec.runtimes.vllm.vllm_patches import patch_vllm_mamba_split_block_size

    register_native_model_class()
    if engine_patches:
        patch_vllm_mamba_split_block_size()   # the engine core's scheduler, as the plugin installs it
    settings = {"raw_model_config": raw}
    if storage == "mamba_align":
        heads = raw.get("text_config", raw)["linear_attn_config"]["num_heads"]
        settings["mamba_state_layout"] = {"shapes": _kda_shapes(heads // tp, record_bytes), "dtypes": ["bfloat16", "uint8"],
                                          "hash_block_size": 64, "checkpoint_owner": "vllm"}
    model = ModelConfig(model=str(checkpoint), skip_tokenizer_init=True, max_model_len=max_model_len,
                        dtype="bfloat16", seed=42,
                        hf_overrides={"architectures": ["VllmModel" if storage == "mamba_align" else "DenseVllmModel"]})
    cache = CacheConfig(block_size=64, enable_prefix_caching=True, prefix_match_unit=64, cache_dtype="bfloat16",
                        mamba_ssm_cache_dtype="float32",
                        mamba_cache_mode="align" if storage == "mamba_align" else "none")
    scheduler = SchedulerConfig(max_num_seqs=max_num_seqs, max_num_batched_tokens=max_batched,
                                max_model_len=max_model_len, enable_chunked_prefill=True, is_encoder_decoder=False)
    # Scheduling reads no tensor-parallel state; the cache shapes below are those of one rank at ``tp``.
    return VllmConfig(model_config=model, cache_config=cache, scheduler_config=scheduler,
                      parallel_config=ParallelConfig(tensor_parallel_size=1), additional_config={"isoexec": settings})


def _register_layers(vc, raw: dict, tp: int, storage: str, record_bytes: int | None):
    """The cache layers ``engine.bind_layer_state`` registers for every layer of the model, on one rank."""
    from isoexec.models.glm5_3_flash import config as gcfg
    from isoexec.models.glm5_3_flash.engine import BLOCK_SIZE, cache_layer_classes, prefix_record_bytes
    from isoexec.ops.attention.glm_kpool_sm100.engine import block_shapes

    geom = gcfg.geometry(raw)
    sparse_cls, _ = cache_layer_classes()
    cc, comp = vc.cache_config, vc.compilation_config
    layers = {}
    for index, kind in enumerate(geom.layers):
        prefix = f"model.layers.{index}"
        if kind == gcfg.LAYER_KDA:
            if storage == "mamba_align":
                from isoexec.ops.kda.glm_sm100.vllm_cache import ScheduledKdaStateLayer

                layer = ScheduledKdaStateLayer(f"{prefix}.kda.state", geom.linear_num_heads // tp, comp)
                if record_bytes is not None:
                    layer.get_state_shape = lambda heads=layer.heads: _kda_shapes(heads, record_bytes)
            else:
                width = prefix_record_bytes(geom, "bf16", tp, kda=True)
                layer = sparse_cls(f"{prefix}.kda.state", width, cc, comp)
            layers[layer.prefix] = layer
        else:
            for name, (rows, width, dtype) in block_shapes(False).items():
                layer = sparse_cls(f"{prefix}.sparse.{name}", rows * width * dtype.itemsize // BLOCK_SIZE, cc, comp)
                layers[layer.prefix] = layer
    return layers


def engine(checkpoint: Path, *, tp: int, budget: int, storage: str, max_num_seqs=128, max_batched=4096,
           max_model_len=2048, record_bytes: int | None = None, sparse_pages: int = 1, engine_patches: bool = True):
    """``(scheduler, receipt)``: vLLM's scheduler over the arena one rank at ``tp`` plans from ``budget`` bytes.

    Projections (not the built engine): ``record_bytes`` per (slot, head) instead of the built record, and
    ``sparse_pages`` 64-token sparse pages per vLLM block instead of one."""
    from dataclasses import replace

    from vllm.platforms.interface import Platform
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts, resolve_kv_cache_layout
    from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, get_kv_cache_configs
    from vllm.v1.core.kv_cache_utils import (
        generate_scheduler_kv_cache_config,
        resolve_cache_hit_alignment_tokens,
        resolve_kv_cache_block_sizes,
        update_kv_cache_capacity,
    )
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.structured_output import StructuredOutputManager

    raw = json.loads((checkpoint / "config.json").read_bytes())
    vc = _vllm_config(checkpoint, raw, tp, storage, max_num_seqs, max_batched, max_model_len, record_bytes,
                      engine_patches)
    layers = _register_layers(vc, raw, tp, storage, record_bytes)
    if storage == "mamba_align":
        # Worker-side hybrid sizing, after the layers exist (``Platform.update_block_size_for_backend``).
        sparse = next(layer for layer in layers.values() if ".sparse." in layer.prefix)
        Platform._align_hybrid_block_size(vc, sparse.get_attn_backend())
    register_all_kvcache_specs(vc)
    specs = {name: layer.get_kv_cache_spec(vc) for name, layer in layers.items()}
    if sparse_pages != 1:
        specs = {name: replace(spec, block_size=spec.block_size * sparse_pages) if ".sparse." in name else spec
                 for name, spec in specs.items()}
    backends = {layer.get_attn_backend() for layer in layers.values()}
    layout = resolve_kv_cache_layout(vc, [[x.name for x in get_supported_kv_cache_layouts(backends)]],
                                     specs.values())
    vc.cache_config.kv_cache_layout = layout.name
    groups = get_global_kv_cache_groups(vc, [specs])
    configs = get_kv_cache_configs(vc, [specs], [budget], groups)
    plan = generate_scheduler_kv_cache_config(configs)
    vc.cache_config.num_gpu_blocks = plan.num_blocks
    participating = [g.kv_cache_spec.block_size for g in plan.kv_cache_groups if g.kv_cache_spec.prefix_cacheable]
    vc.cache_config.block_size = min(participating or [g.kv_cache_spec.block_size for g in plan.kv_cache_groups])
    update_kv_cache_capacity(vc, plan)
    block, hash_block = resolve_kv_cache_block_sizes(plan, vc)
    alignment = resolve_cache_hit_alignment_tokens(plan, vc, block, hash_block)
    plan.hash_block_size, plan.cache_hit_alignment_tokens = hash_block, alignment
    scheduler = Scheduler(vllm_config=vc, kv_cache_config=plan, structured_output_manager=StructuredOutputManager(vc),
                          block_size=block, hash_block_size=hash_block, log_stats=True)
    tensors = configs[0].kv_cache_tensors
    receipt = dict(
        storage=storage, tp=tp, budget_bytes=budget, record_bytes_per_head=record_bytes, sparse_pages_per_block=sparse_pages,
        layout=layout.name, physical_blocks=plan.num_blocks,
        bytes_per_block=tensors[0].block_stride if layout.is_block_outermost else None,
        groups={kind: sum(type(g.kv_cache_spec).__name__ == kind for g in plan.kv_cache_groups)
                for kind in sorted({type(g.kv_cache_spec).__name__ for g in plan.kv_cache_groups})},
        group_block_tokens=sorted({g.kv_cache_spec.block_size for g in plan.kv_cache_groups}),
        scheduler_block_tokens=block, hash_block_tokens=hash_block, cache_hit_alignment_tokens=alignment,
        kda_layers=sum(".kda." in name for name in specs),
        sparse_layers=sum(name.endswith(".sparse.latent") for name in specs),
    )
    kda_spec = next(spec for name, spec in specs.items() if ".kda." in name)
    receipt.update(kda_page_bytes=kda_spec.page_size_bytes, kda_block_tokens=kda_spec.block_size,
                   kda_content_bytes=(sum(prod(s) * d.itemsize for s, d in zip(kda_spec.shapes, kda_spec.dtypes))
                                      if hasattr(kda_spec, "shapes") else kda_spec.page_size_bytes))
    return scheduler, receipt


def _request(name, prompt, max_tokens, hash_block):
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True, temperature=1.0)
    return Request(name, list(prompt), params, None, block_hasher=get_request_block_hasher(hash_block, sha256))


def wave(scheduler, prompts, samples, lengths, *, token_base=1_000_000):
    """Offer ``samples`` requests of every prompt (SkyRL's prompt-major order) with ``lengths`` response tokens."""
    from vllm.v1.outputs import ModelRunnerOutput

    requests = {}
    for p, prompt in enumerate(prompts):
        for s in range(samples):
            i = p * samples + s
            req = _request(f"r{i}", prompt, lengths[i], scheduler.kv_cache_config.hash_block_size)
            requests[req.request_id] = req
            scheduler.add_request(req)
    steps = max_running = max_scheduled = 0
    preemptions = running_steps = 0
    cache = dict(queries=0, hits=0, preempted_queries=0, preempted_hits=0)
    while scheduler.has_requests():
        out = scheduler.schedule()
        steps += 1
        stats = scheduler.kv_cache_manager.make_prefix_cache_stats()
        if stats is not None:
            for name in cache:
                cache[name] += getattr(stats, name)
        preemptions += len(out.preempted_req_ids or ())
        max_running = max(max_running, len(scheduler.running))
        running_steps += len(scheduler.running)
        max_scheduled = max(max_scheduled, len(out.num_scheduled_tokens))
        ids = list(out.num_scheduled_tokens)
        sampled = []
        for rid in ids:
            req = requests[rid]
            done = req.num_computed_tokens + out.num_scheduled_tokens[rid] >= req.num_tokens
            # A distinct token per request and position: responses never share a prefix by accident.
            sampled.append([token_base + (int(rid[1:]) * 4096 + req.num_output_tokens) % 50_000] if done else [])
        scheduler.update_from_output(out, ModelRunnerOutput(req_ids=ids, req_id_to_index={r: i for i, r in enumerate(ids)},
                                                            sampled_token_ids=sampled))
        if steps > 200_000:
            raise RuntimeError("replay did not finish")
    return dict(requests=len(requests), steps=steps, max_running=max_running, mean_running=running_steps / steps,
                max_scheduled=max_scheduled, preemptions=preemptions, generated=sum(lengths[: len(requests)]),
                prefix_cache=dict(cache, hit_rate=cache["hits"] / max(cache["queries"], 1)))


def capacity(scheduler, prompt_len, total, samples):
    """Requests whose blocks fit at once at ``total`` tokens: one live block in every Mamba group (an aligned prompt
    checkpoint is cached and evictable, not held) and every attention group's pages, the prompt's full pages
    shared by the ``samples`` requests of one prompt."""
    from vllm.v1.kv_cache_interface import MambaSpec

    plan = scheduler.kv_cache_config
    blocks = 0.0
    for group in plan.kv_cache_groups:
        spec = getattr(group.kv_cache_spec, "first_spec", group.kv_cache_spec)
        if isinstance(spec, MambaSpec):
            blocks += 1
        else:
            shared = prompt_len // spec.block_size
            blocks += -(-total // spec.block_size) - shared + shared / samples
    return dict(prompt=prompt_len, total=total, samples=samples, blocks_per_request=blocks,
                requests=int((plan.num_blocks - 1) // blocks))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path, help="model directory (config.json is read)")
    cli.add_argument("--storage", choices=("mamba_align", "token_paged"), default="mamba_align")
    cli.add_argument("--tp", type=int, default=4)
    cli.add_argument("--budget", type=int, default=12 * 2**30, help="KV/state bytes per rank")
    cli.add_argument("--inputs", type=Path, help="prepared GSM8K prompts (rows with token ids)")
    cli.add_argument("--rows", default="0:32", help="prompt rows of the wave")
    cli.add_argument("--samples", type=int, default=4)
    cli.add_argument("--lengths", type=Path, help="JSONL of measured waves; the first row's 'lengths' are replayed")
    cli.add_argument("--wave-index", type=int, default=0)
    cli.add_argument("--response", type=int, help="fixed response length instead of measured lengths")
    cli.add_argument("--capacity-total", type=int, nargs="*", default=[400], help="total lengths for resident counts")
    cli.add_argument("--capacity-prompt", type=int, default=86, help="prompt tokens of a resident request")
    cli.add_argument("--max-model-len", type=int, default=2048)
    cli.add_argument("--project-record-bytes", type=int, help="projection: KDA record bytes per (slot, head)")
    cli.add_argument("--project-sparse-pages", type=int, default=1, help="projection: 64-token sparse pages per block")
    cli.add_argument("--stock-scheduler", action="store_true", help="replay without IsoExec's engine-core patches")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    receipt = {}
    scheduler, receipt["engine"] = engine(args.checkpoint, tp=args.tp, budget=args.budget, storage=args.storage,
                                          max_model_len=args.max_model_len, record_bytes=args.project_record_bytes,
                                          sparse_pages=args.project_sparse_pages,
                                          engine_patches=not args.stock_scheduler)
    if args.inputs:
        lo, hi = map(int, args.rows.split(":"))
        prompts = [row["ids"] for row in json.loads(args.inputs.read_bytes())["prompts"][lo:hi]]
        if args.response:
            lengths = [args.response] * (len(prompts) * args.samples)
        else:
            rows = [json.loads(line) for line in args.lengths.read_text().splitlines() if line.strip()]
            lengths = rows[args.wave_index]["lengths"]
        receipt["wave"] = wave(scheduler, prompts, args.samples, lengths)
        receipt["wave"].update(rows=args.rows, prompt_tokens=sum(map(len, prompts)) * args.samples,
                               lengths_source=str(args.lengths) if not args.response else f"fixed {args.response}")
    receipt["capacity"] = [capacity(scheduler, args.capacity_prompt, total, args.samples)
                           for total in args.capacity_total]
    text = json.dumps(receipt, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
