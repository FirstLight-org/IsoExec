"""The settings table of the four-B200 three-arm DeepSeek-V4.1-Flash low-bit comparison, in one place.

Three arms on the same four cards, back to back, one IsoExec commit, one SkyRL commit, one venv, one checkpoint:

    native-bf16   stock native SkyRL: BF16 Megatron train, the release's FP8/FP4 vLLM rollout, requantize at sync
    isoexec       IsoExec engine + IsoExec trainer
    native-fq     native-bf16 with SKYRL_DSV41_FAKE_QUANT=vllm_sm100 (fake quant at the engine's quantization points,
                  BF16 straight-through backward), and nothing else different

The launcher passes LAUNCH_OVERRIDES to every arm; the gate asserts EXPECTED on the values the live processes built;
the cross-arm diff classifies every remaining difference with CLASSIFIED (class a: IsoExec itself, b: forced with a
written reason; anything unmatched is d, unexplained). PENDING lists the settings a dev lane has not landed yet: only a
non-final (smoke) launch may relax them, the gate then reports them as PENDING, and a final launch refuses them all.
"""
from __future__ import annotations

ARMS = ("native-bf16", "isoexec", "native-fq")
BASELINE = "native-bf16"
NATIVE_ARMS = ("native-bf16", "native-fq")
CARDS = (1, 2, 4, 5)                       # nvidia-smi indices; 0 and 3 banned by the user, 6 throttled
LOCK_DIR = "/raid/user_data/akj2/glm53-attn/runs"
FAKE_QUANT_ENV = "SKYRL_DSV41_FAKE_QUANT"
FAKE_QUANT_VALUE = "vllm_sm100"
DEPLOYMENT = "isoexec/models/deepseek_v4_1_flash/deploy/node1x4_gsm8k_lowbit.json"

# The workload and engine/trainer settings of the timed arms (SPEC.md "Fixed inputs").
STEPS = 10
WORKLOAD = dict(seed=42, train_batch_size=16, policy_mini_batch_size=16, n_samples_per_prompt=4,
                max_prompt_length=512, max_generate_length=1024, policy_loss_type="dppo", use_entropy_loss=True,
                lr=1e-6, max_grad_norm=1.0, max_tokens_per_microbatch=1536, temperature=1.0, top_p=1.0, top_k=-1,
                min_p=0.0)
# Two engines, each TP2 + EP2, colocated on the four cards (SPEC.md, 2026-12-07): the recipe's several engines with
# per-engine sleep/wake and weight sync, and an engine TP that differs from the trainer's, as on 3x8 (engine TP8,
# trainer TP4). Fallback, recorded if two engines on one host hit a blocker: one TP4/EP4 engine (V41_ENGINES=1).
ENGINE = dict(engines=2, tp=2, pp=1, dp=1, enable_expert_parallel=True, max_num_seqs=128, max_num_batched_tokens=4096,
              max_model_len=2048, enable_prefix_caching=True, enable_chunked_prefill=True,
              cudagraph_mode="FULL_AND_PIECEWISE", max_cudagraph_capture_size=128, seed=42, sleep_level=2,
              gpu_memory_utilization=0.5, kv_cache_memory_bytes=8 << 30)
if __import__("os").environ.get("V41_ENGINES", "2") == "1":      # the recorded fallback layout
    ENGINE.update(engines=1, tp=4)
ENGRAM_COPY_GIB = 188.83          # one host copy of the V4.1 Engram tables (the coordinator's figure)
TRAINER = dict(tp=4, pp=1, dp=1, ep=4, etp=1, cp=1, sequence_parallel=True, mlp_chunks_for_training=64,
               gradient_accumulation_fusion=True, moe_router_bias_update_rate=0.0, remove_microbatch_padding=True,
               capture_max_tokens=1728)
# The slice every arm trains (coordinator, 2026-12-07): L2's physical six-layer slice (release layers 0, 1, 2, 20, 24,
# 25 stored as layers.0..5, routed experts 0..255 at their leading 256 channels, codes and scales copied byte for byte,
# one Engram row: release layer 1, its table read from the release shard) with IsoExec's declaration in config.json
# (isoexec_recipe sm100_lowbit_native; isoexec_subset with layout "physical"). Native reads neither field. SPEC named
# slice6e256 (release layers 0, 1, 14, 20, 24, 25, two Engram rows); it is a config-level subset (the release's full
# index plus isoexec_subset) that only IsoExec's loader resolves, so no native arm can read it. The choice was made
# from the checkpoint layout, before any arm tried e256 (report.py states it).
CHECKPOINT = "/raid/user_data/akj2/v41-3arm/scratch/l4/ckpt/slice6be256n-decl"
CHECKPOINT_MANIFEST = "2d44980dfc294d12ff41f5096c5e1ce8e422cf7ba34abc119f7ea9edfe23e4d4"
SLICE_NOTE = ("SPEC named slice6e256 (release layers [0, 1, 14, 20, 24, 25], two Engram rows). The arms train "
              "slice6be256n-decl instead (release layers [0, 1, 2, 20, 24, 25], one Engram row: L2's physical slice, "
              "IsoExec's recipe and physical-subset declaration added to its config.json, which native reads neither of). "
              "This was decided from the checkpoint layout before any arm tried e256: slice6e256 is a config-level "
              "subset (the release's full index, 96,085 keys under release names at full expert width, plus "
              "isoexec_subset), which only IsoExec's loader resolves; SkyRL, vLLM, Megatron and transformers read no "
              "isoexec_* field, so a native arm would load release layers 0..5 at full width. No native load of e256 "
              "was attempted.")

# Optimizer state placement, the same in every arm. /raid has ~45 GB free and slice6e256's FP32 Adam state is
# ~100 GB (12 B per trained parameter), so the default is SkyRL's CPU offload (run_v41_gsm8k.py's base); "disk" is the
# 3x8 recipe's node-local disk Adam, for when the coordinator has freed room (V41_ADAM=disk).
ADAM = ("cpu", "disk")

_MC = "trainer.policy.megatron_config"
_TC = f"{_MC}.transformer_config_kwargs"
_IE = "generator.inference_engine"
_KW = f"{_IE}.engine_init_kwargs"


def launch_overrides(steps: int, adam: str, adam_dir: str, run: str) -> list[str]:
    """SkyRL key=value overrides every arm gets, in this order (the arm switch adds nothing here)."""
    w, e, t = WORKLOAD, ENGINE, TRAINER
    out = [
        "trainer.placement.policy_num_nodes=1", "trainer.placement.policy_num_gpus_per_node=4",
        f"{_MC}.tensor_model_parallel_size={t['tp']}", f"{_MC}.pipeline_model_parallel_size={t['pp']}",
        f"{_MC}.context_parallel_size={t['cp']}", f"{_MC}.expert_model_parallel_size={t['ep']}",
        f"{_MC}.expert_tensor_parallel_size={t['etp']}",
        f"{_IE}.num_engines={e['engines']}", f"{_IE}.tensor_parallel_size={e['tp']}", f"{_IE}.pipeline_parallel_size=1",
        f"{_IE}.expert_parallel_size=1", f"{_IE}.max_num_batched_tokens={e['max_num_batched_tokens']}",
        f"{_IE}.enable_prefix_caching=true", f"{_IE}.gpu_memory_utilization={e['gpu_memory_utilization']}",
        f"{_KW}.enable_expert_parallel=true", f"{_KW}.enable_chunked_prefill=true",
        f"{_KW}.max_num_seqs={e['max_num_seqs']}", f"{_KW}.max_model_len={e['max_model_len']}",
        f"{_KW}.kv_cache_memory_bytes={e['kv_cache_memory_bytes']}",
        f"{_KW}.compilation_config.cudagraph_mode={e['cudagraph_mode']}",
        f"{_KW}.compilation_config.max_cudagraph_capture_size={e['max_cudagraph_capture_size']}",
        f"{_KW}.cudagraph_metrics=true", f"{_KW}.enable_logging_iteration_details=true",
        # trainer: SP, no recompute, 64 MLP chunks, packed THD, grad-accum fusion, frozen router bias and indexer
        "trainer.gradient_checkpointing=false", f"{_TC}.sequence_parallel=true",
        f"{_TC}.mlp_chunks_for_training={t['mlp_chunks_for_training']}", f"{_TC}.gradient_accumulation_fusion=true",
        f"{_TC}.moe_router_bias_update_rate={t['moe_router_bias_update_rate']}", f"{_MC}.freeze_dsa_indexer=true",
        "trainer.remove_microbatch_padding=true", f"{_MC}.empty_cuda_cache=null",
        f"{_MC}.moe_grouped_gemm=true", f"{_MC}.moe_token_dispatcher_type=alltoall", f"{_MC}.mtp_num_layers=0",
        f"trainer.max_tokens_per_microbatch={w['max_tokens_per_microbatch']}",
        # optimizer: FP32 masters and moments, FP32 grad reduce, the same offload in every arm
        f"{_MC}.optimizer_config_kwargs.use_precision_aware_optimizer=false",
        f"{_MC}.optimizer_config_kwargs.overlap_cpu_optimizer_d2h_h2d=false",
        f"{_MC}.ddp_config.grad_reduce_in_fp32=true",
        f"trainer.policy.optimizer_config.lr={w['lr']}", f"trainer.policy.optimizer_config.max_grad_norm={w['max_grad_norm']}",
        # workload
        f"trainer.seed={w['seed']}", f"trainer.max_training_steps={steps}", "trainer.eval_interval=-1",
        "trainer.eval_before_train=false", "trainer.ckpt_interval=-1",
        f"trainer.train_batch_size={w['train_batch_size']}", f"trainer.policy_mini_batch_size={w['policy_mini_batch_size']}",
        "trainer.micro_train_batch_size_per_gpu=1", "trainer.micro_forward_batch_size_per_gpu=1",
        f"trainer.max_prompt_length={w['max_prompt_length']}",
        f"trainer.algorithm.policy_loss_type={w['policy_loss_type']}", "trainer.algorithm.use_entropy_loss=true",
        f"generator.n_samples_per_prompt={w['n_samples_per_prompt']}",
        f"generator.sampling_params.max_generate_length={w['max_generate_length']}",
        f"generator.sampling_params.temperature={w['temperature']}", f"generator.sampling_params.top_p={w['top_p']}",
        f"generator.sampling_params.top_k={w['top_k']}", f"generator.sampling_params.min_p={w['min_p']}",
        f"trainer.ckpt_path={run}/checkpoints", f"trainer.log_path={run}/logs", f"trainer.export_path={run}/exports",
    ]
    if adam == "cpu":
        out += [f"{_MC}.optimizer_config_kwargs.optimizer_cpu_offload=true",
                f"{_MC}.optimizer_config_kwargs.optimizer_offload_fraction=1.0"]
    else:
        out += [f"{_MC}.optimizer_config_kwargs.optimizer_cpu_offload=false",
                f"{_MC}.optimizer_config_kwargs.optimizer_offload_fraction=0.0",
                f"{_MC}.optimizer_offload_to_disk.dir={adam_dir}",
                f"{_MC}.optimizer_offload_to_disk.moment_storage_dtype=fp32",
                f"{_MC}.optimizer_offload_to_disk.staging_buffer_mb=64"]
    return out


# Settings a dev lane has not landed yet. A non-final launch may relax one (``--pending``), with the override it uses
# ("~KEY": the arm does not pass KEY) and the lane that removes the need; the gate reports the matching checks as
# PENDING. A final launch refuses all.
#   key: (arms it applies to, lane, what is relaxed, overrides appended for those arms, gate checks it excuses)
PENDING = {
    "isoexec-sp": (("isoexec",), "L1", "IsoExec's V4.1 trainer refuses sequence parallelism",
                   [f"{_TC}.sequence_parallel=false"], ("trainer.sequence_parallel",)),
    "isoexec-mlp-chunks": (("isoexec",), "L1", "IsoExec refuses transformer_config_kwargs.mlp_chunks_for_training",
                           [f"~{_TC}.mlp_chunks_for_training"], ("trainer.mlp_chunks_for_training",)),
    "isoexec-recompute": (("isoexec",), "L1", "IsoExec's V4.1 trainer runs only with full per-layer recompute",
                          ["trainer.gradient_checkpointing=true"],
                          ("trainer.no_recompute_config", "runtime.no_recompute_calls")),
    "native-thd": (NATIVE_ARMS, "L2", "native V4.1 attention refuses packed THD microbatches",
                   ["trainer.remove_microbatch_padding=false"], ("trainer.remove_microbatch_padding", "runtime.thd")),
    "native-fq-gaf": (("native-fq",), "L3", "native fake quant does not work with gradient-accumulation fusion",
                      [f"{_TC}.gradient_accumulation_fusion=false"], ("trainer.gradient_accumulation_fusion",)),
    "native-gaf": (NATIVE_ARMS, "L3", "stock native Megatron's ColumnParallelLinear refuses gradient-accumulation "
                   "fusion without APEX's fused_weight_gradient_mlp_cuda, which the venv lacks",
                   [f"{_TC}.gradient_accumulation_fusion=false"], ("trainer.gradient_accumulation_fusion",)),
}


# The isoexec arm's own settings: the SPEC's behaviour through IsoExec's own mechanism, whose admission refuses
# megatron-core's or SkyRL's switch for it. Every launch of the arm (final ones too) carries them; the diff lists them
# as class a with these reasons, and the gate asserts the behaviour itself in every arm.
#   key: (arm, overrides, reason, gate checks asserting the behaviour)
OWN = {
    "isoexec-wgrad-fusion": (
        "isoexec", [f"{_TC}.gradient_accumulation_fusion=false"],
        "IsoExec's own mechanism, same behaviour: its linears accumulate weight gradients into the FP32 main_grad "
        "themselves (ISOEXEC_WGRAD_FUSION, asserted resolved on in the trainer); megatron-core's kwarg is off because "
        "IsoExec builds no megatron-core linear that reads it and its admission refuses it on",
        ("trainer.gradient_accumulation_fusion",)),
    "isoexec-router-bias": (
        "isoexec", [f"~{_TC}.moe_router_bias_update_rate"],
        "IsoExec's own mechanism, same behaviour: its router bias is a frozen checkpoint tensor that no router "
        "updates (rate 0 in the native arms); its admission refuses the megatron-core kwarg at any value",
        ("trainer.router_bias_frozen", "trainer.router_bias_not_trained")),
    "isoexec-indexer-freeze": (
        "isoexec", [f"{_MC}.freeze_dsa_indexer=false"],
        "IsoExec's own mechanism, same behaviour: IsoExec freezes the indexer by name (its recipe's frozen parts) "
        "and its admission requires SkyRL's hook, which freezes megatron-core's indexer, off",
        ("trainer.indexer_frozen",)),
}


def own_overrides(arm: str) -> list[str]:
    """The overrides an arm carries in place of the SPEC's (OWN), at every launch."""
    return [o for owner, overrides, _, _ in OWN.values() if owner == arm for o in overrides]


def own_patterns() -> list[tuple[str, str]]:
    """(flattened-key pattern, reason) of every OWN override: its config, launch and built TransformerConfig keys."""
    import re

    out = []
    for _, overrides, reason, _ in OWN.values():
        for item in overrides:
            path = item.lstrip("~+").partition("=")[0]
            leaf = path.rsplit(".", 1)[-1]
            out.append((rf"(cfg|launch\.overrides)\.{re.escape(path)}|tc\.{re.escape(leaf)}", reason))
    return out


# Cross-arm differences of resolved values that are allowed, each with its class and written reason. A key is the
# flattened path config_diff builds (cfg.*: the driver's validated SkyRL config; wcfg.* the trainer worker's, matched
# here as cfg.trainer.*; tc.*, ddp.*, opt.*: the built Megatron configs; engine.*, engine_worker.*; env.<process>.*;
# modules.<process>.*; params.*, switches.*; prov.*). Patterns are full-match regexes; ``arms`` limits the pair it
# covers (None: any pair that involves isoexec). Order of the diff: volatile -> pending -> SPECIFIC -> settings the SPEC
# fixes (c, accidental) -> BROAD -> d (unexplained).
#   (pattern, class, reason, arms)
_MCK = r"cfg\.trainer\.policy\.megatron_config"
# Instrumentation every arm carries alike: logging only, no setting or program differs (config_diff lists it).
LOGGING = [
    ("probe", "sitecustomize in every process: resolved configs, built Megatron/vLLM objects, call counters (probe/)"),
    ("rollout dumps", "RUN/rollouts/step_<N>.npz + .jsonl.gz: prompt and response ids, decoded text, finish reason, "
                      "rollout and trainer log-probs per token, reward, advantage; captured on the driver (copies, "
                      "inside the step: capture_s), decoded and written by a thread (write_s); rollouts/timing.jsonl"),
    ("sampler", "a separate process sampling cards and host every 5 s (sampler.jsonl)"),
    ("step metrics", "SkyRL's step-metrics JSONL, rollout audit log and per-engine step files (env SKYRL_*)"),
]
# How each arm realizes a setting the arms share, where the resolved values are equal but the programs differ. The
# diff adds behavior.<name> = the arm's description when the condition holds on its flattened values; a SPECIFIC
# entry classifies the difference.
BEHAVIOR = [
    ("mlp_chunks_for_training",
     lambda v: isinstance(v.get("tc.mlp_chunks_for_training"), int) and v["tc.mlp_chunks_for_training"] > 1,
     {"isoexec": "IsoExec: the MoE forward exchange runs in mlp_chunks_for_training pieces on every EP rank; the router "
                 "and the backward run once per MoE call",
      "native": "megatron-core: the MLP forward and backward both run in mlp_chunks_for_training pieces"}),
]
SPECIFIC = [
    (r"params\.(trainable|total|by_category\.[a-z_]+\.(total|trainable))", "a",
     "IsoExec's parameter layout: it replicates the word embedding and the shared experts over the TP group where "
     "native megatron-core shards them (vocab-parallel embedding, TP-sharded shared experts), so it trains 23% more "
     "parameters per rank (more CPU Adam state, a longer optimizer step: the report gives both per arm); its "
     "frozen release codes are parameters too", None),
    (r"behavior\.mlp_chunks_for_training", "a",
     "the same mlp_chunks_for_training, realized differently: IsoExec chunks the MoE forward exchange (router and "
     "backward once per MoE call), native megatron-core chunks forward and backward", None),
    (rf"{_MCK}\.transformer_config_kwargs\.deterministic_mode|tc\.deterministic_mode", "a",
     "IsoExec's deterministic attention backward (stock Megatron's V4.1 default is off)", None),
    (rf"{_MCK}\.transformer_config_kwargs\.(recompute_(granularity|method|modules|num_layers)"
     r"|disable_parameter_transpose_cache)",
     "b", "inert: gradient_checkpointing=false sets the built recompute fields to None in every arm (the gate asserts "
     "the built config and counts recompute calls); native's transpose-cache option applies to megatron-core's TE "
     "layers, which IsoExec does not build", None),
    *((pattern, "a", reason, None) for pattern, reason in own_patterns()),
    (r"(cfg\.trainer\.extra_runtime_env_vars|env\.[a-z_]+|engine\.parallel_config\.ray_runtime_env\.env_vars)\.SKYRL_DSV41_FAKE_QUANT", "fq",
     "the fake-quant switch (native-fq only)", ("native-bf16", "native-fq")),
    (r"switches\.skyrl_dsv41_(fake_quant|attention_switches)\..*", "fq",
     "the fake-quant switch as the trainer resolved it", ("native-bf16", "native-fq")),
    (r"(cfg\.trainer\.extra_runtime_env_vars|env\.[a-z_]+|engine\.parallel_config\.ray_runtime_env\.env_vars)\.SKYRL_DSV41_FAKE_QUANT", "a",
     "IsoExec's trainer reads the release's codes (no fake quant)", ("isoexec", "native-fq")),
    (r"switches\.skyrl_dsv41_(fake_quant|attention_switches)\..*", "a", "IsoExec's trainer reads the release's codes",
     ("isoexec", "native-fq")),
]
BROAD = [
    (r"cfg\.isoexec(\..*)?|cfg\.trainer\._isoexec.*", "a", "IsoExec's configuration block (None in stock SkyRL)", None),
    (r"(cfg\.trainer\.extra_runtime_env_vars|env\.[a-z_]+|engine\.parallel_config\.ray_runtime_env\.env_vars)\."
     r"(ISOEXEC(_.*)?|VLLM_ISOEXEC_REGISTERED|VLLM_BATCH_INVARIANT|VLLM_ALLREDUCE_USE_SYMM_MEM|VLLM_CUSTOM_ALLREDUCE_ALGO"
     r"|TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES"
     r"|VLLM_PLUGINS|VLLM_USE_V2_MODEL_RUNNER|VLLM_USE_BREAKABLE_CUDAGRAPH|VLLM_USE_AOT_COMPILE|CUBLAS_WORKSPACE_CONFIG"
     r"|CUBLASLT_WORKSPACE_SIZE|TRITON_CACHE_MANAGER|TRITON_CACHE_DIR|CUTE_DSL_CACHE_DIR|DG_JIT_.*|LD_LIBRARY_PATH"
     r"|CUDA_HOME|XDG_CACHE_HOME|HF_HOME|TMPDIR|TORCH_EXTENSIONS_DIR|TORCHINDUCTOR_CACHE_DIR|CUDA_CACHE_PATH"
     r"|FLASHINFER_WORKSPACE_BASE|MAX_JOBS|NCCL_.*|PYTORCH_CUDA_ALLOC_CONF|TORCH_NCCL_.*)",
     "a", "IsoExec's process environment: plugin registration, Model Runner V2, batch invariance (cuBLAS workspace, "
     "fixed NCCL protocol/algorithm/channels, the engine's one-stage custom all-reduce without symmetric memory, the "
     "trainer's symmetric-memory P2P transport), its prebuilt kernel store and seal, and the caches and toolkit it "
     "forwards to its workers from the node environment (the same values every arm's node environment holds)", None),
    (r"env\.engine_core\.TRITON_PTXAS_BLACKWELL_PATH", "a",
     "set by FlashInfer's triton package when native's engine core imports it (IsoExec's engine core does not); the "
     "engine workers, which run the kernels, are compared separately", None),
    (r"env\.[a-z_]+\.(NVTE_FLASH_ATTN|NVTE_UNFUSED_ATTN)", "a",
     "native's Transformer Engine attention backend selection (IsoExec builds no Transformer Engine attention)", None),
    (r"engine\.(cache_config\..*|kv_cache_built\..*|engram_config.*|quant_config.*)", "a",
     "IsoExec's engine program: its KV cache layout (block 32, prefix-cache retention 128, no bounded-replay state "
     "specs; the cache format nvfp4_ds_mla stated explicitly, which native's 'auto' resolves to as its log says), its "
     "own Engram tables (node-shared segments, no vLLM EngramConfig) and its own low-bit recipe (no vLLM quant_config); "
     "the SPEC's engine settings and KV cache bytes are asserted equal by the gate before this rule", None),
    (r"modules\.engine_core\.key\.(skyrl|skyrl_gym)|modules\.[a-z_]+\.key\.fused_weight_gradient_mlp_cuda", "a",
     "imports that are not IsoExec's: SkyRL's vLLM plugins in the engine core (IsoExec registers its own) and the "
     "native trainer's gradient-accumulation-fusion shim module (IsoExec fuses through its own wgrad path)", None),
    (r"modules\.[a-z_]+\.(isoexec|isoexec_count|isoexec_examples(\..*)?|files_per_sys_path_entry\..*"
     r"|files_outside_sys_path.*|key\.isoexec)", "a", "the IsoExec arm loads isoexec (from the pinned checkout)", None),
    (r"engine\.(model_config\..*|additional_config.*|compilation_config\..*|kv_transfer_config.*"
     r"|weight_transfer_config.*|parallel_config\.(worker_cls|worker_extension_cls|.*_backend)"
     r"|scheduler_config\.(async_scheduling|scheduler_cls)|observability_config.*|structured_outputs_config.*"
     r"|instance_id)",
     "a", "IsoExec's engine program: its registered model, Model Runner V2 with breakable CUDA graphs, compile mode, "
     "logprob mode (raw; equal to processed at T=1/top-p 1/top-k -1), its weight receiver (the SPEC's engine settings "
     "are asserted equal before this rule)", None),
    (r"engine_worker\..*", "a", "IsoExec's engine model and runner (Model Runner V2)", None),
    (r"tc\..*", "a", "IsoExec builds its own modules (the grid, SP, recompute, MLP chunks, fusion and router-bias "
     "fields are asserted equal before this rule)", None),
    (r"wcfg\.worker_cls|worker\..*|params\..*|switches\..*|ddp\..*|opt\.(cls|inner|where)", "a",
     "IsoExec's trainer worker, DDP and parameter layout (release codes as frozen buffers with BF16 masters; the "
     "optimizer settings of the SPEC and the trained set are asserted by the gate)", None),
]
# Values that legitimately differ between any two launches (run names, paths, pids, ports, clocks).
VOLATILE = (r".*\.(RAY_.*|.*_PID|.*_PORT|PORT|HOSTNAME|PWD|OLDPWD|SHLVL|_|TERM.*|SSH_.*|WANDB_RUN_ID|WANDB_NAME"
            r"|CUDA_VISIBLE_DEVICES|RANK|LOCAL_RANK|WORLD_SIZE|MASTER_ADDR|MASTER_PORT|LOCAL_WORLD_SIZE"
            r"|GROUP_RANK|ROLE_RANK|NODE_RANK|VLLM_DP_.*|INVOCATION_ID|JOURNAL_STREAM|DISPLAY"
            r"|VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME|VLLM_RAY_BUNDLE_INDICES|SKYRL_LOG_FILE)"
            r"|engine\.instance_id|engine\.parallel_config\.assigned_physical_gpu_ids"
            r"|(cfg\.trainer|launch\.overrides\.trainer)\.(run_name|ckpt_path|log_path|export_path|project_name|logger)|wcfg\.(run_name|ckpt_path|log_path"
            r"|export_path|project_name|logger)|.*\.wandb.*|.*WANDB_.*|.*session.*|.*V41_3ARM_.*|.*SKYRL_(STEP_METRICS_JSONL"
            r"|ROLLOUT_AUDIT_LOG|VLLM_STEPS_DIR|FROZEN_OFFLOAD_DIR)"
            r"|((cfg|launch\.overrides)\.trainer|wcfg)\.policy\.megatron_config\.optimizer_offload_to_disk\.dir"
            r"|.*\.(ISOEXEC_LOAD_TIMERS_DIR|ISOEXEC_RUN_RECEIPTS)|.*\.(pid|ppid|t|cmdline|cwd)")


# Relaxations a lane has landed: (repository, commit). A checkout containing the commit satisfies the setting, and a
# launch from it may no longer relax it.
LANDED = {
    "native-thd": ("skyrl", "09340ef9", "Run DeepSeek-V4.1 attention on packed (THD) microbatches"),
    "native-gaf": ("skyrl", "51beca54", "Run gradient-accumulation fusion without apex"),
    "native-fq-gaf": ("skyrl", "51beca54", "Run gradient-accumulation fusion without apex (fake quant trains through it)"),
    "isoexec-sp": ("isoexec", "fb545c7b", "V4.1 trainer: sequence parallelism at TP > 1 with EP > 1"),
    "isoexec-mlp-chunks": ("isoexec", "8ef3e883", "V4.1 trainer: mlp_chunks_for_training"),
}


def landed(name: str, isoexec_root: str, skyrl_src: str) -> str | None:
    """The landing commit of a pending setting if the checkout contains it, else None."""
    import subprocess

    if name not in LANDED:
        return None
    repo, commit, _ = LANDED[name]
    path = isoexec_root if repo == "isoexec" else skyrl_src
    ok = subprocess.run(["git", "-C", path, "merge-base", "--is-ancestor", commit, "HEAD"],
                        capture_output=True).returncode == 0
    return commit if ok else None


def compose(base: list[str], extra: list[str]) -> tuple[list[str], set[str]]:
    """``base`` with ``extra`` applied: "~KEY" drops base's KEY (SkyRL's CLI cannot delete a key, and IsoExec refuses
    some transformer_config_kwargs keys at any value); any other item replaces base's value of its key. Returns the
    overrides (each key once) and the dropped keys."""
    dropped = {o[1:].partition("=")[0] for o in extra if o.startswith("~")}
    added = [o for o in extra if not o.startswith("~")]
    replaced = {o.lstrip("+").partition("=")[0] for o in added}
    return [o for o in base if o.lstrip("+").partition("=")[0] not in dropped | replaced] + added, dropped


def arm_overrides(arm: str, pending: list[str]) -> list[str]:
    """The relaxations of the pending settings this arm is launched with (non-final launches only)."""
    out = []
    for key in pending:
        arms, _lane, _what, overrides, _checks = PENDING[key]
        if arm in arms:
            out += overrides
    return out


def main(argv=None) -> int:
    """``spec.py launch ...``: write RUN/launch.json and print the SkyRL overrides of one arm, one per line."""
    import argparse
    import json
    import os
    import secrets
    import sys
    import time
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("launch",))
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--adam", default="cpu", choices=ADAM)
    ap.add_argument("--adam-dir", default="")
    ap.add_argument("--pending", default="")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--isoexec-root", required=True)
    ap.add_argument("--skyrl-src", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--venv-site", required=True)
    ap.add_argument("--verify-sync", action="store_true")
    a = ap.parse_args(argv)
    pending = [k for k in a.pending.split(",") if k]
    unknown = [k for k in pending if k not in PENDING]
    if unknown:
        print(f"unknown pending settings {unknown}; known: {sorted(PENDING)}", file=sys.stderr)
        return 2
    if a.final and pending:
        print(f"a final launch relaxes nothing (asked to relax {pending})", file=sys.stderr)
        return 2
    done = {k: landed(k, a.isoexec_root, a.skyrl_src) for k in PENDING}
    if any(done[k] for k in pending):
        print(f"landed, no longer relaxable: {', '.join(f'{k} ({done[k]})' for k in pending if done[k])}",
              file=sys.stderr)
        return 2
    print("pending settings of " + a.arm + ": " + ", ".join(
        f"{k} {'satisfied (' + done[k] + ')' if done[k] else 'RELAXED' if k in pending else 'enforced'}"
        for k, v in PENDING.items() if a.arm in v[0]), file=sys.stderr)
    if a.final and a.verify_sync:
        print("a final launch does not run the full-distribution weight-sync verification", file=sys.stderr)
        return 2
    ckpt, manifest = os.environ.get("CKPT", ""), os.environ.get("CKPT_MANIFEST", "")
    if a.final and (os.path.realpath(ckpt) != os.path.realpath(CHECKPOINT) or manifest != CHECKPOINT_MANIFEST):
        print(f"a final launch trains {CHECKPOINT} (manifest {CHECKPOINT_MANIFEST[:8]}), got {ckpt} ({manifest[:8]})",
              file=sys.stderr)
        return 2
    if a.final and a.steps != STEPS:
        print(f"a final launch runs {STEPS} updates", file=sys.stderr)
        return 2
    overrides, dropped = compose(launch_overrides(a.steps, a.adam, a.adam_dir, a.run),
                                 own_overrides(a.arm) + arm_overrides(a.arm, pending))
    launch = dict(arm=a.arm, steps=a.steps, adam=a.adam, adam_dir=a.adam_dir, final=a.final, pending=pending,
                  relaxed={k: PENDING[k][2] for k in pending if a.arm in PENDING[k][0]},
                  own={k: v[2] for k, v in OWN.items() if v[0] == a.arm},
                  overrides=overrides, dropped=sorted(dropped), engines=ENGINE["engines"], engine_tp=ENGINE["tp"], verify_sync=a.verify_sync,
                  gpu_memory_utilization=ENGINE["gpu_memory_utilization"], cards=list(CARDS),
                  checkpoint=os.path.realpath(ckpt) if ckpt else None, checkpoint_manifest=manifest or None,
                  landed={k: v for k, v in done.items() if v and a.arm in PENDING[k][0]},
                  isoexec_root=os.path.realpath(a.isoexec_root), skyrl_src=os.path.realpath(a.skyrl_src),
                  python=os.path.realpath(a.python), venv_site=os.path.realpath(a.venv_site),
                  run_id=f"{time.strftime('%Y%m%dT%H%M%S')}-{a.arm}-{secrets.token_hex(4)}")
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / "launch.json").write_text(json.dumps(launch, indent=1) + "\n")
    print("\n".join(overrides))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
