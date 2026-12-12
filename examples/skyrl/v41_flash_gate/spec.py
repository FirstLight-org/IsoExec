"""Arms and cross-arm difference tables of the V4.1 run gate (gate.py, config_diff.py).

Arms: native-bf16 (stock SkyRL), native-fq (native-bf16 with fake quant at the engine's quantization points), isoexec;
run_v41_flash.sh's V41_NATIVE_PRECISION picks the native one.
"""
from __future__ import annotations

import re

ARMS = ("native-bf16", "isoexec", "native-fq")
NATIVE_ARMS = ("native-bf16", "native-fq")
FAKE_QUANT_ENV = "SKYRL_DSV41_FAKE_QUANT"
FAKE_QUANT_VALUE = "vllm_sm100"

_MC = "trainer.policy.megatron_config"
_TC = f"{_MC}.transformer_config_kwargs"

# Shared behaviour the isoexec arm gets through its own mechanism (its admission refuses the native switch): class a.
#   name: (resolved config key, reason)
OWN = {
    "isoexec-wgrad-fusion": (
        f"{_TC}.gradient_accumulation_fusion",
        "IsoExec's own mechanism, same behaviour: its linears accumulate weight gradients into the FP32 main_grad "
        "themselves (ISOEXEC_WGRAD_FUSION, asserted resolved on in the trainer); megatron-core's kwarg is off because "
        "IsoExec builds no megatron-core linear that reads it and its admission refuses it on"),
    "isoexec-router-bias": (
        f"{_TC}.moe_router_bias_update_rate",
        "IsoExec's own mechanism, same behaviour: its router bias is a frozen checkpoint tensor that no router "
        "updates (rate 0 in the native arms); its admission refuses the megatron-core kwarg at any value"),
    "isoexec-indexer-freeze": (
        f"{_MC}.freeze_dsa_indexer",
        "IsoExec's own mechanism, same behaviour: IsoExec freezes the indexer by name (its recipe's frozen parts) "
        "and its admission requires SkyRL's hook, which freezes megatron-core's indexer, off"),
}


def own_patterns() -> list[tuple[str, str]]:
    """(flattened-key pattern, reason) of every OWN setting."""
    out = []
    for path, reason in OWN.values():
        leaf = path.rsplit(".", 1)[-1]
        out.append((rf"(cfg|launch\.overrides)\.{re.escape(path)}|tc\.{re.escape(leaf)}", reason))
    return out


# Logging-only instrumentation, identical in every arm.
LOGGING = [
    ("probe", "sitecustomize in every process: resolved configs, built Megatron/vLLM objects, call counters (probe/)"),
    ("rollout dumps", "RUN/rollouts/step_<N>.npz + .jsonl.gz: prompt and response ids, decoded text, finish reason, "
                      "rollout and trainer log-probs per token, reward, advantage; captured on the driver (copies, "
                      "inside the step: capture_s), decoded and written by a thread (write_s); rollouts/timing.jsonl"),
    ("node watcher", "v41_flash_run_record.py watch: every node's memory and the arm's processes every 5 s "
                     "(RUN/memory, RUN/nodes)"),
    ("step metrics", "SkyRL's step-metrics JSONL, rollout audit log and per-engine step files (env SKYRL_*)"),
]
# Shared settings with equal resolved values but different programs: config_diff adds behavior.<name> when they hold.
BEHAVIOR = [
    ("mlp_chunks_for_training",
     lambda v: isinstance(v.get("tc.mlp_chunks_for_training"), int) and v["tc.mlp_chunks_for_training"] > 1,
     {"isoexec": "IsoExec: the MoE forward exchange runs in mlp_chunks_for_training pieces on every EP rank; the router "
                 "and the backward run once per MoE call",
      "native": "megatron-core: the MLP forward and backward both run in mlp_chunks_for_training pieces"}),
]
# Allowed cross-arm differences, full-match patterns on config_diff's flattened keys (wcfg.* matched as cfg.trainer.*).
#   (pattern, class, reason, arms); arms None: any pair involving isoexec
_MCK = r"cfg\.trainer\.policy\.megatron_config"
SPECIFIC = [
    (r"params\.(trainable|total|by_category\.[a-z_]+\.(total|trainable))", "a",
     "IsoExec's parameter layout: it replicates the word embedding and the shared experts over the TP group where "
     "native megatron-core shards them (vocab-parallel embedding, TP-sharded shared experts), so it trains 23% more "
     "parameters per rank (more Adam state, a longer optimizer step: the report gives both per arm); its "
     "frozen release codes are parameters too", None),
    (r"behavior\.mlp_chunks_for_training", "a",
     "the same mlp_chunks_for_training, realized differently: IsoExec chunks the MoE forward exchange (router and "
     "backward once per MoE call), native megatron-core chunks forward and backward", None),
    (rf"{_MCK}\.transformer_config_kwargs\.deterministic_mode|tc\.deterministic_mode", "a",
     "IsoExec's deterministic attention backward (stock Megatron's V4.1 default is off)", None),
    *((pattern, "a", reason, None) for pattern, reason in own_patterns()),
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
     "the declaration's engine settings and KV cache bytes are asserted equal by the gate before this rule", None),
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
     "logprob mode (raw; equal to processed at T=1/top-p 1/top-k -1), its weight receiver (the declaration's engine settings "
     "are asserted equal before this rule)", None),
    (r"engine_worker\..*", "a", "IsoExec's engine model and runner (Model Runner V2)", None),
    (r"tc\..*", "a", "IsoExec builds its own modules (the grid, SP, recompute, MLP chunks, fusion and router-bias "
     "fields are asserted equal before this rule)", None),
    (r"wcfg\.worker_cls|worker\..*|params\..*|switches\..*|ddp\..*|opt\.(cls|inner|where)", "a",
     "IsoExec's trainer worker, DDP and parameter layout (release codes as frozen buffers with BF16 masters; the "
     "launch's optimizer settings and the trained set are asserted by the gate)", None),
]
# Keys that differ between any two launches (run names, paths, pids, ports, clocks).
VOLATILE = (r".*\.(RAY_.*|.*_PID|.*_PORT|PORT|HOSTNAME|PWD|OLDPWD|SHLVL|_|TERM.*|SSH_.*|WANDB_RUN_ID|WANDB_NAME"
            r"|CUDA_VISIBLE_DEVICES|RANK|LOCAL_RANK|WORLD_SIZE|MASTER_ADDR|MASTER_PORT|LOCAL_WORLD_SIZE"
            r"|GROUP_RANK|ROLE_RANK|NODE_RANK|VLLM_DP_.*|INVOCATION_ID|JOURNAL_STREAM|DISPLAY"
            r"|VLLM_OBJECT_STORAGE_SHM_BUFFER_NAME|VLLM_RAY_BUNDLE_INDICES|SKYRL_LOG_FILE)"
            r"|engine\.instance_id|engine\.parallel_config\.assigned_physical_gpu_ids"
            r"|(cfg\.trainer|launch\.overrides\.trainer)\.(run_name|ckpt_path|log_path|export_path|project_name|logger)|wcfg\.(run_name|ckpt_path|log_path"
            r"|export_path|project_name|logger)|.*\.wandb.*|.*WANDB_.*|.*session.*"
            r"|.*V41_(3ARM_)?(PROBE_DIR|RUN_ID|LAUNCHER_PID)|.*SKYRL_(STEP_METRICS_JSONL"
            r"|ROLLOUT_AUDIT_LOG|VLLM_STEPS_DIR|FROZEN_OFFLOAD_DIR)"
            r"|((cfg|launch\.overrides)\.trainer|wcfg)\.policy\.megatron_config\.optimizer_offload_to_disk\.dir"
            r"|.*\.(ISOEXEC_LOAD_TIMERS_DIR|ISOEXEC_RUN_RECEIPTS)|.*\.(pid|ppid|t|cmdline|cwd)")
