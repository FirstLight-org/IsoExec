"""Run colocated SkyRL GLM-5.3-Flash GRPO (the four-layer slice or the full model) with IsoExec.

    python examples/run_glm53_flash_gsm8k.py --checkpoint CKPT --data DATA --deployment DEPLOY.json --gpus N [key=value ...]

The deployment file (``isoexec/models/glm5_3_flash/deploy/*.json``) is the run's declaration. Its ``trainer``
placement sets Megatron's degrees (TP, EP, ETP, sequence parallel; DP follows from the ranks), its ``engine``
placement sets vLLM's (engine count, TP, EP, DP) -- the two are independent -- and both sides read the same file
(``ISOEXEC_GLM53_DEPLOYMENT``) for the shared part that enters the program identity (projection binding, latent
cache, policy inputs). ``--gpus``: GPUs per node given to the run; it must be the declaration's ``gpus_per_node``.
Use the IsoExec-enabled SkyRL environment (``environments/default.toml``) on every node; the checkpoint and the GSM8K
Parquet files must be visible to every worker. ``--validate-only`` checks the configuration without connecting to Ray
and prints the resolved placements and the identity digest. Extra ``key=value`` arguments go to SkyRL.

With piecewise_graphs, the launcher uses FULL_AND_PIECEWISE. Otherwise the declaration's ``cuda_graphs`` switch selects the engine's ``cudagraph_mode``: ``FULL_DECODE_ONLY``
(the native recipe's mode: uniform one-token decode batches replay captured graphs, prefill and mixed steps run
eagerly) or ``NONE``.
"""
import argparse
import json
import os
from pathlib import Path
import sys


def native_vllm_plugins():
    """The vLLM plugins a stock SkyRL install loads: every installed one (of every ``vllm.*`` entry-point group, which
    ``VLLM_PLUGINS`` filters alike) except IsoExec's."""
    from importlib.metadata import entry_points

    found = entry_points()
    names = sorted({e.name for group in found.groups if group.startswith("vllm.") for e in found.select(group=group)
                    if e.value.split(":")[0].split(".")[0] != "isoexec"})
    # An empty VLLM_PLUGINS loads nothing (vLLM splits it into one empty name), which is still not stock SkyRL.
    return ",".join(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--native", action="store_true", help="Run stock SkyRL on the official BF16 checkpoint")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--gpus", type=int, required=True, help="GPUs per node given to this run")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--record-config", type=Path, metavar="PATH",
                        help="write the validated SkyRL configuration (JSON) before launching or exiting")
    parser.add_argument("overrides", metavar="key=value", nargs="*")
    args = parser.parse_args()
    model = str(args.checkpoint.resolve())
    data = args.data.resolve()
    deployment_path = str(args.deployment.resolve())
    os.environ["ISOEXEC_GLM53_DEPLOYMENT"] = deployment_path

    from isoexec.models.glm5_3_flash import config as gcfg

    deployment = gcfg.Deployment.load(deployment_path)
    source_config = (args.checkpoint / "config.json").read_bytes()
    raw_config = json.loads(source_config)
    if "Glm5NextForConditionalGeneration" not in raw_config.get("architectures", []):
        parser.error("this launcher supports GLM-5.3-Flash (Glm5NextForConditionalGeneration)")
    geometry = gcfg.geometry(raw_config)
    if args.native or not geometry.checkpoint_fp8:
        from hashlib import sha256

        if raw_config.get("quantization_config") or raw_config["text_config"].get("dtype") != "bfloat16":
            parser.error("expected BF16 weights for this deployment")
        index = (args.checkpoint / "model.safetensors.index.json").read_bytes()
        if len(geometry.layers) == 45:
            # The published BF16 index pins the shard layout and identifies the exact release.
            if sha256(index).hexdigest() != "e6007bd58fb7e07f9fe69544257ee2713f252ef5855bbf685b48c991d524ef0f":
                parser.error("expected the zai-org/GLM-5.3-Flash-BF16 release index at f9fed3b")
        else:
            names = json.loads(index)["weight_map"]
            if not names or any(key.endswith("_scale_inv") for key in names):
                parser.error("expected a BF16 slice with its own weight index")
    if any(not (data / filename).is_file() for filename in ("train.parquet", "validation.parquet")):
        parser.error("GSM8K requires both train.parquet and validation.parquet")
    if args.native:
        gcfg.admit_engine(geometry, deployment)
        gcfg.admit_trainer(geometry, deployment)
    else:
        gcfg.admit(geometry, deployment)
    engine, trainer = deployment.engine, deployment.trainer
    if args.gpus != deployment.gpus_per_node:
        raise SystemExit(f"deployment {deployment.name!r} declares {deployment.gpus_per_node} GPUs per node "
                         f"(engine: {engine.count} x tp {engine.tp}; trainer: tp {trainer.tp} x dp {trainer.dp}); "
                         f"this run was given {args.gpus}")
    program = "stock SkyRL/vLLM BF16" if args.native else f"IsoExec schedule {gcfg.program_identity(geometry, deployment)['digest']}"
    cudagraph_mode = "FULL_DECODE_ONLY" if deployment.cuda_graphs else "NONE"
    compilation = {"mode": 0, "cudagraph_mode": cudagraph_mode}
    if deployment.piecewise_graphs:
        if not deployment.cuda_graphs:
            raise SystemExit("piecewise_graphs requires cuda_graphs")
        cudagraph_mode = "FULL_AND_PIECEWISE"
        budget = deployment.max_num_batched_tokens
        sizes = {1 << i for i in range(budget.bit_length())}
        sizes.add(budget)
        compilation.update(cudagraph_mode=cudagraph_mode, cudagraph_capture_sizes=sorted(sizes))
        os.environ.update(VLLM_USE_V2_MODEL_RUNNER="1", VLLM_USE_BREAKABLE_CUDAGRAPH="1")
    if args.native:
        # Stock vLLM: its default torch.compile (VLLM_COMPILE) with the same FULL_AND_PIECEWISE graphs and capture
        # sizes, its default model runner and compile caching. IsoExec's engines run mode 0 (its registration forces
        # it: its own compiled program) on the breakable piecewise graphs of Model Runner V2.
        compilation.pop("mode", None)
        for name in ("VLLM_USE_V2_MODEL_RUNNER", "VLLM_USE_BREAKABLE_CUDAGRAPH", "VLLM_USE_AOT_COMPILE"):
            os.environ.pop(name, None)
    print(f"[GLM-5.3-Flash] deployment {deployment.name}: {deployment.nodes} x {deployment.gpus_per_node} GPUs; engine "
          f"{engine.count} x (tp {engine.tp}, ep {engine.ep}, dp {engine.dp}); trainer tp {trainer.tp}, ep {trainer.ep}, "
          f"etp {trainer.etp}, dp {trainer.dp}, sp {trainer.tp > 1 if args.native else trainer.sequence_parallel}; engine cudagraph_mode {cudagraph_mode}; "
          f"{program}", flush=True)
    freeze = os.environ.get("ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS", "0")
    # the run's audit states its trained set (a one-card run of the extended slice freezes the routed
    # experts -- three MoE layers with trained experts do not fit one card -- and must say so)
    if args.native:
        print("[GLM-5.3-Flash] stock SkyRL and vLLM, BF16 checkpoint", flush=True)
    else:
        projection_audit = ("engines hold FP8 operands only" if geometry.checkpoint_fp8
                            else "engine and trainer load published BF16 weights directly")
        print("[GLM-5.3-Flash AUDIT] trained set: " + ("ROUTED EXPERTS FROZEN (ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS=1: the router, "
          "the shared experts and every other tensor are trained; mlp.experts.* are not)" if freeze == "1"
          else "routed experts trained (the recipe's set)") + "; " + projection_audit, flush=True)
    worker_env = {"ISOEXEC_GLM53_DEPLOYMENT": deployment_path, "ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS": freeze}
    for name in ("ISOEXEC_GLM53_GROUPED_BF16", "ISOEXEC_GLM53_EP_OVERLAP", "ISOEXEC_GLM53_PROFILE", "ISOEXEC_GLM53_OPERAND_DIGEST", "ISOEXEC_PREBUILT_DIR", "ISOEXEC_PREBUILT_ONLY",
                 "ISOEXEC_DG_JIT_SEAL", "ISOEXEC_LOAD_TIMERS_DIR", "ISOEXEC_RUN_RECEIPTS",
                 "GLM_VLLM_EVENTS", "OMP_NUM_THREADS", "SKYRL_FROZEN_OFFLOAD_DIR", "SKYRL_ROLLOUT_AUDIT_LOG",
                 "SKYRL_STEP_METRICS_JSONL", "WANDB_ENTITY", "WANDB_RUN_GROUP", "WANDB_DIR", "WANDB_MODE",
                 "SKYRL_OPTIMIZER_OFFLOAD_TO_DISK_CHUNK_NUMEL", "CUDA_DEVICE_MAX_CONNECTIONS",
                 "NVTE_TENSOR_HANDLE_POOL_SIZE_MB", "FLA_TILELANG", "SKYRL_WORKER_NCCL_TIMEOUT_IN_S",
                 "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VLLM_USE_V2_MODEL_RUNNER", "VLLM_USE_BREAKABLE_CUDAGRAPH",
                 "VLLM_USE_AOT_COMPILE"):
        if name in os.environ:
            worker_env[name] = os.environ[name]
    config = {
        "data.train_data": [str(data / "train.parquet")],
        "data.val_data": [str(data / "validation.parquet")],
        "isoexec": {"model_package": "isoexec.models.glm5_3_flash"},
        "trainer.strategy": "megatron",
        "trainer.bf16": True,
        "trainer.policy.model.path": model,
        "trainer.ref.model.path": model,
        "trainer.placement.colocate_all": True,
        "trainer.placement.policy_num_nodes": deployment.nodes,
        "trainer.placement.policy_num_gpus_per_node": args.gpus,
        "trainer.policy.megatron_config.tensor_model_parallel_size": trainer.tp,
        "trainer.policy.megatron_config.pipeline_model_parallel_size": 1,
        "trainer.policy.megatron_config.expert_model_parallel_size": trainer.ep,
        "trainer.policy.megatron_config.expert_tensor_parallel_size": trainer.etp,
        "trainer.policy.megatron_config.moe_enable_routing_replay": False,
        "trainer.policy.megatron_config.transformer_config_kwargs.sequence_parallel": trainer.sequence_parallel,
        "trainer.policy.megatron_config.transformer_config_kwargs.deterministic_mode": True,
        "trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_cpu_offload": True,
        "trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_offload_fraction": 1.0,
        "trainer.policy.megatron_config.optimizer_config_kwargs.overlap_cpu_optimizer_d2h_h2d": False,
        "trainer.policy.megatron_config.optimizer_config_kwargs.use_precision_aware_optimizer": False,
        "trainer.policy.megatron_config.ddp_config.grad_reduce_in_fp32": False,
        "trainer.policy.optimizer_config.lr": 1e-6,
        "trainer.policy.optimizer_config.max_grad_norm": 1.0,
        "trainer.gradient_checkpointing": False,
        "trainer.remove_microbatch_padding": True,
        "trainer.fused_lm_head_logprob": False,
        "trainer.mtp.enabled": False,
        "trainer.algorithm.advantage_estimator": "grpo",
        "trainer.algorithm.loss_reduction": "sequence_mean",
        "trainer.algorithm.use_kl_loss": False,
        "trainer.train_batch_size": 64,
        "trainer.policy_mini_batch_size": 64,
        "trainer.micro_train_batch_size_per_gpu": 1,
        "trainer.micro_forward_batch_size_per_gpu": 4,
        "trainer.max_training_steps": 10,
        "trainer.max_prompt_length": 512,
        "trainer.eval_before_train": False,
        "trainer.eval_interval": 10,
        "trainer.ckpt_interval": -1,
        "trainer.resume_mode": None,
        "trainer.logger": "console",
        "trainer.extra_runtime_env_vars": worker_env,
        "generator.inference_engine.backend": "vllm",
        "generator.inference_engine.run_engines_locally": True,
        "generator.inference_engine.distributed_executor_backend": "ray",
        "generator.inference_engine.num_engines": engine.count,
        "generator.inference_engine.tensor_parallel_size": engine.tp,
        "generator.inference_engine.pipeline_parallel_size": 1,
        "generator.inference_engine.data_parallel_size": engine.dp,
        # SkyRL sizes a DP expert group from TP x DP; at DP1 vLLM enables TP-local EP below.
        "generator.inference_engine.expert_parallel_size": engine.ep if engine.dp > 1 else 1,
        "generator.inference_engine.gpu_memory_utilization": 0.6,
        "generator.inference_engine.weight_sync_backend": "nccl",
        "generator.inference_engine.enable_prefix_caching": deployment.prefix_caching,
        "generator.inference_engine.enforce_eager": not deployment.cuda_graphs,
        "generator.inference_engine.max_num_batched_tokens": deployment.max_num_batched_tokens,
        "generator.inference_engine.engine_init_kwargs": {
            "max_model_len": 2048, "max_num_seqs": deployment.max_num_seqs,     # the declaration's seats
            "enable_expert_parallel": engine.ep > 1, "enable_chunked_prefill": deployment.chunked_prefill,
            "compilation_config": compilation,
        },
        "generator.batched": True,
        "generator.max_turns": 1,
        "generator.n_samples_per_prompt": 8,
        "generator.sampling_params.max_generate_length": 1024,
        "environment.env_class": "gsm8k",
    }
    if args.native:
        native_settings = {
            "mtp_num_layers": 0, "moe_grouped_gemm": True, "moe_token_dispatcher_type": "alltoall",
            "moe_router_score_function": "sigmoid", "moe_router_load_balancing_type": "none",
            # IsoExec accumulates weight gradients into the fp32 main_grad in the wgrad GEMM (ISOEXEC_WGRAD_FUSION,
            # on by default); stock Megatron does the same with gradient accumulation fusion.
            "transformer_config_kwargs.gradient_accumulation_fusion": True,
            "transformer_config_kwargs.moe_permute_fusion": True,
            # Determinism is IsoExec's contract (its cost belongs to IsoExec); the stock baseline runs without it.
            "transformer_config_kwargs.deterministic_mode": False,
            # IsoExec trains no indexer (upstream's no-grad selector); stock trains the same set.
            "freeze_dsa_indexer": True,
            "transformer_config_kwargs.recompute_granularity": None,
            "transformer_config_kwargs.recompute_method": None,
            "transformer_config_kwargs.recompute_num_layers": None,
            # The stock MoELayer.forward requires sequence parallelism with attention TP > 1.
            "transformer_config_kwargs.sequence_parallel": trainer.tp > 1,
        }
        config.update({"trainer.policy.megatron_config." + k: v for k, v in native_settings.items()})
        del config["isoexec"]
        config["trainer.extra_runtime_env_vars"] = {k: v for k, v in worker_env.items() if not k.startswith("ISOEXEC_")}
        # Stock SkyRL: no IsoExec variable in this process or what it starts, and vLLM loads every installed general
        # plugin except IsoExec's, so the native engines never import isoexec (its import alone would honor an
        # ISOEXEC_PREBUILT_DIR from the Ray daemons and move their Triton and DeepGEMM caches).
        for name in [name for name in os.environ if name.startswith("ISOEXEC_")]:
            del os.environ[name]
        plugins = native_vllm_plugins()
        os.environ["VLLM_PLUGINS"] = plugins
        config["trainer.extra_runtime_env_vars"]["VLLM_PLUGINS"] = plugins
        # A colocated Ray service may have been started by a previous IsoExec job.
        os.environ["VLLM_ISOEXEC_REGISTERED"] = "0"
        config["trainer.extra_runtime_env_vars"]["VLLM_ISOEXEC_REGISTERED"] = "0"
        config["trainer.policy.language_model_only"] = True
        config["generator.inference_engine.language_model_only"] = True
        config["generator.inference_engine.engine_init_kwargs"].update(kv_cache_dtype="bfloat16", prefix_match_unit=64)
    overrides = [f"{key}={json.dumps(value, separators=(',', ':'))}" for key, value in config.items()]
    overrides.extend(args.overrides)
    os.environ.setdefault("NVTE_TENSOR_HANDLE_POOL_SIZE_MB", "512")
    if args.validate_only or args.record_config:
        from dataclasses import asdict

        from skyrl.train.config import SkyRLTrainConfig
        from skyrl.train.utils import validate_cfg

        cfg = SkyRLTrainConfig.from_cli_overrides(overrides)
        validate_cfg(cfg)
        if args.record_config:
            args.record_config.write_text(json.dumps(asdict(cfg), indent=1, sort_keys=True, default=str) + "\n")
        print("SkyRL configuration validated", flush=True)
        if args.validate_only:
            return
    os.environ.setdefault("RAY_ADDRESS", "auto")
    os.execv(sys.executable, [sys.executable, "-m", "skyrl.train.entrypoints.main_base", *overrides])


if __name__ == "__main__":
    main()
