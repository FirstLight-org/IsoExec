"""Run colocated SkyRL V4.1 Flash GRPO on an existing eight-node Ray cluster.

Use the IsoExec-enabled SkyRL environment on every node. Checkpoint and GSM8K
paths must be visible to every worker. Pass --validate-only to check the
configuration before connecting to Ray. Extra key=value arguments go to SkyRL.
--native runs stock SkyRL on the same checkpoint: Megatron through megatron-bridge
(which decodes the release's FP8/FP4 codes to BF16) and vLLM's own V4.1 model.
"""
import argparse
import json
import os
from pathlib import Path
import sys

# Worker environment the run's processes carry to every Ray worker (when set on the driver).
WORKER_ENV = ("ISOEXEC_DS_FREEZE_ROUTED_EXPERTS", "ISOEXEC_HOST_BUFFERS", "ISOEXEC_PREBUILT_DIR", "ISOEXEC_PREBUILT_ONLY", "ISOEXEC_DG_JIT_SEAL",
              "ISOEXEC_LOAD_TIMERS_DIR", "ISOEXEC_RUN_RECEIPTS", "SKYRL_FROZEN_OFFLOAD_DIR", "SKYRL_ROLLOUT_AUDIT_LOG",
              "SKYRL_STEP_METRICS_JSONL", "SKYRL_VLLM_STEPS_DIR", "SKYRL_OPTIMIZER_OFFLOAD_TO_DISK_CHUNK_NUMEL",
              "SKYRL_WORKER_NCCL_TIMEOUT_IN_S", "SKYRL_DSV41_FAKE_QUANT",
              "SKYRL_DSV41_ENGRAM_TABLE_DEVICE", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "CUDA_DEVICE_MAX_CONNECTIONS", "NVTE_TENSOR_HANDLE_POOL_SIZE_MB", "VLLM_ALLOW_INSECURE_SERIALIZATION",
              "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "WANDB_ENTITY", "WANDB_RUN_GROUP", "WANDB_DIR", "WANDB_MODE",
              # the three-arm probe (examples/skyrl/v41_3arm/probe): where every worker records what it built, and
              # the run id by which the gate, the node watchers and the contamination sampler know the arm's processes
              "V41_3ARM_PROBE_DIR", "V41_3ARM_RUN_ID")


def native_vllm_plugins():
    """The vLLM plugins a stock SkyRL install loads: every installed one except IsoExec's."""
    from importlib.metadata import entry_points

    found = entry_points()
    names = sorted({e.name for group in found.groups if group.startswith("vllm.") for e in found.select(group=group)
                    if e.value.split(":")[0].split(".")[0] != "isoexec"})
    return ",".join(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--native", action="store_true", help="stock SkyRL (Megatron + vLLM) on the same checkpoint")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--record-config", type=Path, metavar="PATH",
                        help="write the validated SkyRL configuration (JSON) before launching or exiting")
    parser.add_argument("overrides", metavar="key=value", nargs="*")
    args = parser.parse_args()
    model = str(args.checkpoint.resolve())
    data = args.data.resolve()
    config = {
        "data.train_data": [str(data / "train.parquet")],
        "data.val_data": [str(data / "validation.parquet")],
        "isoexec": {"model_package": "isoexec.models.deepseek_v4_1_flash"},
        "trainer.strategy": "megatron",
        "trainer.bf16": True,
        "trainer.policy.model.path": model,
        "trainer.ref.model.path": model,
        "trainer.placement.colocate_all": True,
        "trainer.placement.policy_num_nodes": 8,
        "trainer.placement.policy_num_gpus_per_node": 8,
        "trainer.policy.megatron_config.tensor_model_parallel_size": 1,
        "trainer.policy.megatron_config.pipeline_model_parallel_size": 1,
        "trainer.policy.megatron_config.expert_model_parallel_size": 64,
        "trainer.policy.megatron_config.expert_tensor_parallel_size": 1,
        "trainer.policy.megatron_config.moe_enable_routing_replay": False,
        "trainer.policy.megatron_config.transformer_config_kwargs.sequence_parallel": False,
        "trainer.policy.megatron_config.transformer_config_kwargs.deterministic_mode": True,
        "trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_cpu_offload": True,
        "trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_offload_fraction": 1.0,
        "trainer.policy.megatron_config.optimizer_config_kwargs.overlap_cpu_optimizer_d2h_h2d": False,
        "trainer.policy.megatron_config.optimizer_config_kwargs.use_precision_aware_optimizer": False,
        # FP32 main grads and no overlapped DP reduction: the EP-replicated router and shared-expert gradients
        # accumulate over the step's microbatches and are summed over the EP group once per step (ep_step_sum);
        # the trainer refuses EP > 1 without them.
        "trainer.policy.megatron_config.ddp_config.grad_reduce_in_fp32": True,
        "trainer.policy.megatron_config.ddp_config.overlap_grad_reduce": False,
        # Both arms: release the allocator's cached blocks after each pass. At 3x8 TP4 the trainer peaks near the
        # card's capacity, and NCCL's own buffers (cudaMalloc, outside the caching allocator) failed with "unhandled
        # cuda error" while PyTorch held cached-but-free blocks (native BF16, reduced scale, step 1). SkyRL's default
        # skips the empties under expandable segments.
        "trainer.policy.megatron_config.empty_cuda_cache": True,
        "trainer.policy.optimizer_config.lr": 1e-6,
        "trainer.policy.optimizer_config.max_grad_norm": 1.0,
        "trainer.gradient_checkpointing": True,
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
        "generator.inference_engine.backend": "vllm",
        "generator.inference_engine.run_engines_locally": True,
        "generator.inference_engine.distributed_executor_backend": "ray",
        "generator.inference_engine.num_engines": 4,
        "generator.inference_engine.tensor_parallel_size": 8,
        "generator.inference_engine.pipeline_parallel_size": 2,
        "generator.inference_engine.expert_parallel_size": 1,
        "generator.inference_engine.gpu_memory_utilization": 0.6,
        "generator.inference_engine.weight_sync_backend": "nccl",
        "generator.inference_engine.enable_prefix_caching": True,
        "generator.inference_engine.enforce_eager": False,
        "generator.inference_engine.max_num_batched_tokens": 8192,
        "generator.inference_engine.engine_init_kwargs": {
            "max_model_len": 2048, "max_num_seqs": 128,
            "enable_expert_parallel": True, "enable_chunked_prefill": True,
            "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_AND_PIECEWISE"},
        },
        "generator.batched": True,
        "generator.max_turns": 1,
        "generator.n_samples_per_prompt": 8,
        "generator.sampling_params.max_generate_length": 1024,
        "environment.env_class": "gsm8k",
    }
    os.environ.setdefault("NVTE_TENSOR_HANDLE_POOL_SIZE_MB", "512")
    worker_env = {name: os.environ[name] for name in WORKER_ENV if name in os.environ}
    config["trainer.extra_runtime_env_vars"] = worker_env
    if args.native:
        # Native SkyRL's V4.1 Megatron settings: the stock MoE layer (grouped GEMM, all-to-all dispatch, the bridge's
        # fused permute), sequences padded per microbatch (remove_microbatch_padding=false). A stock baseline:
        # - no recomputation: trainer.gradient_checkpointing=false clears the recompute fields in SkyRL's worker,
        #   so the selective list (moe, mhc, layernorm) never applied; the fields say so now;
        # - the router's selection biases frozen (no aux-loss-free bias update), as IsoExec's trained set keeps them;
        # - gradient accumulation fusion off under fake quantization (its straight-through weights need it off); the
        #   launcher turns it on for V41_NATIVE_PRECISION=bf16 (APEX fused_weight_gradient_mlp_cuda), as IsoExec fuses
        #   its own wgrad accumulation (ISOEXEC_WGRAD_FUSION).
        native = {
            "mtp_num_layers": 0, "moe_grouped_gemm": True, "moe_token_dispatcher_type": "alltoall",
            "transformer_config_kwargs.recompute_granularity": None,
            "transformer_config_kwargs.recompute_modules": None,
            "transformer_config_kwargs.recompute_method": None, "transformer_config_kwargs.recompute_num_layers": None,
            "freeze_dsa_indexer": True,
            "transformer_config_kwargs.moe_router_bias_update_rate": 0.0,
            "transformer_config_kwargs.gradient_accumulation_fusion": False,
            "transformer_config_kwargs.disable_parameter_transpose_cache": True,
            "transformer_config_kwargs.deterministic_mode": False,
        }
        config.update({"trainer.policy.megatron_config." + k: v for k, v in native.items()})
        config.update({"trainer.gradient_checkpointing": False, "trainer.remove_microbatch_padding": False,
                       "trainer.use_expandable_segments": True,
                       "generator.inference_engine.enable_return_routed_experts": False})
        del config["isoexec"]
        # Stock SkyRL: no IsoExec variable reaches this process or what it starts, and vLLM loads every installed
        # plugin except IsoExec's.
        for name in [name for name in os.environ if name.startswith("ISOEXEC_")]:
            del os.environ[name]
        worker_env = {k: v for k, v in worker_env.items() if not k.startswith("ISOEXEC_")}
        os.environ["VLLM_PLUGINS"] = worker_env["VLLM_PLUGINS"] = native_vllm_plugins()
        os.environ["VLLM_ISOEXEC_REGISTERED"] = worker_env["VLLM_ISOEXEC_REGISTERED"] = "0"
        config["trainer.extra_runtime_env_vars"] = worker_env
    overrides = [f"{key}={json.dumps(value, separators=(',', ':'))}" for key, value in config.items()]
    overrides.extend(args.overrides)
    if args.validate_only or args.record_config:
        from dataclasses import asdict

        from skyrl.train.config import SkyRLTrainConfig
        from skyrl.train.utils import validate_cfg

        cfg = SkyRLTrainConfig.from_cli_overrides(overrides)
        validate_cfg(cfg)
        if args.record_config:
            args.record_config.write_text(json.dumps(asdict(cfg), indent=1, sort_keys=True, default=str) + "\n")
        print("SkyRL configuration validated")
        if args.validate_only:
            return
    os.environ.setdefault("RAY_ADDRESS", "auto")
    os.execv(sys.executable, [sys.executable, "-m", "skyrl.train.entrypoints.main_base", *overrides])


if __name__ == "__main__":
    main()
