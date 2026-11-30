"""Run colocated SkyRL GLM-5.3-Flash GRPO (the four-layer slice or the full model) with IsoExec.

    python examples/run_glm53_gsm8k.py --checkpoint CKPT --data DATA --deployment DEPLOY.json --gpus N [key=value ...]

The deployment file (``isoexec/models/glm5_3_flash/deploy/*.json``) is the run's declaration. Its ``trainer``
placement sets Megatron's degrees (TP, EP, ETP, sequence parallel; DP follows from the ranks), its ``engine``
placement sets vLLM's (engine count, TP, EP, DP) -- the two are independent -- and both sides read the same file
(``ISOEXEC_GLM53_DEPLOYMENT``) for the shared part that enters the program identity (projection binding, latent
cache, policy inputs). ``--gpus``: GPUs per node given to the run; it must be the declaration's ``gpus_per_node``.
Use the IsoExec-enabled SkyRL environment (``environments/default.toml``) on every node; the checkpoint and the GSM8K
Parquet files must be visible to every worker. ``--validate-only`` checks the configuration without connecting to Ray
and prints the resolved placements and the identity digest. Extra ``key=value`` arguments go to SkyRL.

CUDA graphs: the declaration's ``cuda_graphs`` switch selects the engine's ``cudagraph_mode``: ``FULL_DECODE_ONLY``
(the native recipe's mode: uniform one-token decode batches replay captured graphs, prefill and mixed steps run
eagerly) or ``NONE``.
"""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--gpus", type=int, required=True, help="GPUs per node given to this run")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("overrides", metavar="key=value", nargs="*")
    args = parser.parse_args()
    model = str(args.checkpoint.resolve())
    data = args.data.resolve()
    deployment_path = str(args.deployment.resolve())
    os.environ["ISOEXEC_GLM53_DEPLOYMENT"] = deployment_path

    from isoexec.models.glm5_3_flash import config as gcfg

    deployment = gcfg.Deployment.load(deployment_path)
    geometry = gcfg.geometry(json.loads((args.checkpoint / "config.json").read_text()))
    gcfg.admit(geometry, deployment)
    engine, trainer = deployment.engine, deployment.trainer
    if args.gpus != deployment.gpus_per_node:
        raise SystemExit(f"deployment {deployment.name!r} declares {deployment.gpus_per_node} GPUs per node "
                         f"(engine: {engine.count} x tp {engine.tp}; trainer: tp {trainer.tp} x dp {trainer.dp}); "
                         f"this run was given {args.gpus}")
    digest = gcfg.program_identity(geometry, deployment)["digest"]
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
    print(f"[GLM53] deployment {deployment.name}: {deployment.nodes} x {deployment.gpus_per_node} GPUs; engine "
          f"{engine.count} x (tp {engine.tp}, ep {engine.ep}, dp {engine.dp}); trainer tp {trainer.tp}, ep {trainer.ep}, "
          f"etp {trainer.etp}, dp {trainer.dp}, sp {trainer.sequence_parallel}; engine cudagraph_mode {cudagraph_mode}; "
          f"identity {digest} (shared part {deployment.shared()})", flush=True)
    freeze = os.environ.get("ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS", "0")
    # the run's audit states its trained set (a one-card run of the extended slice freezes the routed
    # experts -- three MoE layers with trained experts do not fit one card -- and must say so)
    print(f"[GLM53-AUDIT] trained set: " + ("ROUTED EXPERTS FROZEN (ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS=1: the router, "
          "the shared experts and every other tensor are trained; mlp.experts.* are not)" if freeze == "1"
          else "routed experts trained (the recipe's set)") + "; engines hold no FP8 master (operands only)", flush=True)
    worker_env = {"ISOEXEC_GLM53_DEPLOYMENT": deployment_path, "ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS": freeze}
    for name in ("ISOEXEC_GLM53_PROFILE", "ISOEXEC_GLM53_OPERAND_DIGEST", "ISOEXEC_PREBUILT_DIR", "ISOEXEC_PREBUILT_ONLY",
                 "GLM_VLLM_EVENTS", "OMP_NUM_THREADS",
                 "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VLLM_USE_V2_MODEL_RUNNER", "VLLM_USE_BREAKABLE_CUDAGRAPH"):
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
        "trainer.policy.megatron_config.empty_cuda_cache": True,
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
        # SkyRL's own expert_parallel_size is the engine's data-parallel form (EP = DP x TP with DP > 1, refused for
        # anything else by isoexec/integrations/skyrl/config.py). The hosted layers' EP is over the TP ranks of an
        # engine (ep = tp), which vLLM forms from enable_expert_parallel below (V4.1's recipe, run_v41_gsm8k.py).
        "generator.inference_engine.expert_parallel_size": 1,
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
    overrides = [f"{key}={json.dumps(value, separators=(',', ':'))}" for key, value in config.items()]
    overrides.extend(args.overrides)
    os.environ.setdefault("NVTE_TENSOR_HANDLE_POOL_SIZE_MB", "512")
    if args.validate_only:
        from skyrl.train.config import SkyRLTrainConfig
        from skyrl.train.utils import validate_cfg

        validate_cfg(SkyRLTrainConfig.from_cli_overrides(overrides))
        print("SkyRL configuration validated")
        return
    os.environ.setdefault("RAY_ADDRESS", "auto")
    os.execv(sys.executable, [sys.executable, "-m", "skyrl.train.entrypoints.main_base", *overrides])


if __name__ == "__main__":
    main()
