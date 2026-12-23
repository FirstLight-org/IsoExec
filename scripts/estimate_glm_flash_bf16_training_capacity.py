"""Measure the released IsoExec trainer's parameter/gradient/Adam storage on meta tensors."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import torch

from isoexec.compiler.realization.tp import shard_parameter_shapes
from isoexec.models.glm5_3_flash import config, runtime
from isoexec.runtimes.megatron._binding import mark_declared_experts
from isoexec.schema import Axis, Placement


def placed_parameters(raw, deployment, side, rank):
    g = config.geometry(raw)
    geom = getattr(deployment, side)
    group = object()
    one = Axis(1, 0, None)
    placement = Placement(tp=Axis(geom.tp, rank % geom.tp, group), ep=Axis(geom.ep, rank % geom.ep, group),
                          dp=Axis(geom.dp, rank // geom.tp, group), pp=one, etp=one, cp=one, side=side, leaves=8)
    def members():
        yield "embed", runtime.GlmEmbed(g, deployment)
        for i in range(len(g.layers)):
            yield f"layers.{i}", runtime.GlmLayer(g, deployment, i)
        yield "norm", runtime.GlmFinal(g, deployment)
        yield "head", runtime.inn.LMHead(vocab=g.vocab_size, hidden=g.hidden, logits_dtype="bf16", device="meta")

    for name, member in members():
        if isinstance(member, runtime.GlmLayer):
            member.narrow_held(placement, site=name)
        shard_parameter_shapes(member, tp_size=geom.tp, side=side, etp_size=1)
        if name != "head":
            member.apply_placement(placement, site=name)
            mark_declared_experts(member)
        for path, p in member.named_parameters():
            full = f"{name}.{path}"
            role = ("routed" if ".mlp.experts." in full else "shared" if ".shared_experts." in full else
                    "router" if ".mlp.gate." in full else "mhc" if "hc_" in full else
                    "kda_taps" if full.endswith("_conv1d.weight") else
                    "embed" if name == "embed" else "head" if name == "head" else "other")
            yield full, p, role


def placed_counts(raw, deployment, side, rank):
    counts = Counter()
    geom = getattr(deployment, side)
    for _, p, role in placed_parameters(raw, deployment, side, rank):
        trainable = side == "trainer" and p.requires_grad
        dp = geom.dp if getattr(p, "allreduce", True) else deployment.ranks // geom.ep
        counts[role, str(p.dtype), trainable, dp] += p.numel()
    return counts


def native_parameters(checkpoint, deployment, rank):
    """Build the pinned SkyRL GLM provider with metadata-only ranks and zero tensor storage."""
    import torch.distributed as dist
    from torch.testing._internal.distributed import fake_pg  # noqa: F401 - registers the fake group backend
    from megatron.bridge import AutoBridge
    from megatron.core import parallel_state
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
    from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked
    import skyrl.backends.skyrl_train.patches.megatron.glm5_next.bridge  # noqa: F401 - registers GLM

    trainer = deployment.trainer
    dist.init_process_group("fake", store=dist.HashStore(), rank=rank, world_size=deployment.ranks)
    new_group = dist.new_group

    def meta_group(*args, **kwargs):
        kwargs["backend"] = "fake"
        return new_group(*args, **kwargs)

    with patch.object(dist, "new_group", meta_group):
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=trainer.tp,
                                                 pipeline_model_parallel_size=1,
                                                 expert_model_parallel_size=trainer.ep,
                                                 expert_tensor_parallel_size=trainer.etp,
                                                 create_gloo_process_groups=False)
    bridge = AutoBridge.from_hf_pretrained(str(checkpoint), trust_remote_code=True)
    provider = bridge.to_megatron_provider(load_weights=False)
    provider.mtp_num_layers = None
    provider.tensor_model_parallel_size = trainer.tp
    provider.pipeline_model_parallel_size = 1
    provider.context_parallel_size = 1
    provider.expert_model_parallel_size = trainer.ep
    provider.expert_tensor_parallel_size = trainer.etp
    provider.sequence_parallel = trainer.tp > 1
    provider.moe_grouped_gemm = True
    provider.moe_router_score_function = "sigmoid"
    provider.moe_router_load_balancing_type = "none"
    provider.moe_token_dispatcher_type = "alltoall"
    provider.deterministic_mode = True
    provider.params_dtype = torch.bfloat16
    provider.bf16 = True
    provider.init_model_with_meta_device = True
    provider.perform_initialization = False
    provider.use_cpu_initialization = False
    provider._pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    provider.finalize()
    # TE checks CUDA availability before constructing its meta parameters. KDA
    # requests current_device() even during metadata construction.
    with (patch.object(MoEAlltoAllTokenDispatcher, "cuda_dtoh_stream", object()),
          patch.object(torch.cuda, "current_device", return_value=torch.device("meta")),
          patch.object(torch.cuda, "is_available", return_value=True),
          patch.object(torch.cuda, "get_device_capability", return_value=(10, 0))):
        model = provider.provide(pre_process=True, post_process=True)
        convert_module_to_dtype_except_fp32_marked(model, torch.bfloat16)
    for name, p in model.named_parameters():
        if not p.is_meta:
            raise ValueError(f"{name} escaped meta placement on {p.device}")
        role = ("routed" if ".mlp.experts." in name else "shared" if ".shared_experts." in name else
                "router" if ".mlp.router." in name else "mhc" if "_hyper_connection." in name else
                "kda_taps" if name.endswith("_conv1d.weight") else
                "embed" if name.startswith("embedding.") else "head" if name.startswith("output_layer.") else "other")
        yield name, p, role


def native_counts(checkpoint, deployment, rank):
    counts = Counter()
    trainer = deployment.trainer
    for _, p, role in native_parameters(checkpoint, deployment, rank):
        dp = trainer.dp if getattr(p, "allreduce", True) else deployment.ranks // trainer.ep
        counts[role, str(p.dtype), p.requires_grad, dp] += p.numel()
    return counts


def storage(counts):
    out = Counter()
    for (role, dtype, trainable, dp), n in counts.items():
        bpe = {"torch.bfloat16": 2, "torch.float32": 4}[dtype]
        out["param_bytes"] += n * bpe
        out["physical_param_elements"] += n
        if trainable:
            out["trainable_param_bytes"] += n * bpe
            out["trainable_elements"] += n
            out["grad_bytes"] += 4*n
            main = 0 if bpe == 4 else 4
            out["optimizer_bytes"] += n*(main+8)//dp
    return dict(out)


def main():
    default = Path(__file__).resolve().parents[1] / "isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--deployment", type=Path, default=default)
    ap.add_argument("--trainer-rank", type=int, default=0)
    ap.add_argument("--engine-rank", type=int, default=0)
    ap.add_argument("--include-native", action="store_true", help="requires the pinned SkyRL/Megatron provider")
    ap.add_argument("--output", type=Path, help="write JSON independently of third-party import logging")
    args = ap.parse_args()
    raw = json.loads((args.checkpoint / "config.json").read_text())
    dep = config.Deployment.load(args.deployment)
    config.admit(config.geometry(raw), dep)
    result = {}
    sides = [("trainer", args.trainer_rank), ("engine", args.engine_rank)]
    if args.include_native:
        sides.append(("native_trainer", args.trainer_rank))
    for side, rank in sides:
        counts = (native_counts(args.checkpoint, dep, rank) if side == "native_trainer"
                  else placed_counts(raw, dep, side, rank))
        result[side] = {"rank": rank, **storage(counts), "families": [
            {"role": r, "dtype": t, "trainable": grad, "optimizer_dp": dp, "elements": n}
            for (r,t,grad,dp), n in sorted(counts.items())
        ]}
    serialized = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(serialized + "\n")
    else:
        print(serialized)


if __name__ == "__main__":
    main()
