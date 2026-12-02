"""Read the loaded GLM worker's model and expert bindings outside request timing."""
from collections import Counter
import os


def _type_name(obj):
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def read_model(model, *, expert_groups=None):
    """Inspect registered modules and already prepared holders without running a forward or allocating a weight."""
    source = getattr(model, "source", None)
    package = getattr(source, "package", None)
    providers = Counter()
    indices = []
    routed = []
    program = None
    for layer in model.modules():
        kind = _type_name(layer)
        if kind == "isoexec.models.glm5_3_flash.runtime.GlmLayer":
            indices.append(layer.index)
            if program is None:
                program = layer.program_identity()
            if layer.is_dense:
                continue
            routed.append(layer.index)
            held = layer._body
            if held is None:
                providers["awaiting first forward"] += 1
            else:
                block = held[0]
                if expert_groups is not None:
                    expert_groups.add(block.ep.comm.group if block.ep is not None else None)
                owner = block.p
                persistent = getattr(owner, "persistent", None)
                providers[_type_name(persistent if persistent is not None else owner)] += 1
        elif kind == "vllm.models.glm5next.common.model.Glm5NextDecoderLayer":
            indices.append(layer.layer_idx)
            if type(layer.mlp).__name__ == "Glm5NextMoE":
                routed.append(layer.layer_idx)
                if expert_groups is not None:
                    expert_groups.add(layer.mlp.ep_group)
                method = layer.mlp.experts.routed_experts.quant_method
                kernel = getattr(method, "moe_kernel", None)
                providers[_type_name(getattr(kernel, "fused_experts", None) or method)] += 1
    return dict(model=_type_name(model), package=package, layers=sorted(indices), routed=sorted(routed),
                expert_providers=dict(providers), program=program)


def worker_identity(worker):
    import torch
    from vllm.distributed import get_tp_group

    model = worker.get_model()
    groups = set()
    record = read_model(model, expert_groups=groups)
    cfg = worker.vllm_config
    rank = torch.distributed.get_rank()
    # Placement-bound models may have a different group from vLLM's global EP coordinator.
    ep_members = {tuple(torch.distributed.get_process_group_ranks(g)) if g is not None else (rank,) for g in groups}
    record.update(rank=rank, tp_members=list(get_tp_group().ranks),
                  ep_members=list(next(iter(ep_members))) if len(ep_members) == 1 else [],
                  gpu_uuid=str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid),
                  dtype=str(cfg.model_config.dtype), cache_dtype=str(cfg.cache_config.cache_dtype),
                  checkpoint=str(cfg.model_config.model), deployment=os.getenv("ISOEXEC_GLM53_DEPLOYMENT"),
                  worker_model_source=(cfg.additional_config or {}).get("isoexec", {}).get("model_source"))
    return record


class RolloutInspection:
    """A named vLLM RPC for the offline benchmark. The SkyRL observer reads the same receipt after model load."""

    def glm53_serving_identity(self):
        return worker_identity(self)


def verify(records, arm, raw, devices, *, mamba_state_layout=None):
    from pathlib import Path

    from . import config as glm_config

    config = raw["text_config"]
    routed = [i for i, kind in enumerate(config["mlp_layer_types"]) if kind == "sparse"]
    production = None
    if arm == "isoexec":
        recipe = Path(glm_config.__file__).parent / "deploy/node4x8_gsm8k_bf16.json"
        production = glm_config.program_identity(glm_config.geometry(raw), glm_config.Deployment.load(recipe))
    ranks = list(range(len(devices)))
    if sorted(row["rank"] for row in records) != ranks or {row["gpu_uuid"] for row in records} != set(devices):
        raise ValueError("serving receipts do not cover the assigned GPU UUIDs and ranks")
    for row in records:
        if (row["layers"] != list(range(len(config["layer_types"]))) or row["routed"] != routed
                or row["tp_members"] != ranks or row["ep_members"] != ranks or row["dtype"] != "torch.bfloat16"
                or row["cache_dtype"] != "bfloat16" or sum(row["expert_providers"].values()) != len(routed)):
            raise ValueError(f"unexpected GLM layers, placement or dtype on worker {row['rank']}: {row}")
        if arm == "isoexec":
            package = "isoexec.models.glm5_3_flash"
            model_class = "VllmModel" if mamba_state_layout is not None else "DenseVllmModel"
            if (row["model"] != "isoexec.runtimes.vllm.factory." + model_class
                    or row["program"] != production or row["package"] != package
                    or row["worker_model_source"] != {"package": package}
                    or any(not provider.startswith(package + ".") for provider in row["expert_providers"])):
                raise ValueError(f"worker {row['rank']} did not load the IsoExec GLM binding: {row}")
        elif (row["model"] != "vllm.models.glm5next.common.model.Glm5NextForConditionalGeneration"
              or row["package"] is not None or row["worker_model_source"] is not None
              or any(not provider.startswith("vllm.") for provider in row["expert_providers"])):
            raise ValueError(f"worker {row['rank']} did not load the stock GLM model: {row}")
