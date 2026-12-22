"""Build slime's trainer model, DDP, optimizer and scheduler from the native MegatronModel."""

from __future__ import annotations

import dataclasses
from typing import Any

import torch

from isoexec.runtimes.megatron.model import MegatronModel


class SlimeMegatronModel(MegatronModel):
    """``MegatronModel`` accepting slime's forward keywords.

    slime passes ``labels=None`` and its packed ``loss_mask``; the loss is slime's own, computed from
    the returned logits, so neither enters the native forward.
    """

    def forward(self, input_ids, position_ids, attention_mask, *, packed_seq_params=None, labels=None,
                loss_mask=None, **kwargs):
        if labels is not None or kwargs:
            raise ValueError(f"the native slime model takes no labels or extra inputs, got "
                             f"{sorted(kwargs) + (['labels'] if labels is not None else [])}")
        del loss_mask
        return super().forward(input_ids, position_ids, attention_mask, packed_seq_params=packed_seq_params)


def _dataclass_kwargs(cls, args, **renamed) -> dict[str, Any]:
    out = {field.name: getattr(args, field.name) for field in dataclasses.fields(cls) if hasattr(args, field.name)}
    out.update({name: getattr(args, source) for name, source in renamed.items() if hasattr(args, source)})
    return out


def _print_install_receipt(installs) -> None:
    """One line per trainer process: what ``install_trainer_process`` installed (compared across frameworks)."""
    import json
    import os

    import isoexec

    def plain(value):
        try:
            json.dumps(value)
            return value
        except TypeError:
            return repr(value)

    receipt = {key: plain(value) for key, value in installs.items()}
    print(f"[ISOEXEC-TRAINER-INSTALLS] pid={os.getpid()} isoexec={isoexec.__file__} "
          f"{json.dumps(receipt, sort_keys=True)}", flush=True)


def _optimizer_builder(args):
    """Use slime's Adam selection while preserving IsoExec's DDP and parameter group overrides."""
    if not getattr(args, "use_stateless_adam", False):
        return None
    if args.optimizer != "adam":
        raise ValueError("Stateless Adam requires --optimizer adam")
    if not args.no_save_optim:
        raise ValueError("Stateless Adam has no moment states to save; set --no-save-optim")

    from megatron.core.optimizer import get_megatron_optimizer
    from slime.backends.megatron_utils.model import (
        _disable_distributed_optimizer_state_initialization,
        _patch_megatron_adam,
    )
    from slime.backends.megatron_utils.stateless_adam import StatelessAdam

    def build(**kwargs):
        # The hybrid optimizer selects both Adam and CPUAdam during construction.
        with _patch_megatron_adam(StatelessAdam), torch.no_grad():
            optimizer = get_megatron_optimizer(**kwargs)
        _disable_distributed_optimizer_state_initialization(optimizer)
        return optimizer

    return build


def initialize_model_and_optimizer(args, role: str):
    """slime's ``initialize_model_and_optimizer`` contract with the native model as the only owner.

    The HF checkpoint is loaded by the native factory, so iteration starts at zero. Megatron's own
    process groups are the model's: slime's ``train()`` later installs its gradient finalizer, which
    calls the same ``finalize_model_grads`` over the same groups the factory bound.
    """
    if role != "actor":
        raise ValueError("the native slime trainer builds the actor only")
    optimizer_builder = _optimizer_builder(args)
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.process_groups_config import ProcessGroupCollection

    from isoexec.compiler.source import ModelSource
    from isoexec.runtimes.megatron import factory
    from isoexec.runtimes.trainer_installs import install_trainer_process
    from slime.backends.megatron_utils.model import get_optimizer_param_scheduler

    settings = args.isoexec
    source, raw = ModelSource.from_dict(settings["source"]), settings["raw_config"]
    deterministic = bool(getattr(args, "deterministic_mode", False))
    # The same process install as the SkyRL and verl trainers (kernels, GEMM census, PIK transport intent).
    installs = install_trainer_process(args.hf_checkpoint, source=source, raw_config=raw,
                                       deterministic_attention_backward=deterministic)
    _print_install_receipt(installs)
    recompute = getattr(args, "recompute_granularity", None)
    if recompute not in (None, "full") or (recompute == "full" and args.recompute_method != "uniform"):
        raise ValueError("native activation checkpointing supports full uniform recompute only")
    model = factory.build_model(
        source, raw, checkpoint_path=args.hf_checkpoint, training=True,
        max_tokens=int(settings["trainer_capture_max_tokens"]),
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        transformer_config_kwargs={
            "tensor_model_parallel_size": args.tensor_model_parallel_size,
            "pipeline_model_parallel_size": args.pipeline_model_parallel_size,
            "context_parallel_size": args.context_parallel_size,
            "expert_model_parallel_size": args.expert_model_parallel_size,
            "expert_tensor_parallel_size": args.expert_tensor_parallel_size,
            "sequence_parallel": bool(args.sequence_parallel),
            # Megatron's schedule reads this from the model's config: slime's loss returns token sums and counts.
            "calculate_per_token_loss": bool(args.calculate_per_token_loss),
            "deterministic_mode": deterministic,
            "recompute_granularity": recompute,
            "recompute_method": args.recompute_method if recompute else None,
            "recompute_num_layers": args.recompute_num_layers if recompute else None,
        },
        # slime's ``slice_with_cp`` cuts each sequence into 2 * cp zigzag chunks (rank and 2 * cp - 1 - rank),
        # like SkyRL; the native model must bind the matching zigzag CP form rather than pick its own.
        cp_layout="zigzag" if args.context_parallel_size > 1 else None,
        model_cls=SlimeMegatronModel,
    )
    ddp_config = DistributedDataParallelConfig(**_dataclass_kwargs(
        DistributedDataParallelConfig, args,
        grad_reduce_in_fp32="accumulate_allreduce_grads_in_fp32",
        check_for_nan_in_grad="check_for_nan_in_loss_and_grad",
        bucket_size="ddp_bucket_size",
    ))
    optimizer_config = OptimizerConfig(**_dataclass_kwargs(OptimizerConfig, args))
    optimizer_config.timers = None
    # With --offload-train the actor keeps a pinned host copy of its Parameters (LiveWeights), so the DDP
    # buffers need no second host copy at every sleep; slime's Megatron patch does the same for its own trainer.
    buffer_host_backup = not bool(getattr(args, "offload_train", False))
    ddp, optimizer = factory.wrap_ddp_and_optimizer(
        model, ddp_config=ddp_config, optimizer_config=optimizer_config, optimizer_builder=optimizer_builder,
        ddp_buffer_host_backup=buffer_host_backup)
    scheduler = get_optimizer_param_scheduler(args, optimizer)
    ddp.role = role
    ddp.buffer_host_backup = buffer_host_backup
    return [ddp], optimizer, scheduler, 0


def native_stage(model) -> MegatronModel:
    """The native model inside slime's DDP chunk list."""
    from megatron.core.utils import unwrap_model

    stages = unwrap_model(list(model))
    if len(stages) != 1 or not isinstance(stages[0], MegatronModel):
        raise ValueError("the IsoExec slime actor requires one native MegatronModel chunk")
    return stages[0]


_GRAD_SCAN_ELEMENTS = 4 * 1024 * 1024


def _gradient_counts(data: torch.Tensor) -> tuple[int, int]:
    """Count every gradient value with bounded temporary CUDA storage."""
    bad, nonzero = 0, 0
    for part in data.view(-1).split(_GRAD_SCAN_ELEMENTS):
        bad += part.numel() - int(torch.isfinite(part).sum().item())
        nonzero += int(torch.count_nonzero(part).item())
    return bad, nonzero


@torch.no_grad()
def gradient_receipt(model, *, inject_nonfinite: bool = False) -> dict[str, Any]:
    """Check every DDP gradient buffer the optimizer will read, after reductions and before the step.

    Covers the BF16/FP32 dense and expert buckets. A zero gradient is legal for an unused parameter,
    but a step whose every gradient is zero did not run backward and is refused.
    """
    buffers, elements, nonfinite, nonzero = [], 0, 0, 0
    for chunk in model:
        for buffer in (*chunk.buffers, *chunk.expert_parallel_buffers):
            data = buffer.grad_data
            if inject_nonfinite and not buffers:
                data.view(-1)[0] = float("nan")
            bad, count_nonzero = _gradient_counts(data)
            buffers.append({"dtype": str(data.dtype), "elements": data.numel(), "nonfinite": bad})
            elements += data.numel()
            nonfinite += bad
            nonzero += count_nonzero
    import torch.distributed as dist

    from slime.utils.distributed_utils import get_gloo_group

    counts = torch.tensor([int(not buffers), nonfinite, nonzero], dtype=torch.int64)
    dist.all_reduce(counts, group=get_gloo_group())
    missing_ranks, global_nonfinite, global_nonzero = counts.tolist()
    receipt = {"buffers": buffers, "elements": elements, "nonfinite": nonfinite, "nonzero": nonzero,
               "nonfinite_all_ranks": global_nonfinite, "nonzero_all_ranks": global_nonzero}
    if missing_ranks:
        raise RuntimeError("no DDP gradient buffers to check before the optimizer step")
    if global_nonfinite:
        raise RuntimeError(f"nonfinite gradients before the optimizer step: {receipt}")
    if global_nonzero == 0:
        raise RuntimeError("every gradient is zero: the step did not run backward")
    return receipt


def bits(tensor: torch.Tensor) -> torch.Tensor:
    """The tensor's elements as integers of their own width (BF16 or FP32), flattened."""
    return tensor.detach().reshape(-1).view(torch.int16 if tensor.element_size() == 2 else torch.int32)


@torch.no_grad()
def bit_sums(tensors) -> torch.Tensor:
    """One int64 sum of each tensor's raw bits, on the device. A collision can hide a difference, never invent one."""
    return torch.stack([torch.sum(bits(tensor), dtype=torch.int64) for tensor in tensors])


def parameter_fingerprints(model) -> torch.Tensor:
    """``bit_sums`` of every Parameter, in ``named_parameters`` order."""
    return bit_sums(parameter for chunk in model for _, parameter in chunk.named_parameters())
