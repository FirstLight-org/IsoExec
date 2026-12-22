"""Construct and load Megatron models, then attach native training objects."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import closing
from functools import partial
from typing import TYPE_CHECKING, Any

import torch

from isoexec.compiler.capture.capture import capture
from isoexec.compiler.partition import define_stage
from isoexec.compiler.text import text_inputs
from isoexec.storage import CheckpointStore

from ._config import make_transformer_config
from .model import MegatronModel

if TYPE_CHECKING:
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.optimizer import MegatronOptimizer, OptimizerConfig
    from megatron.core.process_groups_config import ProcessGroupCollection

    from isoexec.compiler.source import ModelSource


def build_model(
    source: ModelSource,
    raw_config: Mapping[str, Any],
    *,
    checkpoint_path: str,
    training: bool,
    max_tokens: int,
    pg_collection: ProcessGroupCollection,
    transformer_config_kwargs: Mapping[str, Any],
    cp_layout: str | None = None,
    model_cls: type[MegatronModel] = MegatronModel,
) -> MegatronModel:
    """Return a native model with every registered parameter loaded.

    The caller installs trainer kernels and initializes process groups before
    construction. Capture uses the requested training mode and token bound.
    Native configuration uses captured component dimensions and the supplied
    parallelism and determinism settings; ``calculate_per_token_loss`` is off unless supplied.
    ``model_cls`` lets a host adapt the native forward's keyword surface; it must subclass ``MegatronModel``.

    Raises:
        ValueError: The checkpoint does not cover every registered parameter.
    """
    from isoexec.core import load_timers

    if not issubclass(model_cls, MegatronModel):
        raise TypeError("model_cls must subclass MegatronModel")
    lap = load_timers.Lap()
    author = source.build_meta(raw_config).train(training)
    lap("model_init.build_meta")
    examples = text_inputs(author, device=torch.device("cuda", torch.cuda.current_device()),
                           max_tokens=max_tokens, profile="trainer")
    execution_graph = capture(author, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes,
                              root_layouts=examples.root_layouts, seq=examples.seq)
    from megatron.core.transformer.transformer_block import get_num_layers_to_build
    from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

    config = make_transformer_config(
        execution_graph, **{"calculate_per_token_loss": False, **transformer_config_kwargs}, bf16=True,
        params_dtype=torch.bfloat16, pipeline_dtype=torch.bfloat16,
        gradient_accumulation_fusion=False, variable_seq_lengths=True, perform_initialization=False,
    )
    # Megatron's own pipeline stage layout: each rank's [first, last) decoder rows.
    offsets = [get_transformer_layer_offset(config, vp_stage=None, pp_rank=rank)
               for rank in range(pg_collection.pp.size())]
    assignments = tuple((offset, offset + get_num_layers_to_build(config, vp_stage=None, pp_rank=rank))
                        for rank, offset in enumerate(offsets))
    definition = define_stage(execution_graph, assignments, pp_rank=pg_collection.pp.rank())
    lap("model_init.capture")
    model = model_cls(definition, source=source, hf_config=source.build_config(raw_config), config=config,
                      pg_collection=pg_collection, cp_layout=cp_layout, checkpoint_path=checkpoint_path)
    # packages compile their shape-specialised JIT kernels here, at placement, before the load and the first step
    warm = getattr(author, "warm_trainer_kernels", None)
    if warm is not None:
        warm(model.graph_module, max_tokens)
        lap("trainer.warm_kernels")
    lap = load_timers.Lap()
    with closing(CheckpointStore(checkpoint_path)) as store:
        keys = store.keys()
        loaded = model.load_weights((name, store.reader(name)[:]) for name in keys)
    lap("trainer.load_weights")
    # trainer parameters derived from loaded ones (V4.1 low-bit BF16 masters) are filled here and count as loaded
    derive = getattr(author, "derive_trainer_parameters", None)
    if derive is not None:
        loaded = set(loaded) | {f"graph_module.{name}" for name in derive(model.graph_module)}
        lap("trainer.derive_parameters")
    # Checkpoint buffers (e.g. frozen tables loaded byte for byte) are loaded names too; coverage is of Parameters.
    parameters = dict(model.named_parameters(remove_duplicate=False))
    loaded_parameters = {parameters[name] for name in loaded if name in parameters}
    missing = {name for name, parameter in model.named_parameters() if parameter not in loaded_parameters}
    if missing:
        raise ValueError(f"Initial checkpoint is missing model parameters: {sorted(missing)}")
    # A package whose components read host state after loading (a tokenizer map, mapped host tables)
    # binds it through its model class.
    bind_state = getattr(author, "bind_trainer_state", None)
    if bind_state is not None:
        model.trainer_state = bind_state(model.graph_module, checkpoint_path)
    lap("trainer.bind_state")
    return model


def _ddp_without_host_backup(build):
    """Run ``build`` with its large CUDA ``torch.zeros`` allocations in a torch_memory_saver region that keeps
    no host copy.

    Megatron's DDP constructor allocates one parameter buffer and one gradient buffer per bucket group with
    ``torch.zeros(numel, device=cuda)``. Under torch_memory_saver every CUDA allocation is copied to host
    memory at each pause and back at each resume unless it is made in a region with ``enable_cpu_backup=False``.
    The caller restores the parameter values after a resume; gradients are zeroed before the next backward.
    """
    import operator

    from torch_memory_saver import torch_memory_saver

    original_zeros = torch.zeros
    regions: list[int] = []

    def zeros(*args, **kwargs):
        try:
            numel = operator.index(args[0]) if len(args) == 1 else 0
        except TypeError:
            numel = 0
        device = kwargs.get("device")
        if numel >= (1 << 26) and device is not None and torch.device(device).type == "cuda":
            regions.append(numel)
            with torch_memory_saver.region(tag="ddp_buffer", enable_cpu_backup=False):
                return original_zeros(*args, **kwargs)
        return original_zeros(*args, **kwargs)

    torch.cuda.empty_cache()
    torch.zeros = zeros
    try:
        ddp = build()
    finally:
        torch.zeros = original_zeros
    if not regions:
        raise RuntimeError("no DDP buffer allocation was seen: the buffers would keep a host backup")
    return ddp


def wrap_ddp_and_optimizer(
    model: MegatronModel,
    *,
    ddp_config: DistributedDataParallelConfig,
    optimizer_config: OptimizerConfig,
    optimizer_builder: Callable[..., MegatronOptimizer] | None = None,
    ddp_buffer_host_backup: bool = True,
) -> tuple[DistributedDataParallel, MegatronOptimizer]:
    """Return native DDP and optimizer objects using the model's registered parameters.

    Both objects borrow the model's process groups. Install the native gradient
    finalizer and DDP no-sync callback on the model's configuration.
    ``ddp_buffer_host_backup=False`` allocates the DDP parameter and gradient buffers without a
    torch_memory_saver host copy (the caller must rewrite the parameters after a resume).
    """
    from megatron.core.distributed import DistributedDataParallel
    from megatron.core.distributed.finalize_model_grads import finalize_model_grads
    from megatron.core.optimizer import get_megatron_optimizer

    from .optimizer import (
        dtype_uniform_param_group_overrides,
        leaf_fp32_optimizer_shards,
        require_uniform_cpu_capability,
    )

    from isoexec.core import load_timers

    lap = load_timers.Lap()
    config, groups = model.config, model.pg_collection
    sites = _bucket_pack_modules(model)
    layout = None
    if sites:
        from .layout import full_param_layout, packed_sites

        # Each packed projection's members as adjacent rows, in row order, of one bucket: the GEMM reads
        # them as one view instead of a per-forward cat, and its wgrad accumulates into one main_grad view.
        layout = full_param_layout(model, packed_sites(sites), config=config, ddp_config=ddp_config,
                                   pg_collection=groups)
    extra = {} if layout is None else {"full_param_layout": layout}

    def build_ddp():
        return DistributedDataParallel(config, ddp_config, model, pg_collection=groups, **extra)

    ddp = build_ddp() if ddp_buffer_host_backup else _ddp_without_host_backup(build_ddp)
    if layout is not None:
        from isoexec.ops.mm.packed_proj import attach_bucket_alias

        attach_bucket_alias(sites)
    if sites:
        print(f"[ISOEXEC-PROJ-PACK] trainer DDP layout: {len(sites)} packed sites, "
              f"{'packed layout' if layout is not None else 'Megatron default layout (cat path)'}", flush=True)
    if optimizer_config.use_precision_aware_optimizer:
        from .grad_kernels import install_mixed_dtype_grad_kernels

        install_mixed_dtype_grad_kernels()
    if optimizer_config.optimizer_cpu_offload:
        require_uniform_cpu_capability()
    with leaf_fp32_optimizer_shards(optimizer_config.optimizer_cpu_offload):
        build_optimizer = optimizer_builder or get_megatron_optimizer
        optimizer = build_optimizer(
            config=optimizer_config, model_chunks=[ddp],
            config_overrides=dtype_uniform_param_group_overrides(optimizer_config),
            use_gloo_process_groups=False, pg_collection=groups,
        )
    config.no_sync_func = ddp.no_sync
    # EP-replicated parameters (``ep_step_sum``) accumulate partials over the step's microbatches and are summed over
    # EP once, before Megatron's finalization; overlapped DP reduction or no FP32 main_grad is refused.
    from isoexec.ops.collectives import ep_step_sum

    # The resolved mode is logged and receipted on every build.
    ep_sums = ep_step_sum.plan([model], overlap_grad_reduce=ddp_config.overlap_grad_reduce)
    ep_step_sum.report(ep_sums, log=lambda line: print(line, flush=True))
    ep_step_sum.require(ep_sums)
    config.finalize_model_grads_func = load_timers.first_call(
        ep_step_sum.finalizer(partial(finalize_model_grads, pg_collection=groups), ep_sums.sites),
        "trainer.first_backward", emit_side="trainer")
    lap("trainer.ddp_optimizer")
    return ddp, optimizer


def _bucket_pack_modules(model: MegatronModel) -> list:
    """The components whose projection members the DDP layout packs: GDN in_proj and attention
    q|k|v|gate. MLP gate|up is not packed -- measured slower packed (``ops/mm/packed_proj``).
    ``ISOEXEC_TRAINER_BUCKET_PACK=0`` keeps Megatron's own layout and the per-forward ``cat``."""
    import os

    from isoexec.nn import GDN, Attention

    if os.environ.get("ISOEXEC_TRAINER_BUCKET_PACK", "1") == "0":
        return []
    return [m for m in model.modules() if isinstance(m, (GDN, Attention))
            and len(tuple(m.packed_proj_roles())) >= 2]
