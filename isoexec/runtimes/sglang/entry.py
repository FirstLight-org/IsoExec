"""SGLang external-model entry: ``SGLANG_EXTERNAL_MODEL_PACKAGE=isoexec.runtimes.sglang``.

SGLang constructs ``cls(config=hf_config, quant_config=...)`` for ``architectures[0]``. The class
captures the author model from the ``isoexec`` settings that ``registration.server_kwargs`` writes
into ``json_model_override_args``, partitions it with SGLang's own PP layout, and builds the native
stage. The checkpoint config class stays the author's (hybrid GDN configs keep SGLang's hybrid
scheduling and KV layout).
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from . import model

#: The architecture name ``registration.server_kwargs`` writes; SGLang keys classes by ``__name__``.
NATIVE_ARCH = "SglangModel"


class SglangModel(model.SglangModel):
    """The native SGLang model for one configured author package."""

    def __init__(self, config, quant_config=None, prefix: str = "", **kwargs) -> None:
        del prefix
        if quant_config is not None:
            raise ValueError("SglangModel construction requires quantization off")
        if kwargs:
            raise ValueError(f"SglangModel takes no extra construction arguments, got {sorted(kwargs)}")
        from sglang.srt.distributed.parallel_state import get_pp_group
        from sglang.srt.distributed.utils import get_pp_indices

        from isoexec.compiler.capture.capture import capture
        from isoexec.compiler.partition import define_stage
        from isoexec.compiler.source import ModelSource, ModelSourceError
        from isoexec.compiler.text import text_inputs
        from isoexec.core.local_memory import install_autotune_guard
        from isoexec.nn import MoE
        from isoexec.ops._dispatch import install_arch_impls
        from isoexec.runtimes.precision import pin_fp32_ieee

        from . import patches

        settings = getattr(config, "isoexec", None)
        if not isinstance(settings, Mapping):
            raise ModelSourceError("SglangModel requires the 'isoexec' json_model_override_args entry")
        source = ModelSource.from_dict(settings.get("model_source"))
        raw = settings.get("raw_model_config")
        if not isinstance(raw, Mapping):
            raise ModelSourceError("SglangModel requires isoexec.raw_model_config")
        # Targeted installs, as on the vLLM engine, before model weights and cache pools are allocated.
        # The autotune guard returns stack reservations made by losing Triton autotune candidates.
        install_autotune_guard()
        pin_fp32_ieee()
        install_arch_impls()
        # The trainer's GEMM provider (the segment-tree GEMM over the vendored Triton kernel), installed before
        # capture and binding as the vLLM engine does (runtimes/vllm/factory.py); the census only feeds the
        # coverage banner.
        from isoexec.ops.mm import mm_shapes
        from isoexec.ops.mm.segtree import install_mm_segtree
        from isoexec.runtimes.trainer_installs import model_gemm_census

        mm_shapes.set_live_context(census=model_gemm_census(source, raw), tp=1, etp=1, side="ENGINE")
        author = source.build_meta(raw).eval()
        has_moe = any(isinstance(module, MoE) for module in author.modules())
        install_mm_segtree()
        if torch.cuda.is_initialized():
            # The self-checks run before SGLang profiles memory; hand their blocks back to the driver now.
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        if has_moe:
            from isoexec.ops.moe import moe_batch_invariant

            moe_batch_invariant._install_moe_matmul_invariance()
        examples = text_inputs(author, device=torch.device("cuda", torch.cuda.current_device()),
                               max_tokens=int(settings["capture_max_tokens"]), profile="engine")
        execution_graph = capture(author, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes,
                                  root_layouts=examples.root_layouts, seq=examples.seq)
        pp = get_pp_group()
        count, stages = len(execution_graph.layers), pp.world_size
        assignments = tuple(get_pp_indices(count, rank, stages) for rank in range(stages))
        definition = define_stage(execution_graph, assignments, pp_rank=pp.rank_in_group)
        patches.install()
        get_text = getattr(config, "get_text_config", None)
        super().__init__(definition, source=source, hf_config=source.build_config(raw),
                         text_config=get_text() if callable(get_text) else config,
                         stage_layers=assignments[pp.rank_in_group], settings=dict(settings))
        print(f"[ISOEXEC-SGLANG] SglangModel built: {self.describe()}", flush=True)


#: SGLang's registry reads this attribute from every submodule of the external package.
EntryClass = [SglangModel]
