"""Stream registered Megatron weights to native vLLM logical names (vLLM's WeightSource contract).

Framework-neutral: the verl and SkyRL integrations both import it from here. The stream itself is
``isoexec.runtimes.megatron.weight_source.MegatronWeightSource``, which imports no engine; this module adapts
its metadata to vLLM's ``ParamMeta``."""

from __future__ import annotations

from functools import cached_property

from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

from isoexec.runtimes.megatron.weight_source import (  # noqa: F401 -- the helpers stay importable from here
    MegatronWeightSource,
    _held_experts,
    _held_ids,
    _local,
    _local_meta,
)


class IsoExecWeightSource(MegatronWeightSource, WeightSource):
    """``MegatronWeightSource`` under vLLM 0.33's ``WeightSource`` contract: ``metadata`` is a list of
    ``ParamMeta`` and ``iter_full()`` yields the same logical names, order, dtypes and shapes."""

    @cached_property
    def metadata(self) -> list[ParamMeta]:
        """Describe the complete stream without copying parameter data.

        vLLM 0.33 requires a cached property: engines read it every round, and the stream's names,
        dtypes and shapes are fixed for the model's life. With PP > 1 the first read is a collective
        over the PP group."""
        return [ParamMeta(name, dtype, shape) for name, dtype, shape in MegatronWeightSource.metadata.func(self)]


__all__ = ["IsoExecWeightSource"]
