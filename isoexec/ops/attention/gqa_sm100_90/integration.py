"""The op-table face of gqa_sm100_90: implementation identities and the two host cores
(``ops/attention/hetero_attn/seam.py`` holds the code both sides share).

``trainer_core`` is what ``attention.core.gqa`` resolves to on the trainer; ``paged_core`` is the engine's call
over its paged KV cache (``runtimes/vllm/bindings.py``). The paged core reads any page size and either vLLM
cache layout (it gathers tokens through the block table), so it declares no ``PAGE_MULTIPLE`` or
``KV_CACHE_LAYOUTS``. It plans on the host: no CUDA-graph capture.
"""

from __future__ import annotations

from isoexec.ops.attention.hetero_attn.seam import Seam

from .spec import OP_CLASS, PAGED_IMPL, TRAINER_IMPL

__all__ = ["PAGED_IMPL", "SEAM", "TRAINER_IMPL", "install", "paged_core", "reserve_paged_workspace", "trainer_core"]

SEAM = Seam(OP_CLASS)

trainer_core = SEAM.trainer_core
paged_core = SEAM.paged_core
reserve_paged_workspace = SEAM.reserve_paged_workspace
install = SEAM.install
