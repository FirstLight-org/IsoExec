"""The op-table face of gqa_sm100_90: implementation identities and the two host cores
(``ops/attention/hetero_attn/seam.py`` holds the code both sides share).

``trainer_core`` is what ``attention.core.gqa`` resolves to on the trainer; ``paged_core`` is the engine's call
over its paged KV cache (``runtimes/vllm/bindings.py``). The paged core reads the cache in place -- whole key
tiles by TMA through the block table, lengths on the device, capturable in a CUDA graph -- when a page holds
whole key tiles, so the CUSTOM backend (``ops/attention/varlen_backend.py``) is told ``PAGE_MULTIPLE`` and the
token-major ``KV_CACHE_LAYOUTS``. A cache with any other page still runs (gathered onto dense rectangles on the
host; not capturable).
"""

from __future__ import annotations

from isoexec.ops.attention import hetero_recipe as recipe
from isoexec.ops.attention.hetero_attn.seam import Seam

from .spec import OP_CLASS, PAGED_IMPL, TRAINER_IMPL

__all__ = ["KV_CACHE_LAYOUTS", "PAGED_IMPL", "PAGE_MULTIPLE", "SEAM", "TRAINER_IMPL", "install", "paged_core",
           "reserve_paged_workspace", "trainer_core"]

#: A page must hold whole key tiles for the kernels to read the cache in place.
PAGE_MULTIPLE = recipe.PAGE_MULTIPLE

#: vLLM KV-cache layouts (``vllm.v1.kv_cache_layout.KVCacheLayout`` names) whose per-layer K/V view the kernels
#: read in place: token-major pages (one TMA descriptor over (feature, kv head, token-in-page, block)).
KV_CACHE_LAYOUTS = ("LBNHC",)

SEAM = Seam(OP_CLASS)

trainer_core = SEAM.trainer_core
paged_core = SEAM.paged_core
reserve_paged_workspace = SEAM.reserve_paged_workspace
install = SEAM.install
