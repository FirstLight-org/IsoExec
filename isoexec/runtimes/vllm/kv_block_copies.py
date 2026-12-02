"""Copy-on-write KV cache block copies through vLLM's own copy, with a bounded temporary.

vLLM applies a step's prefix-cache copy-on-write pairs with ``blocks[dst] = blocks[src]``, which first gathers every
source block into one temporary. A block of a block-outermost arena spans every layer view placed in it, so the
temporary is (pairs x block stride): a GRPO wave whose siblings hit one prompt checkpoint in each of 34 KDA groups
asks for gigabytes in the middle of serving. Here vLLM's own ``copy_kv_cache_blocks_inplace`` runs over consecutive
chunks of the step's pairs, each with a temporary of at most ``CHUNK_BYTES``. The copied bytes are vLLM's. When a
destination is also a source of the step or appears twice (a chain, which the block pool does not produce), one
unchunked call keeps the stock read-all-then-write semantics.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch

#: Largest gathered temporary of one chunk (vLLM's copy allocates pairs x scheduler block stride).
CHUNK_BYTES = 256 << 20


def block_stride(kv_caches: Sequence[torch.Tensor], num_blocks: int) -> int:
    """Bytes of the largest scheduler block among ``kv_caches``: what vLLM's copy gathers per pair."""
    stride = 0
    for cache in kv_caches:
        kernel_blocks_per_block = cache.shape[0] // num_blocks
        stride = max(stride, cache.stride(0) * cache.element_size() * kernel_blocks_per_block)
    return stride


def copy_kv_cache_blocks_inplace(
    kv_caches: Iterable[torch.Tensor],
    num_blocks: int,
    kv_cache_block_copies: Sequence,
    *,
    stock=None,
    chunk_bytes: int = CHUNK_BYTES,
) -> None:
    """``vllm.v1.worker.utils.copy_kv_cache_blocks_inplace`` over chunks of pairs whose temporary fits ``chunk_bytes``."""
    if not kv_cache_block_copies:
        return
    if stock is None:
        from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace as stock
    kv_caches = list(kv_caches)
    pairs = list(kv_cache_block_copies)
    src = {int(p[0]) for p in pairs}
    dst = [int(p[1]) for p in pairs]
    per_chunk = max(1, chunk_bytes // max(1, block_stride(kv_caches, num_blocks)))
    if len(pairs) <= per_chunk or len(set(dst)) != len(dst) or src.intersection(dst):
        return stock(kv_caches, num_blocks, pairs)
    for start in range(0, len(pairs), per_chunk):
        stock(kv_caches, num_blocks, pairs[start:start + per_chunk])


def install() -> bool:
    """Route vLLM's worker copy-on-write call sites (Model Runner V1 and V2) through the chunked copy. A runner module
    imported later binds the replaced name; one already imported is rebound here."""
    import os
    import sys

    from vllm.v1.worker import utils

    stock = getattr(utils.copy_kv_cache_blocks_inplace, "_isoexec_stock", utils.copy_kv_cache_blocks_inplace)

    def copy(kv_caches, num_blocks, kv_cache_block_copies):
        if kv_cache_block_copies and not copy.reported:
            copy.reported = True
            print(f"[ISOEXEC-KV-COPY] pid={os.getpid()} vLLM copy-on-write in chunks of at most {CHUNK_BYTES >> 20} MiB, "
                  f"first step {len(kv_cache_block_copies)} block pairs", flush=True)
        return copy_kv_cache_blocks_inplace(kv_caches, num_blocks, kv_cache_block_copies, stock=stock)

    copy.reported = False
    copy._isoexec_stock = stock
    utils.copy_kv_cache_blocks_inplace = copy
    for name in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner"):
        module = sys.modules.get(name)
        if module is not None and getattr(module, "copy_kv_cache_blocks_inplace", None) is not None:
            module.copy_kv_cache_blocks_inplace = copy
    return True


__all__ = ["CHUNK_BYTES", "block_stride", "copy_kv_cache_blocks_inplace", "install"]
