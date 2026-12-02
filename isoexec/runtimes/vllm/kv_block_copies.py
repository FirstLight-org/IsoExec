"""Copy-on-write KV cache block copies without a gathered temporary.

vLLM applies a step's prefix-cache copy-on-write pairs with ``blocks[dst] = blocks[src]``, which first gathers every
source block into one temporary. A block of a block-outermost arena spans every layer view placed in it, so the
temporary is (pairs x block stride): a GRPO wave whose siblings hit one prompt checkpoint in each of 34 KDA groups
asks for gigabytes in the middle of serving. Here each (source, destination) pair is copied in place by one launch
over all pairs, which reads every source byte before any destination byte of its pair is written. The copied bytes are
the same. When a destination is also a source of the step (a chain, which the block pool does not produce) or appears
twice, the gathered stock copy keeps its read-all-then-write semantics.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch

_KERNEL = None
_TILE_WORDS = 1 << 15


def _kernel():
    global _KERNEL
    if _KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def copy_block_rows(base, pairs, row_words, stride_words, offset_words, TILE: tl.constexpr,
                            BLOCK: tl.constexpr):
            pair = tl.program_id(0)
            start = tl.program_id(1).to(tl.int64) * TILE
            src = tl.load(pairs + 2 * pair).to(tl.int64) * stride_words + offset_words
            dst = tl.load(pairs + 2 * pair + 1).to(tl.int64) * stride_words + offset_words
            end = tl.minimum(start + TILE, row_words)
            lanes = tl.arange(0, BLOCK)
            for i in range(start, end, BLOCK):
                mask = i + lanes < end
                tl.store(base + dst + i + lanes, tl.load(base + src + i + lanes, mask=mask), mask=mask)

        _KERNEL = copy_block_rows
    return _KERNEL


def _launch(flat: torch.Tensor, pairs: torch.Tensor, row_bytes: int, stride_bytes: int, offset_bytes: int) -> None:
    """Copy ``row_bytes`` at ``offset + src * stride`` to ``offset + dst * stride`` for every pair, in place."""
    word = 8 if (row_bytes | stride_bytes | offset_bytes | flat.data_ptr()) % 8 == 0 else 1
    base = flat.view(torch.int64) if word == 8 else flat
    rows = row_bytes // word
    tiles = -(-rows // _TILE_WORDS)
    _kernel()[(pairs.shape[0], tiles)](base, pairs, rows, stride_bytes // word, offset_bytes // word,
                                       TILE=_TILE_WORDS, BLOCK=1024, num_warps=4)


def _byte_view(storage) -> torch.Tensor:
    flat = torch.empty(0, dtype=torch.uint8, device=storage.device)
    flat.set_(storage)
    return flat


def copy_kv_cache_blocks_inplace(
    kv_caches: Iterable[torch.Tensor],
    num_blocks: int,
    kv_cache_block_copies: Sequence,
    *,
    fallback=None,
    _warm_up: bool = False,
) -> None:
    """``vllm.v1.worker.utils.copy_kv_cache_blocks_inplace`` (same views, same deduplication, same bytes) without
    materializing the source blocks."""
    if not kv_cache_block_copies:
        return
    indices_np = np.array(kv_cache_block_copies, dtype=np.int64).reshape(-1, 2)
    src_ids, dst_ids = indices_np[:, 0].tolist(), indices_np[:, 1].tolist()
    if not _warm_up and (len(set(dst_ids)) != len(dst_ids) or set(dst_ids) & set(src_ids)):
        if fallback is None:
            from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace as fallback
        return fallback(kv_caches, num_blocks, kv_cache_block_copies)
    from vllm.utils.torch_utils import async_tensor_h2d

    pairs: torch.Tensor | None = None
    seen: set[tuple[torch.device, int]] = set()
    copied_storages: set[tuple[torch.device, int]] = set()
    for cache in kv_caches:
        key = (cache.device, cache.data_ptr())
        if key in seen:
            continue
        seen.add(key)
        if pairs is None:
            pairs = async_tensor_h2d(indices_np, device=cache.device)
        kernel_blocks_per_block, remainder = divmod(cache.shape[0], num_blocks)
        assert remainder == 0, f"{cache.shape[0]} kernel blocks not divisible by {num_blocks} scheduler blocks"
        storage = cache.untyped_storage()
        storage_key = (cache.device, storage.data_ptr())
        scheduler_block_stride = cache.stride(0) * cache.element_size() * kernel_blocks_per_block
        if storage.nbytes() == num_blocks * scheduler_block_stride:
            if storage_key in copied_storages:
                continue
            copied_storages.add(storage_key)
            _launch(_byte_view(storage), pairs, scheduler_block_stride, scheduler_block_stride, 0)
            continue
        blocks = cache.unflatten(0, (num_blocks, kernel_blocks_per_block))
        if blocks[0].is_contiguous():
            row_bytes = blocks[0].numel() * cache.element_size()
            _launch(_byte_view(storage), pairs, row_bytes, blocks.stride(0) * cache.element_size(),
                    cache.storage_offset() * cache.element_size())
        else:   # a block that is not one byte range: the stock gather, one block at a time
            for src, dst in zip(src_ids, dst_ids):
                blocks[dst] = blocks[src]


def warm_up(kv_caches: Iterable[torch.Tensor], num_blocks: int) -> None:
    """Compile the copy for this worker's cache views before serving: the null block copied onto itself, through
    every launch a real step makes (same views, strides and offsets, so the same kernel specialization). Block 0 is
    vLLM's null block, never a request's, and a copy onto itself leaves its bytes as they are."""
    kv_caches = [cache for cache in kv_caches if isinstance(cache, torch.Tensor) and cache.is_cuda]
    if kv_caches and num_blocks > 0:
        copy_kv_cache_blocks_inplace(kv_caches, num_blocks, [(0, 0)], _warm_up=True)


def install() -> bool:
    """Route vLLM's worker copy-on-write call sites (Model Runner V1 and V2) through this copy. A runner module
    imported later binds the replaced name; one already imported is rebound here."""
    import os
    import sys

    from vllm.v1.worker import utils

    stock = getattr(utils.copy_kv_cache_blocks_inplace, "_isoexec_stock", utils.copy_kv_cache_blocks_inplace)

    def copy(kv_caches, num_blocks, kv_cache_block_copies):
        if kv_cache_block_copies and not copy.reported:
            copy.reported = True
            print(f"[ISOEXEC-KV-COPY] pid={os.getpid()} in-place copy-on-write, first step {len(kv_cache_block_copies)} "
                  f"block pairs", flush=True)
        return copy_kv_cache_blocks_inplace(kv_caches, num_blocks, kv_cache_block_copies, fallback=stock)

    copy.reported = False

    copy._isoexec_stock = stock
    utils.copy_kv_cache_blocks_inplace = copy
    for name in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner"):
        module = sys.modules.get(name)
        if module is not None and getattr(module, "copy_kv_cache_blocks_inplace", None) is not None:
            module.copy_kv_cache_blocks_inplace = copy

    # vLLM's worker kernel warm-up runs before its JIT monitor starts; the copy compiles there, like the KV-block
    # zeroing kernel vLLM warms in the same place.
    from vllm.model_executor.warmup import kernel_warmup as warmup_module

    stock_warmup = getattr(warmup_module.kernel_warmup, "_isoexec_stock", warmup_module.kernel_warmup)

    def kernel_warmup(worker, *args, **kwargs):
        result = stock_warmup(worker, *args, **kwargs)
        runner = getattr(worker, "model_runner", None)
        config = getattr(runner, "kv_cache_config", None)
        if runner is not None and config is not None:
            warm_up(getattr(runner, "kv_caches", ()) or (), config.num_blocks)
        return result

    kernel_warmup._isoexec_stock = stock_warmup
    warmup_module.kernel_warmup = kernel_warmup
    worker_module = sys.modules.get("vllm.v1.worker.gpu_worker")
    if worker_module is not None and getattr(worker_module, "kernel_warmup", None) is not None:
        worker_module.kernel_warmup = kernel_warmup
    return True


__all__ = ["copy_kv_cache_blocks_inplace", "install", "warm_up"]
