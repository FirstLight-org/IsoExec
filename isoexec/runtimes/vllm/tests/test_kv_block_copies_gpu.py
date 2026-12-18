"""Prefix-cache copy-on-write block copies: vLLM's own copy over chunks of pairs, with a bounded temporary."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("vllm")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")


def _pairs(num_blocks, count, seed):
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(num_blocks - 1, generator=g) + 1
    sources = order[: max(1, count // 4)]
    destinations = order[len(sources): len(sources) + count]
    picks = sources[torch.randint(len(sources), (count,), generator=g)]
    return [(int(s), int(d)) for s, d in zip(picks, destinations)]


def _arena_views(num_blocks, stride, device):
    """A block-outermost arena (every view's block stride is the whole block) with three views of mixed widths."""
    arena = torch.randint(0, 256, (num_blocks, stride), dtype=torch.uint8, device=device)
    views = [arena[:, :1024].view(torch.bfloat16), arena[:, 1024:4096].view(torch.int32),
             arena[:, 4096:stride - 512]]
    return arena, views


def _layer_outer_views(num_blocks, page, device):
    """Two layer regions back to back in one storage: each view has page-sized blocks and its own offset."""
    storage = torch.randint(0, 256, (2, num_blocks, page), dtype=torch.uint8, device=device)
    return storage, [storage[0].view(torch.float32), storage[1].view(torch.float32)]


@pytest.mark.parametrize("layout", ["arena", "layer_outer"])
def test_chunked_copies_are_the_stock_bytes(layout):
    from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace as stock

    from isoexec.runtimes.vllm.kv_block_copies import block_stride, copy_kv_cache_blocks_inplace

    num_blocks = 97
    build = (lambda: _arena_views(num_blocks, 3 * 2**16 + 768, "cuda")) if layout == "arena" else (
        lambda: _layer_outer_views(num_blocks, 4096 + 64, "cuda"))
    torch.manual_seed(0)
    reference, ref_views = build()
    torch.manual_seed(0)
    candidate, cand_views = build()
    assert torch.equal(reference, candidate)
    pairs = _pairs(num_blocks, 60, 7)
    stock(ref_views, num_blocks, pairs)
    # seven pairs a chunk: nine chunks, the last one short
    copy_kv_cache_blocks_inplace(cand_views, num_blocks, pairs, chunk_bytes=7 * block_stride(cand_views, num_blocks))
    torch.cuda.synchronize()
    assert torch.equal(reference, candidate)


def test_chained_copies_keep_read_all_then_write():
    from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace as stock

    from isoexec.runtimes.vllm.kv_block_copies import copy_kv_cache_blocks_inplace

    num_blocks = 12
    torch.manual_seed(3)
    reference, ref_views = _arena_views(num_blocks, 8192, "cuda")
    candidate = reference.clone()
    cand_views = [candidate[:, :1024].view(torch.bfloat16), candidate[:, 1024:4096].view(torch.int32),
                  candidate[:, 4096:8192 - 512]]
    pairs = [(1, 2), (2, 3), (5, 6)]          # block 2 is read and written in one step
    stock(ref_views, num_blocks, pairs)
    copy_kv_cache_blocks_inplace(cand_views, num_blocks, pairs, chunk_bytes=8192)   # one pair a chunk if it chunked
    assert torch.equal(reference, candidate)


def test_chunks_bound_the_gathered_temporary():
    from isoexec.runtimes.vllm.kv_block_copies import CHUNK_BYTES, copy_kv_cache_blocks_inplace

    num_blocks, stride = 449, 3 * 2**20          # a 3 MiB block of the TP4 KDA arena
    arena = torch.zeros(num_blocks, stride, dtype=torch.uint8, device="cuda")
    arena[1:65] = torch.arange(64, device="cuda", dtype=torch.uint8)[:, None] + 1
    pairs = [(1 + i % 64, 65 + i) for i in range(384)]          # 1.125 GiB if gathered at once
    views = [arena[:, : stride // 2], arena[:, stride // 2:]]
    copy_kv_cache_blocks_inplace(views, num_blocks, pairs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    copy_kv_cache_blocks_inplace(views, num_blocks, pairs)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before <= CHUNK_BYTES + 2**20
    for i in range(384):
        assert bool((arena[65 + i] == 1 + i % 64).all())
