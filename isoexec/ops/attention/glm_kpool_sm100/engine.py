"""Engine-facing paged caches and steps for GLM-5.3 pooled sparse attention (README section 4).

Layout: one block table per request (int32 ``[R, max_blocks]``, device tensor), ``PAGE = 64`` tokens per block (the
page of vLLM's sparse-MLA backends). Every token-keyed cache shares it:

* ``latent``  the attention operand: bf16 ``[blocks, 64, 512]`` or the V4.1 fp8 cache uint8 ``[blocks, 64, 528]``
* ``k``, ``gate``  the indexer key (after its LayerNorm) and gate, bf16 ``[blocks, 64, 128]`` each
* ``pooled``  the pooled keys, bf16 ``[blocks, 16, 128]`` (block b holds the pools of block b's 64 tokens)

Every kernel reads and writes through the block table (address translation only), so each relation of the
contiguous path holds bit for bit on the paged one. One step serves prefill chunks and decode rows alike:
``write`` (the new tokens) -> ``update_pools`` -> ``select`` -> ``abs_attention``; block tables, positions and lengths
are device tensors, so the step is CUDA-graph capturable. There is one attention program, hence no per-token state
beyond the caches above.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import absorbed as ab
from . import ops
from .spec import D_IDX, D_LAT, POOL, TOPK

PAGE = 64


@dataclass
class PagedCache:
    latent: torch.Tensor
    k: torch.Tensor
    gate: torch.Tensor
    pooled: torch.Tensor

    @property
    def fp8(self) -> bool:
        return self.latent.dtype == torch.uint8

    @property
    def num_blocks(self) -> int:
        return self.latent.shape[0]

    def latent_rows(self):
        """The latent cache as the leaf reads it: bf16 ``[blocks * 64, 512]`` or the fp8 records."""
        if self.fp8 or self.latent.is_contiguous():
            return self.latent if self.fp8 else self.latent.view(-1, D_LAT)
        pitch = self.latent.stride(0) // D_LAT
        count = (self.num_blocks - 1) * pitch + PAGE
        return self.latent.as_strided((count, D_LAT), (D_LAT, 1))


def block_shapes(fp8: bool):
    """Per-block token count, channel count and dtype in each sparse cache tensor."""
    return {
        "latent": (PAGE, ab.FP8_BYTES if fp8 else D_LAT, torch.uint8 if fp8 else torch.bfloat16),
        "k": (PAGE, D_IDX, torch.bfloat16),
        "gate": (PAGE, D_IDX, torch.bfloat16),
        "pooled": (PAGE // POOL, D_IDX, torch.bfloat16),
    }


def allocate(num_blocks: int, *, fp8: bool = False, device="cuda") -> PagedCache:
    return PagedCache(**{name: torch.zeros(num_blocks, rows, channels, dtype=dtype, device=device)
                        for name, (rows, channels, dtype) in block_shapes(fp8).items()})


def bind(cache_layers, *, fp8: bool, interleaved=False) -> PagedCache | None:
    """Alias compact pages. Native hybrid placement also permits an interleaved BF16 block pitch."""
    numbers = {layer.kv_cache.shape[0] for layer in cache_layers.values()}
    if len(numbers) != 1:
        raise ValueError("sparse cache tensors have different numbers of physical blocks")
    blocks, = numbers
    result = {}
    for name, (rows, channels, dtype) in block_shapes(fp8).items():
        raw = cache_layers[name].kv_cache
        if raw.dtype != torch.uint8 or raw.numel() != blocks * rows * channels * dtype.itemsize:
            raise ValueError(f"unexpected storage for sparse cache {name}: {raw.shape}, {raw.dtype}")
        if not raw.is_contiguous():
            if not interleaved:
                return None
            if fp8:
                raise ValueError("interleaved sparse cache requires BF16")
            if raw.stride(0) % (channels * dtype.itemsize):
                raise ValueError(f"interleaved {name} block pitch must be a whole number of {channels}-element rows")
        result[name] = raw.view(blocks, -1).view(dtype).view(blocks, rows, channels)
    return PagedCache(**result)


def cache_rows(block_table: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """int64 cache rows of logical ``positions`` [R] for block-table rows ``block_table`` [R, max_blocks]."""
    pos = positions.long()
    blk = torch.gather(block_table.long(), 1, (pos // PAGE).unsqueeze(1)).squeeze(1)
    return blk * PAGE + pos % PAGE


def write(cache: PagedCache, block_table, positions, *, latent=None, k=None, gate=None):
    """Append tokens: row r of each operand goes to logical position ``positions[r]`` of block-table row
    ``block_table[r]``. The fp8 latent is quantized per token (the bytes do not depend on the batch). Capture-safe."""
    if not cache.latent.is_contiguous():
        # Pages of other layers interleave: one launch translates each token through the block table and copies
        # its three rows (the same bytes the compact path's three copies store).
        if cache.fp8 or latent is None or k is None or gate is None:
            raise ValueError("interleaved sparse caches take the bf16 latent, key and gate of every token together")
        ops._sel().write_paged(cache.latent, cache.k, cache.gate, block_table, positions.contiguous(),
                               latent.to(torch.bfloat16).contiguous(), k.contiguous(), gate.contiguous(), PAGE)
        return
    rows = cache_rows(block_table, positions)
    if latent is not None:
        if cache.fp8:
            cache.latent.view(-1, ab.FP8_BYTES).index_copy_(0, rows, ab.quantize_latent(latent))
        else:
            cache.latent.view(-1, D_LAT).index_copy_(0, rows, latent.to(torch.bfloat16))
    if k is not None:
        cache.k.view(-1, D_IDX).index_copy_(0, rows, k)
    if gate is not None:
        cache.gate.view(-1, D_IDX).index_copy_(0, rows, gate)


def write_rows(cache: PagedCache, rows, latent, k, gate):
    """Append one step's tokens at precomputed int64 cache ``rows``: the three copies of the bf16 latent and the
    indexer key and gate in one launch (pure copies, the same bytes)."""
    if cache.fp8:
        raise ValueError("write_rows serves the bf16 latent cache")
    if not cache.latent.is_contiguous():
        raise ValueError("write_rows serves compact pages; interleaved caches are written through the block table")
    ops._sel().write_rows(cache.latent.view(-1, D_LAT), cache.k.view(-1, D_IDX), cache.gate.view(-1, D_IDX), rows,
                          latent.contiguous(), k.contiguous(), gate.contiguous())


def update_pools(cache: PagedCache, ape, block_table, count, pool_from, *, pool_size=POOL, zeros=None):
    """Pools ``[pool_from[r], count[r] // P)`` of row r into the paged pooled cache (the same per-pool program as
    ``ops.pool_keys``). ``count`` = the row's key count (engine rows start at position 0). ``zeros``: an int32 zero
    vector shaped like ``count`` a caller may share."""
    if zeros is None:
        zeros = torch.zeros_like(count, dtype=torch.int32)
    ops._sel().pool_paged(cache.pooled, cache.k, cache.gate, ape.float().contiguous(), zeros,
                          count.to(torch.int32).contiguous(), pool_from.to(torch.int32).contiguous(), int(pool_size),
                          block_table, PAGE)


def select(q_idx, w_idx, cache: PagedCache, block_table, kv_len, *, topk=TOPK, pool_size=POOL, first=None):
    """``(table [R, Tq, S] logical positions, lists [R, Tq, KCAP] cache rows)``: the selector over the paged pooled
    cache (query i of row r at ``kv_len[r] - Tq + i``) with the member lists from the top-k kernel. Capture-safe."""
    r = q_idx.shape[0]
    if first is None:       # a caller may share one zero vector across layers
        first = torch.zeros(r, dtype=torch.int32, device=q_idx.device)
    count = kv_len.to(torch.int32).contiguous()
    tk = block_table.shape[1] * PAGE
    with torch.no_grad():
        scores = ops.pool_scores(q_idx, w_idx, cache.pooled, first, count, tk, pool_size, kv_len=count,
                                 block_table=block_table, page=PAGE)
        lists = torch.empty((r, q_idx.shape[1], ab.KCAP), dtype=torch.int32, device=q_idx.device)
        table = ops.topk_table(scores, first, count, tk, pool_size, topk, lists, 0, count, block_table, PAGE)
    return table, lists


def latent_pitch(cache: PagedCache) -> int:
    """Latent rows between consecutive physical blocks: ``PAGE`` for compact pages."""
    return PAGE if cache.fp8 or cache.latent.is_contiguous() else cache.latent.stride(0) // D_LAT


def causal_members(block_table, positions, pitch=PAGE):
    """Physical ABS list for zero-based causal rows whose page-table capacity is at most TOPK: stored latent rows of
    blocks ``pitch`` rows apart."""
    return ops._sel().causal_members(positions.to(torch.int32).contiguous(), block_table, PAGE, TOPK, ab.KCAP,
                                     -1 if pitch == PAGE else int(pitch))


def abs_attention(q, cache: PagedCache, weight, lists, *, max_members=None, member_lengths=None, stored=False):
    """Attention rows over the paged latent: ``q`` [R, H, 256], ``lists`` [R, KCAP] from ``select`` (compact page
    rows), or stored latent rows (``stored``, e.g. ``causal_members`` at the cache's pitch)."""
    if not stored and not cache.latent.is_contiguous():
        pitch = cache.latent.stride(0) // D_LAT
        # Logical members stay in canonical order. A negative member remains padding.
        lists = torch.where(lists >= 0, lists // PAGE * pitch + lists % PAGE, -1)
    return ab.glm_abs_decode(q.contiguous(), cache.latent_rows(), weight, lists.reshape(q.shape[0], ab.KCAP),
                             max_members=max_members, member_lengths=member_lengths)


def step_rows(block_tables, req, positions, pool_from):
    """The call's index tensors that depend only on its request structure (every sparse layer of one engine step
    shares them): ``(bt_rows, cache_rows, kv_len, pool counts, pool_from int32, int32 zeros [N], int32 zeros [R],
    positions int32)``."""
    bt_rows = block_tables.index_select(0, req.long())
    rows = cache_rows(bt_rows, positions)
    n = block_tables.shape[0]
    count = torch.zeros(n, dtype=torch.int32, device=positions.device)
    kv_len = (positions + 1).to(torch.int32).contiguous()
    count.scatter_reduce_(0, req.long(), kv_len, reduce="amax", include_self=True)
    pool_from32 = pool_from.to(torch.int32).contiguous()
    counts = torch.where(count > 0, count, pool_from32 * POOL).contiguous()
    return (bt_rows, rows, kv_len, counts, pool_from32, torch.zeros_like(counts),
            torch.zeros(positions.shape[0], dtype=torch.int32, device=positions.device),
            positions.to(torch.int32).contiguous())


def step(cache: PagedCache, ape, weight, block_tables, req, positions, q, q_idx, w_idx, latent, k, gate, pool_from, *,
         short_members=False, memo=None):
    """One engine call for any mix of prefill-chunk rows and decode rows of many requests.

    Row r is the token at logical position ``positions[r]`` of request ``req[r]`` (a request's rows ascending and
    contiguous in the call); ``pool_from`` int32 [N]: pools of each request already in the cache. Appends the rows'
    tokens, completes the pools, selects and attends. Returns ``out`` [R, H, 256]. Each row's bits are a function of
    its own request's tokens only. ``memo``: a dict owned by ONE engine step (the same block tables, rows, positions
    and pools for every call with it): :func:`step_rows` is evaluated once per step instead of once per layer."""
    derived = None if memo is None else memo.get("glm_kpool.step_rows")
    if derived is None:
        derived = step_rows(block_tables, req, positions, pool_from)
        if memo is not None:
            memo["glm_kpool.step_rows"] = derived
    bt_rows, rows, kv_len, counts, pool_from32, zeros_n, zeros_r, pos32 = derived
    if cache.fp8 or not cache.latent.is_contiguous():
        write(cache, bt_rows, positions, latent=latent, k=k, gate=gate)
    else:   # the three row copies in one launch (the same bytes)
        write_rows(cache, rows, latent.to(torch.bfloat16), k, gate)
    update_pools(cache, ape, block_tables, counts, pool_from32, zeros=zeros_n)
    if short_members:
        members = causal_members(bt_rows, pos32, latent_pitch(cache))
    else:
        _, lists = select(q_idx.unsqueeze(1), w_idx.unsqueeze(1), cache, bt_rows, kv_len, first=zeros_r)
        members = lists[:, 0]
    # The physical page-table width bounds each request across every replay, including prefix hits.
    return abs_attention(q, cache, weight, members, max_members=block_tables.shape[1] * PAGE,
                         member_lengths=kv_len if short_members and not cache.fp8 else None, stored=short_members)


__all__ = ["PAGE", "PagedCache", "abs_attention", "allocate", "cache_rows", "latent_pitch", "select", "step",
           "step_rows", "update_pools", "write", "write_rows"]
