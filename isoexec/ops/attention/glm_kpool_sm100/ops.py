"""SM100 GLM pooled selector (``dsa.glm_kpool_nope.select``, recipe ``sm100_glm_kpool_select_v2``).

The numerical program is README.md section 2; the attention over its lists is ``absorbed.py``. Torch glue here is
limited to: validation, the mask's (first, count) extent, exact dtype upcasts (bf16/fp32 -> fp32 of
the position bias and head weights), allocation and the autograd plumbing. All arithmetic of the
op runs in this package's kernels.
"""

from __future__ import annotations

import torch

from ._extension import extension
from .schedule import KCAP
from .spec import D_IDX, H_IDX


# ------------------------------------------------------------------------------------------------
# masks
# ------------------------------------------------------------------------------------------------
def mask_extent(mask: torch.Tensor, *, check: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """``(first, count)`` int32 [B] of a contiguous valid span per row (left/right padding).

    ``check`` refuses internal padding gaps like the reference does (one host synchronization);
    pass ``check=False`` on a capture-safe path whose masks are known to be contiguous.
    """
    if mask.dtype != torch.bool or mask.ndim != 2:
        raise ValueError("mask must be a bool [batch, time] tensor")
    b, t = mask.shape
    count = mask.sum(-1, dtype=torch.int32)
    first = torch.where(count > 0, mask.int().argmax(-1).int(), torch.full_like(count, t))
    if check and t:
        pos = torch.arange(t, device=mask.device)
        span = (pos[None] >= first[:, None]) & (pos[None] < (first + count)[:, None])
        if not torch.equal(span, mask):
            raise ValueError("pooled GLM indexing supports contiguous valid tokens, not internal padding gaps")
    return first.contiguous(), count.contiguous()


# ------------------------------------------------------------------------------------------------
# selector
# ------------------------------------------------------------------------------------------------
def _sel():
    return extension("selector")


def pool_keys(k, gate, ape, first, count, pool_size):
    """Pooled keys ``[B, Tk // P, 128]`` bf16 (rows past a row's complete pools are unwritten)."""
    return _sel().pool(k.contiguous(), gate.contiguous(), ape.float().contiguous(), first, count, int(pool_size))


def pool_update(pooled, k, gate, ape, first, count, pool_from, pool_size):
    """Incremental pooled-key cache: fill pools ``[pool_from[b], count[b] // P)`` of ``pooled``
    ([B, >= Tk/P, 128] bf16) in place -- each pool the same per-pool program as ``pool_keys``, so a cache
    grown pool by pool equals the full computation bit for bit."""
    _sel().pool_update(pooled, k.contiguous(), gate.contiguous(), ape.float().contiguous(), first, count,
                       pool_from.to(torch.int32).contiguous(), int(pool_size))
    return pooled


def pool_scores(q, weights, pooled, first, count, tk, pool_size, *, cfg=None, kv_len=None, block_table=None, page=0):
    """fp32 ``[B, Tq, Tk // P]``; entries at or past a query's visible complete pools are unwritten."""
    d, h = q.shape[-1], q.shape[-2]
    # bf16 index weights are read as bf16 by the kernel (its exact fp32 widening): no separate cast launch.
    w = weights if weights.dtype == torch.bfloat16 and cfg is None else weights.float()
    args = (q.contiguous(), w.contiguous(), pooled, first, count, int(tk), int(pool_size),
            float(d ** -0.5), float(h ** -0.5))
    if cfg is None:
        return _sel().score(*args, kv_len, block_table, int(page))
    return _sel().score_cfg(*args, int(cfg))


def topk_table(scores, first, count, tk, pool_size, topk, lists=None, list_stride=0, kv_len=None, block_table=None, page=0):
    return _sel().topk_table(scores, first, count, int(tk), int(pool_size), int(topk), lists, int(list_stride), kv_len,
                             block_table, int(page))


def glm_kpool_select(q, k, gate, ape, weights, mask=None, *, topk, pool_size, check=True, first=None, count=None,
                     pooled=None, abs_list_stride=None, kv_len=None):
    """int32 ``[B, Tq, topk + P - 1]`` pooled selection table (README section 2).

    ``abs_list_stride`` (engine decode): also return the ABS program's canonical lists int32
    ``[B, Tq, KCAP]`` with global latent rows ``b * abs_list_stride + position`` -- written by the top-k
    kernel itself, equal to ``absorbed.canon_lists`` of the table (README section 3); returns
    ``(table, lists)``.

    ``kv_len`` (CUDA-graph decode): device int32 [B], each row's key count; ``k`` / ``gate`` / ``pooled`` may then be
    capacity buffers (query i sits at ``kv_len[b] - Tq + i``; nothing reads the host shape for positions). Same kernel
    arithmetic: ``kv_len == Tk`` gives the same table bit for bit. Pass ``first`` / ``count`` (capture-safe).

    ``q`` [B,Tq,32,128] bf16, ``k``/``gate`` [B,Tk,128] bf16 (``k`` after the indexer LayerNorm),
    ``ape`` [P,128], ``weights`` [B,Tq,32] (the raw ``weights_proj`` output; the kernel applies
    ``Hidx**-0.5``), ``mask`` [B,Tk] bool over keys. Query ``i`` sits at key position
    ``Tk - Tq + i`` (prefill: Tq == Tk; decode: Tq == 1). No gradient flows (upstream no-grad).
    """
    if q.ndim != 4 or q.shape[-2:] != (H_IDX, D_IDX):
        raise ValueError(f"indexer Q must be [B,T,{H_IDX},{D_IDX}] (GLM-5.3-Flash geometry)")
    b, tq = q.shape[:2]
    tk = k.shape[1]
    if k.shape != (b, tk, D_IDX) or gate.shape != k.shape or weights.shape != (b, tq, H_IDX):
        raise ValueError("indexer K/gate must be [B,Tk,128] and weights [B,Tq,32]")
    if tq > tk or tq == 0:
        raise ValueError("queries must be the last Tq of the Tk key positions")
    if topk <= 0 or topk % pool_size or topk // pool_size > 512:
        raise ValueError("index_topk must be a positive multiple of the pool size with topk/P <= 512")
    if any(x.dtype != torch.bfloat16 for x in (q, k, gate)):
        raise TypeError("the native selector consumes bf16 Q, K and gate (GLM's key dtype)")
    if first is None:
        if mask is None:
            mask = torch.ones(b, tk, device=q.device, dtype=torch.bool)
        first, count = mask_extent(mask, check=check)
    with torch.no_grad():
        if pooled is None:       # else: the caller's incrementally maintained cache (``pool_update``)
            pooled = pool_keys(k, gate, ape, first, count, pool_size)
        scores = pool_scores(q, weights, pooled, first, count, tk, pool_size, kv_len=kv_len)
        if abs_list_stride is None:
            return topk_table(scores, first, count, tk, pool_size, topk, kv_len=kv_len)
        lists = torch.empty((b, tq, KCAP), dtype=torch.int32, device=q.device)
        return topk_table(scores, first, count, tk, pool_size, topk, lists, abs_list_stride, kv_len), lists


__all__ = ["glm_kpool_select", "mask_extent", "pool_keys", "pool_scores", "pool_update", "topk_table"]
