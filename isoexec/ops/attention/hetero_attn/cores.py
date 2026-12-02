"""IsoExec's two GQA cores over the heterogeneous class's attention kernels (either side).

``packed_fwd``  -- the trainer's call: packed THD rows over ``cu_seqlens`` (causal self-attention).
``paged_fwd``   -- the engine's call: packed query rows right-aligned to each sequence's keys in a paged cache
                   (prefill, chunked prefill, prefix-cache continuation and decode are this one call).

Both run the same thing: ``plan.plan`` groups the sequences into rectangles, each rectangle is staged densely
(queries scattered to their rows, K/V gathered, rows past a sequence's keys written as +0) and handed to
``binding.Side.attention`` at the recipe's SEG; the rows that belong to queries are scattered back. So a query
row's bits are the kernel's bits for (its query, its keys ``[0, border)``, scale, SEG) on every path.

Costs of binding kernels without per-sequence lengths or paged loads (ownership, not bits): the lengths are
read on the host (two small device-to-host copies per call, so a call cannot be captured in a CUDA graph), K/V
are copied once per rectangle, and rectangle rows that belong to no query are computed and dropped.
"""

from __future__ import annotations

import numpy as np
import torch

from isoexec.ops.attention import hetero_recipe as recipe
from isoexec.ops.attention.hetero_attn import plan as planner
from isoexec.ops.attention.hetero_attn.binding import Side, UnsupportedAttention

#: Bound on a rectangle's dense K (and V) staging buffer, in bytes.
MAX_DENSE_BYTES = 2 << 30


def _refuse_capture(where: str, q: torch.Tensor) -> None:
    if q.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"{where}: the heterogeneous class's attention plans its kernel calls from the sequence lengths on the "
            f"host, so it cannot be recorded in a CUDA graph; run the engine with cudagraph_mode NONE (the kernels "
            f"take one dense rectangle per call; per-sequence lengths inside the kernels would lift this)")


def _check(q, hk: int, dk: int, dv: int, where: str) -> None:
    if q.dim() != 3:
        raise UnsupportedAttention(f"{where}: q must be packed [T, Hq, D] (got {tuple(q.shape)})")
    try:
        recipe.check_geometry(q.shape[-1], q.shape[1], hk, dv, where=where)
    except recipe.RecipeError as exc:
        raise UnsupportedAttention(str(exc)) from None
    if dk != q.shape[-1]:
        raise UnsupportedAttention(f"{where}: K head dim {dk} differs from Q head dim {q.shape[-1]}")


def _max_cells(hk: int, d: int) -> int:
    return max(1, MAX_DENSE_BYTES // (hk * d * 2))


def _rows(rect: planner.Rect, q_start: np.ndarray, q_lens: np.ndarray):
    """Host index arrays of one rectangle: ``src`` (packed query rows, in the rectangle's sequence order) and
    ``dst`` (their flat rows in the ``[B * Sq]`` rectangle); ``identity`` when the rectangle IS a contiguous
    packed slice (every row a query, in order), so no staging copy is needed."""
    seqs = np.asarray(rect.seqs, dtype=np.int64)
    lens = q_lens[seqs]
    total = int(lens.sum())
    seq_of = np.repeat(np.arange(len(seqs), dtype=np.int64), lens)
    within = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)
    src = q_start[seqs][seq_of] + within
    dst = seq_of * rect.Sq + np.asarray(rect.row0, dtype=np.int64)[seq_of] + within
    identity = total == rect.batch * rect.Sq and bool((np.diff(src) == 1).all()) and bool(
        (dst == np.arange(total, dtype=np.int64)).all())
    return src, dst, identity


def _dev(a: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(a).to(device)


def _run(side: Side, q, rect, src, dst, identity, kd, vd, scale, out, lse_t, impl):
    """Stage the queries of one rectangle, run it, scatter ``out`` (and ``lse`` rows, if wanted) back."""
    B, Sq = rect.batch, rect.Sq
    Hq, D = q.shape[1], q.shape[2]
    if identity:
        lo = int(src[0])
        qd = q[lo:lo + B * Sq].reshape(B, Sq, Hq, D)
        od, ld = side.attention(qd, kd, vd, scale=scale, impl=impl,
                                out=out[lo:lo + B * Sq].view(B, Sq, Hq, D) if out.is_contiguous() else None)
        if od.data_ptr() != out[lo:lo + B * Sq].data_ptr():
            out[lo:lo + B * Sq] = od.reshape(B * Sq, Hq, D)
        if lse_t is not None:
            lse_t[lo:lo + B * Sq] = ld.permute(0, 2, 1).reshape(B * Sq, Hq)
        return
    src_t, dst_t = _dev(src, q.device), _dev(dst, q.device)
    qd = q.new_zeros((B * Sq, Hq, D))
    qd.index_copy_(0, dst_t, q.index_select(0, src_t))
    od, ld = side.attention(qd.view(B, Sq, Hq, D), kd, vd, scale=scale, impl=impl)
    out.index_copy_(0, src_t, od.reshape(B * Sq, Hq, D).index_select(0, dst_t))
    if lse_t is not None:
        lse_t.index_copy_(0, src_t, ld.permute(0, 2, 1).reshape(B * Sq, Hq).index_select(0, dst_t))


def _host_lengths(cu: torch.Tensor) -> tuple[np.ndarray, np.ndarray, int]:
    """``(start, length, end)`` of the sequences ``cu`` delimits, on the host."""
    c = cu.detach().to("cpu", torch.int64).numpy()
    if c.ndim != 1 or c.size < 1:
        raise UnsupportedAttention("hetero GQA: cumulative offsets must be a non-empty 1-D tensor")
    return c[:-1].copy(), np.diff(c), int(c[-1])


def packed_fwd(side: Side, q, k, v, cu_seqlens, scale: float, *, want_lse: bool = True, impl: str = "auto"):
    """Packed causal self-attention: ``q`` [T, Hq, 128], ``k``/``v`` [T, Hk, 128] over ``cu_seqlens`` ->
    ``(out [T, Hq, 128] bf16, lse [T, Hq] fp32 natural log or None)``."""
    where = "hetero GQA (packed)"
    _check(q, k.shape[1], k.shape[-1], v.shape[-1], where)
    _refuse_capture(where, q)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    T, Hq, D = q.shape
    Hk = k.shape[1]
    start, lens, end = _host_lengths(cu_seqlens)
    if end != T or k.shape[0] != T or v.shape[0] != T:
        raise UnsupportedAttention(f"{where}: cu_seqlens ends at {end}, q has {T} rows, k has {k.shape[0]}")
    out = torch.empty_like(q)
    lse_t = torch.empty((T, Hq), dtype=torch.float32, device=q.device) if want_lse else None
    for rect in planner.plan(lens, lens, ratio=Hq // Hk, max_cells=_max_cells(Hk, D)):
        src, dst, identity = _rows(rect, start, lens)
        B, Sk = rect.batch, rect.Sk
        if identity:
            lo = int(src[0])
            kd, vd = k[lo:lo + B * Sk].view(B, Sk, Hk, D), v[lo:lo + B * Sk].view(B, Sk, Hk, D)
        else:  # causal self-attention: Sq == Sk and a sequence's keys sit at its queries' rows
            src_t, dst_t = _dev(src, q.device), _dev(dst, q.device)
            kd, vd = k.new_zeros((B * Sk, Hk, D)), v.new_zeros((B * Sk, Hk, D))
            kd.index_copy_(0, dst_t, k.index_select(0, src_t))
            vd.index_copy_(0, dst_t, v.index_select(0, src_t))
            kd, vd = kd.view(B, Sk, Hk, D), vd.view(B, Sk, Hk, D)
        _run(side, q, rect, src, dst, identity, kd, vd, scale, out, lse_t, impl)
    return out, lse_t


def paged_fwd(side: Side, q, k_cache, v_cache, cu_seqlens_q, seqused_k, block_table, scale: float, *, out,
              impl: str = "auto") -> None:
    """Causal attention of packed ``q`` [T, Hq, 128] over a paged cache ``[num_blocks, page, Hk, 128]`` (sequence
    ``b``'s keys are the first ``seqused_k[b]`` tokens of its ``block_table`` row; its queries are right-aligned
    to them) into ``out`` [T, Hq, 128]."""
    where = "hetero GQA (paged)"
    if k_cache.dim() != 4 or v_cache.shape != k_cache.shape:
        raise UnsupportedAttention(f"{where}: K/V caches must be [num_blocks, page, Hk, D] (got "
                                   f"{tuple(k_cache.shape)}, {tuple(v_cache.shape)})")
    _check(q, k_cache.shape[2], k_cache.shape[-1], v_cache.shape[-1], where)
    _refuse_capture(where, q)
    if out.shape != q.shape or out.dtype != q.dtype:
        raise UnsupportedAttention(f"{where}: out must be bf16 shaped like q")
    q = q.contiguous()
    T, Hq, D = q.shape
    page, Hk = k_cache.shape[1], k_cache.shape[2]
    q_start, q_lens, end = _host_lengths(cu_seqlens_q)
    nseq = len(q_lens)
    k_lens = seqused_k.detach().to("cpu", torch.int64).numpy()[:nseq]
    if end != T or len(k_lens) != nseq:
        raise UnsupportedAttention(f"{where}: cu_seqlens_q ends at {end} over {nseq} sequences, q has {T} rows, "
                                   f"seqused_k has {len(k_lens)} entries")
    k_flat = k_cache.reshape(-1, Hk, D) if k_cache.is_contiguous() else None
    v_flat = v_cache.reshape(-1, Hk, D) if v_cache.is_contiguous() else None
    for rect in planner.plan(q_lens, k_lens, ratio=Hq // Hk, max_cells=_max_cells(Hk, D)):
        src, dst, identity = _rows(rect, q_start, q_lens)
        B, Sk = rect.batch, rect.Sk
        seqs = _dev(np.asarray(rect.seqs, dtype=np.int64), q.device)
        klen = _dev(k_lens[np.asarray(rect.seqs)], q.device)
        pos = torch.arange(Sk, device=q.device)
        nblk = -(-Sk // page)
        blocks = block_table.index_select(0, seqs)[:, :nblk].to(torch.int64)
        pad = pos[None, :] >= klen[:, None]                       # [B, Sk]: at or past the sequence's keys
        # token (b, j) lives at block_table[b, j // page] * page + j % page; padded tokens read row 0 and are
        # then written as +0 (a block-table entry past a sequence's blocks is not a valid block)
        rows = blocks.gather(1, (pos // page)[None, :].expand(B, Sk)) * page + (pos % page)[None, :]
        rows = rows.masked_fill(pad, 0).reshape(-1)
        if k_flat is not None:
            kd = k_flat.index_select(0, rows)
        else:
            kd = k_cache[rows // page, rows % page]
        if v_flat is not None:
            vd = v_flat.index_select(0, rows)
        else:
            vd = v_cache[rows // page, rows % page]
        if bool(k_lens[np.asarray(rect.seqs)].min() < Sk):
            pad_rows = pad.reshape(-1).nonzero().squeeze(1)
            kd.index_fill_(0, pad_rows, 0)
            vd.index_fill_(0, pad_rows, 0)
        _run(side, q, rect, src, dst, identity, kd.view(B, Sk, Hk, D), vd.view(B, Sk, Hk, D), scale, out, None, impl)


__all__ = ["MAX_DENSE_BYTES", "packed_fwd", "paged_fwd"]
