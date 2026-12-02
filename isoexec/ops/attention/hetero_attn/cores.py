"""IsoExec's two GQA cores over the heterogeneous class's attention kernels (either side).

``packed_fwd``  -- the trainer's call: packed THD rows over ``cu_seqlens`` (causal self-attention).
``paged_fwd``   -- the engine's call: packed query rows right-aligned to each sequence's keys in a paged cache
                   (prefill, chunked prefill, prefix-cache continuation and decode are this one call).

Two ways to run them, the same bits per row (a query row's bits are the recipe's for (its query, its keys
``[0, border)``, scale, SEG) on every path):

  in the kernels   ``binding.Side.varlen``: the v2 kernels take the packed queries, the cumulative offsets, and the
                   K/V either packed or as the paged cache with its block table; lengths, borders and tile
                   addresses are read on the device. Nothing is planned or gathered on the host, so the call is
                   capturable in a CUDA graph. Used whenever the operands allow it: CUDA tensors, and for a paged
                   cache a page that holds whole key tiles (``binding.varlen_page_ok``; the integrations declare
                   ``PAGE_MULTIPLE`` so an engine allocates such pages).
  rectangles       the original binding, kept for a cache the kernels cannot read in place (a page that is not
                   a multiple of the key tile) and as the comparator: ``plan.plan`` groups the sequences into
                   rectangles, each is staged densely (queries scattered, K/V gathered, rows past a sequence's
                   keys written as +0) and handed to the vendored dense kernels (``binding.Side.attention``).
                   It reads the lengths on the host, so it refuses inside a CUDA-graph capture.
"""

from __future__ import annotations

import numpy as np
import torch

from isoexec.ops.attention import hetero_recipe as recipe
from isoexec.ops.attention.hetero_attn import plan as planner
from isoexec.ops.attention.hetero_attn.binding import Side, UnsupportedAttention

#: Bound on a rectangle's dense K (and V) staging buffer, in bytes.
MAX_DENSE_BYTES = 2 << 30

#: False forces the rectangle path everywhere (tests compare the two paths; ownership only).
IN_KERNEL = True


def _in_kernel(side, q) -> bool:
    return IN_KERNEL and q.is_cuda and hasattr(side, "varlen")


def _i32(t: torch.Tensor, device) -> torch.Tensor:
    if t.dtype is not torch.int32 or t.device != device:
        t = t.to(device=device, dtype=torch.int32)
    return t if t.is_contiguous() else t.contiguous()


def _bound(given, lens: torch.Tensor, static: int) -> int:
    """A host upper bound on ``lens`` (a device vector): the caller's, else -- outside a CUDA-graph capture --
    its maximum (one device-to-host read), else ``static`` (a bound that needs no read)."""
    if given is not None:
        return int(given)
    if torch.cuda.is_current_stream_capturing() or lens.numel() == 0:
        return int(static)
    return int(lens.max())


def paged_in_kernel(k_cache, v_cache) -> bool:
    """Whether the kernels read this paged cache in place (else the rectangle path gathers it)."""
    from isoexec.ops.attention.hetero_attn.binding import varlen_page_ok

    return varlen_page_ok(k_cache) and varlen_page_ok(v_cache)


def _rectangles_only(where: str, q: torch.Tensor, hk: int) -> None:
    """The rectangle path runs the vendored v1 kernels: refuse what they have no kernel for, and a capture."""
    why = recipe.rectangle_refuse_reason(q.shape[-1], q.shape[1], hk)
    if why is not None:
        raise UnsupportedAttention(
            f"{where}: {why}, and this call cannot be read in place by the v2 kernels (CUDA operands, and for a "
            f"paged cache a token-major page that is a multiple of {recipe.PAGE_MULTIPLE} keys, are required)")
    _refuse_capture(where, q)


def _refuse_capture(where: str, q: torch.Tensor) -> None:
    if q.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"{where}: this call runs the rectangle path (a paged cache whose page is not a multiple of the "
            f"{recipe.KEY_TILE}-key tile, or operands the kernels cannot read in place), which plans its kernel "
            f"calls from the sequence lengths on the host, so it cannot be recorded in a CUDA graph. The engine "
            f"binding declares PAGE_MULTIPLE = {recipe.KEY_TILE}; with such pages the kernels read the lengths "
            f"and the cache themselves and the call is capturable")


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


def packed_fwd(side: Side, q, k, v, cu_seqlens, scale: float, *, want_lse: bool = True, impl: str = "auto",
               max_seqlen: int | None = None):
    """Packed causal self-attention: ``q`` [T, Hq, D], ``k``/``v`` [T, Hk, D] over ``cu_seqlens`` ->
    ``(out [T, Hq, D] bf16, lse [T, Hq] fp32 natural log or None)``. ``max_seqlen`` is a host upper bound on
    the sequence lengths (the trainer has it; without it the bound is read from the device, or is ``T`` inside
    a CUDA-graph capture)."""
    where = "hetero GQA (packed)"
    _check(q, k.shape[1], k.shape[-1], v.shape[-1], where)
    if _in_kernel(side, q):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        cu = _i32(cu_seqlens, q.device)
        if cu.dim() != 1 or cu.numel() < 1 or k.shape[0] != q.shape[0] or v.shape[0] != q.shape[0]:
            raise UnsupportedAttention(f"{where}: cu_seqlens must be a non-empty 1-D tensor and q, k, v hold the "
                                       f"same {q.shape[0]} rows")
        bound = int(max_seqlen) if max_seqlen is not None else _bound(None, cu[1:] - cu[:-1], q.shape[0])
        out, lse = side.varlen(q, k, v, cu, cu, None, scale=scale, max_seqlen_q=bound, max_seqlen_k=bound, impl=impl,
                               validate=False)
        return out, (lse if want_lse else None)
    _rectangles_only(where, q, k.shape[1])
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
              impl: str = "auto", max_seqlen_q: int | None = None, max_seqlen_k: int | None = None) -> None:
    """Causal attention of packed ``q`` [T, Hq, D] over a paged cache ``[num_blocks, page, Hk, D]`` (sequence
    ``b``'s keys are the first ``seqused_k[b]`` tokens of its ``block_table`` row; its queries are right-aligned
    to them) into ``out`` [T, Hq, D]. ``max_seqlen_q`` / ``max_seqlen_k`` are host upper bounds (the engine's
    metadata has them; without them they are read from the device, or taken from the shapes inside a capture)."""
    where = "hetero GQA (paged)"
    if k_cache.dim() != 4 or v_cache.shape != k_cache.shape:
        raise UnsupportedAttention(f"{where}: K/V caches must be [num_blocks, page, Hk, D] (got "
                                   f"{tuple(k_cache.shape)}, {tuple(v_cache.shape)})")
    _check(q, k_cache.shape[2], k_cache.shape[-1], v_cache.shape[-1], where)
    if out.shape != q.shape or out.dtype != q.dtype:
        raise UnsupportedAttention(f"{where}: out must be bf16 shaped like q")
    if _in_kernel(side, q) and paged_in_kernel(k_cache, v_cache):
        cu = _i32(cu_seqlens_q, q.device)
        nseq = cu.shape[0] - 1
        if cu.dim() != 1 or nseq < 0 or seqused_k.shape[0] < nseq or block_table.dim() != 2 \
                or block_table.shape[0] < nseq:
            raise UnsupportedAttention(f"{where}: cu_seqlens_q delimits {nseq} sequences; seqused_k has "
                                       f"{seqused_k.shape[0]} entries, block_table {tuple(block_table.shape)}")
        used = _i32(seqused_k if seqused_k.shape[0] == nseq else seqused_k[:nseq], q.device)
        table = block_table if block_table.shape[0] == nseq else block_table[:nseq]
        if table.dtype is not torch.int32 or table.device != q.device:
            table = table.to(device=q.device, dtype=torch.int32)
        if table.stride(1) != 1:
            table = table.contiguous()
        mq = int(max_seqlen_q) if max_seqlen_q is not None else _bound(None, cu[1:] - cu[:-1], q.shape[0])
        mk = int(max_seqlen_k) if max_seqlen_k is not None else _bound(None, used, table.shape[1] * k_cache.shape[1])
        dst = out if out.is_contiguous() else torch.empty_like(q)
        side.varlen(q if q.is_contiguous() else q.contiguous(), k_cache, v_cache, cu, used, table, scale=scale,
                    max_seqlen_q=mq, max_seqlen_k=mk, impl=impl, out=dst, validate=False)
        if dst is not out:
            out.copy_(dst)
        return
    _rectangles_only(where, q, k_cache.shape[2])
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


__all__ = ["IN_KERNEL", "MAX_DENSE_BYTES", "packed_fwd", "paged_fwd", "paged_in_kernel"]
