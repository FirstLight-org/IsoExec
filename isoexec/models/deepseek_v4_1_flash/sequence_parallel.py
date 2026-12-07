"""Sequence parallelism of the V4.1 trainer (Megatron ``sequence_parallel``, ``Placement.sp``, TP > 1, EP > 1).

Layout. Between components every per-token tensor of the carry (the four streams, ``pre``, the deferred expand
``out / post / comb``, the Engram hashes) holds this TP rank's equal contiguous chunk of the packed rows, Megatron's SP
layout: the native SP pass (``compiler/realization/sp.py``) scatters the embedding's outputs once and the LMHead
gathers its input. Cross-row state (compressed KV, index keys, top-k, candidates, the decoder's global KV) stays
complete on every rank, as without SP.

Inside a block the mHC boundaries, the norms, Engram and the MoE run on the chunk (row-wise; the chunk IS the MoE's
home rows, so its EP exchange is entered without the TP split and gather). The attention reads every row with this
rank's heads, as without SP:

* its normed input is gathered as bytes (``gather_tokens``); the backward is this rank's rows of the rank-ordered TP
  sum of the heads' partial input gradients (``sum_scatter_rows``), the rows ``copy``'s ``ordered_sum`` gives them;
* its ``wo_b`` FP32 subtree roots complete the same fixed tree for this rank's rows only (``scatter_roots``: the
  ranks' roots of those rows in rank order and the ``leaf_tree`` kernel the TP reducer runs on all of them); the
  backward gathers the rows' gradient as bytes (each rank's root addend reads every row).

The decoder blocks hold the decoder rows inside their chunk (``SpRows``: the segment rows of ``[a, b)``, a count that
differs by rank); the same three collectives run over those counts, and the gathered rows are the forward's decoder
rows in order (the chunks are contiguous and the decoder rows ascend). The decoder's entry gathers its normed rows for
the token-wise projection of the global KV as the attention does.

Every row then has the bits of the TP program without SP. Gradients are unchanged except the row-wise tensors' (mHC,
the norms, Engram, the final norm), whose per-chunk partials Megatron's finalize sums over TP
(``sequence_partial_parameters``).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


def chunk_rows(tokens: int, size: int, what: str = "sequence parallelism") -> int:
    """Rows of each rank's chunk; refuses a token count the group does not divide (SkyRL pads each packed sequence
    to a multiple of TP)."""
    if tokens % size:
        raise ValueError(f"{what}: {tokens} packed tokens do not split into {size} equal chunks; the host pads each "
                         f"packed sequence to a multiple of TP")
    return tokens // size


@dataclass(frozen=True)
class SpRows:
    """This rank's rows of a row set under SP: ``counts`` (every rank's row count, rank order), ``rank`` and, for a
    subset of the chunk's tokens (the decoder rows), ``local`` (their positions in this rank's chunk, ascending;
    None: the whole chunk)."""

    counts: tuple[int, ...]
    rank: int
    local: torch.Tensor | None = None

    @property
    def size(self) -> int:
        return len(self.counts)

    @property
    def mine(self) -> int:
        return self.counts[self.rank]

    @property
    def total(self) -> int:
        return sum(self.counts)

    @property
    def equal(self) -> bool:
        return len(set(self.counts)) == 1

    @classmethod
    def chunks(cls, tokens: int, size: int, rank: int) -> SpRows:
        rows = chunk_rows(tokens, size)
        return cls(tuple([rows] * size), rank)

    @classmethod
    def subset(cls, index: torch.Tensor, tokens: int, size: int, rank: int) -> SpRows:
        """The rows ``index`` (ascending token rows of ``tokens``) split by the equal chunks: each rank's are those
        inside its chunk, kept in order."""
        rows = chunk_rows(tokens, size)
        host = index.detach().to("cpu", torch.int64)
        if host.numel() > 1 and not bool((host[1:] > host[:-1]).all()):
            raise ValueError("CED_SP_ROW_ORDER: sequence parallelism gathers the decoder rows in chunk order, which "
                             "needs ascending decoder rows (one segment per sequence)")
        bounds = torch.arange(1, size + 1, dtype=torch.int64) * rows
        ends = torch.searchsorted(host, bounds).tolist()
        counts = tuple(int(e - s) for s, e in zip([0, *ends[:-1]], ends))
        lo = ends[rank - 1] if rank else 0
        local = (host[lo:ends[rank]] - rank * rows).to(index.device, non_blocking=True)
        return cls(counts, rank, local)


# ------------------------------------------------------------------------------------------------ transports
def _gather(x: torch.Tensor, rows: SpRows, group) -> torch.Tensor:
    """Every rank's rows concatenated in rank order (bytes): P2P staging or NCCL at equal counts, NCCL over the
    largest count otherwise."""
    import torch.distributed as dist

    from isoexec.ops.collectives.tp_bytes import _gather_dim0

    size = rows.size
    if rows.equal:
        return _gather_dim0(x, size, group)
    width = max(rows.counts)
    x = x.contiguous()
    send = x if x.shape[0] == width else torch.cat((x, x.new_zeros((width - x.shape[0], *x.shape[1:]))), 0)
    out = x.new_empty((size * width, *x.shape[1:]))
    if width:
        dist.all_gather_into_tensor(out, send, group=group)
    return torch.cat([out[r * width:r * width + n] for r, n in enumerate(rows.counts)], 0)


def _exchange(x: torch.Tensor, rows: SpRows, group) -> torch.Tensor:
    """``[size, mine, ...]``: every rank's slice of this rank's rows (rank order), from ``x [total, ...]``."""
    import torch.distributed as dist

    size, mine = rows.size, rows.mine
    x = x.contiguous()
    out = x.new_empty((size * mine, *x.shape[1:]))
    if rows.total:
        if rows.equal:
            dist.all_to_all_single(out, x, group=group)
        else:
            dist.all_to_all_single(out, x, output_split_sizes=[mine] * size, input_split_sizes=list(rows.counts),
                                   group=group)
    return out.view(size, mine, *x.shape[1:])


def sum_scatter_rows(g: torch.Tensor, rows: SpRows, group) -> torch.Tensor:
    """This rank's rows of the rank-ordered sum of the ranks' partials ``g [total, ...]``: FP32 accumulation in rank
    order, one rounding (``ordered_sum.sum_partials``, element by element what ``ordered_sum`` computes)."""
    from isoexec.ops.collectives.ordered_sum import sum_partials

    if g.shape[0] != rows.total:
        raise ValueError(f"sum_scatter_rows: {g.shape[0]} rows, the ranks hold {rows.total}")
    return sum_partials(_exchange(g, rows, group).unbind(0))


def scatter_roots(root: torch.Tensor, rows: SpRows, group) -> torch.Tensor:
    """This rank's rows of the TP reducer's result: the ranks' FP32 ``wo_b`` subtree roots of those rows completed by
    the fixed leaf tree (the ``leaf_tree`` kernel of ``DistributedReducer.gather_sum`` on the same stacked operand),
    one BF16 rounding."""
    from isoexec.ops.attention.deepseek_v41_cache_sm100._extension import extension

    if root.dtype != torch.float32 or root.shape[0] != rows.total:
        raise ValueError(f"scatter_roots: FP32 roots of {rows.total} rows, got {root.dtype} {tuple(root.shape)}")
    stacked = _exchange(root, rows, group)
    out = torch.empty(stacked.shape[1:], dtype=torch.bfloat16, device=root.device)
    if out.numel():
        extension().leaf_tree(stacked, out)
    return out


class _GatherRows(torch.autograd.Function):
    """This rank's rows -> every rank's, for consumers that leave a per-rank partial input gradient (this rank's
    heads: what ``copy`` precedes without SP). Backward: this rank's rows of the rank-ordered sum."""

    @staticmethod
    def forward(ctx, x, rows, group):
        ctx.rows, ctx.group = rows, group
        return _gather(x, rows, group)

    @staticmethod
    def backward(ctx, grad):
        return sum_scatter_rows(grad, ctx.rows, ctx.group), None, None


class _ScatterRoots(torch.autograd.Function):
    """Every row's FP32 subtree root on this rank -> this rank's rows of the completed tree. Backward: the complete
    output is a sum of the ranks' addends, each of which reads every row, so each rank's root receives the gradient
    of every row: the rows' gradients gathered as bytes (the replicated program's identity backward, row by row)."""

    @staticmethod
    def forward(ctx, root, rows, group):
        ctx.rows, ctx.group = rows, group
        return scatter_roots(root, rows, group)

    @staticmethod
    def backward(ctx, grad):
        return _gather(grad.contiguous(), ctx.rows, ctx.group), None, None


def gather_tokens(x: torch.Tensor, rows: SpRows, group) -> torch.Tensor:
    """``x [mine, ...]`` -> ``[total, ...]`` (``_GatherRows``); rows along dim 0."""
    if x.shape[0] != rows.mine:
        raise ValueError(f"gather_tokens: this rank holds {rows.mine} rows, got {x.shape[0]}")
    if torch.is_grad_enabled() and x.requires_grad:
        return _GatherRows.apply(x, rows, group)
    return _gather(x, rows, group)


def reduce_tokens(root: torch.Tensor, rows: SpRows, group) -> torch.Tensor:
    """``root [total, ...]`` FP32 -> this rank's BF16 rows of the completed tree (``_ScatterRoots``)."""
    if torch.is_grad_enabled() and root.requires_grad:
        return _ScatterRoots.apply(root, rows, group)
    return scatter_roots(root, rows, group)


__all__ = ["SpRows", "chunk_rows", "gather_tokens", "reduce_tokens", "scatter_roots", "sum_scatter_rows"]
