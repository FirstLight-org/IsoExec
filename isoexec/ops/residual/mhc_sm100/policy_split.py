"""Four-stream BF16 split with a deployment-declared projection and an independent norm."""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from isoexec.ops.mm.deepgemm_sm100 import segtree
from isoexec.ops.mm.mm_sm100 import segments
from isoexec.ops.norms.norms_sm100 import schedule as norms
from ._extension import extension
from .ops import _check_split


@lru_cache(maxsize=32)
def program(hidden: int, region: segments.Region):
    """Derive both reductions from their own policies, independently of actual batch or placement."""
    k = 4 * hidden
    if region.out_features != 24:
        raise ValueError("mHC split requires its logical 24-output region")
    proj = segments.schedule(k, 1, region)
    norm = norms.segment(k)
    lanes, visits = norms.lanes(k)
    if not segtree.serves(32, k, proj.G) or proj.G not in (1, 2, 4):
        raise ValueError(f"unsupported mHC projection program for K={k}, G={proj.G}")
    if norm.G != 1 or lanes != 32:
        raise ValueError(f"unsupported mHC row norm at K={k}, G={norm.G}, lanes={lanes}")
    return proj, norm, lanes, visits


def declaration(hidden: int, region: segments.Region):
    proj, norm, lanes, visits = program(hidden, region)
    return {"out_features": 24, "target_batch": region.target_batch, "d_max": 1,
            "projection": {"groups": proj.G, "segment_terms": proj.S, "leaf": "bf16_tcgen05_k16",
                           "merge": "adjacent_pair_fp32", "root": "fp32"},
            "sumsq": {"groups": norm.G, "segment_terms": norm.S, "lanes": lanes,
                      "visits": visits, "leaf_terms": norms.LEAF, "reducer": norms.reducer(norm.S).impl_id}}


def projection_partials(x, fn, groups):
    """Use TMA's bounded N dimension for the 24 live rows and an aligned FP32 output pitch."""
    storage = x.new_empty((groups, x.size(0), 32), dtype=torch.float32)
    segtree.partials(x.flatten(1), fn, groups, out=storage[:, :, :24], single_n_tile=True, stable_weight=False)
    return storage


@lru_cache(maxsize=32)
def _norm_stream(device, parent_stream):
    # Distinct caller streams can capture or run separate invocations concurrently.
    return torch.cuda.Stream(device=device)


def projected_inputs(x, fn, groups, lanes, visits):
    parent = torch.cuda.current_stream(x.device)
    side = _norm_stream(x.device.index, parent.cuda_stream)
    side.wait_stream(parent)
    with torch.cuda.stream(side):
        sums = extension().policy_sumsq(x, lanes, visits)
    partials = projection_partials(x, fn, groups)
    parent.wait_stream(side)
    # The tail consumes the side allocator's result on its caller's stream.
    sums.record_stream(parent)
    return partials, sums


#: ``ISOEXEC_MHC_FUSED_SPLIT=0`` keeps the four-launch path (DeepGEMM segment GEMM, side-stream sumsq, tail).
FUSED_ENV = "ISOEXEC_MHC_FUSED_SPLIT"


#: Row counts up to which the two-launch path runs; above it the four-launch path (DeepGEMM's large-M tiles and the
#: separate sum of squares) is faster. Ownership only: both paths publish the same words.
FUSED_MAX_ROWS = int(os.environ.get("ISOEXEC_MHC_FUSED_MAX_ROWS", "1024"))


#: Rows past which the projection runs 64-row CTA tiles (``policy_proj``'s ``row_block``; ownership only, every
#: tile publishes the same words). The kernel's own choice keeps 16-row tiles up to 2368 rows, which is slower from
#: here up (B200, H 4096, projection + tail: 432 rows 24.1 vs 32.3 us, 1728 rows 54.7 vs 89.2 us); below it the
#: 16-row tiles keep more CTAs in flight.
PROJ_WIDE_ROWS = 128


def proj_row_block(rows: int) -> int:
    """``row_block`` for :func:`fused_split` at ``rows`` (0: the kernel's own choice)."""
    return 64 if rows > PROJ_WIDE_ROWS else 0


def fused_available(hidden: int, groups: int, lanes: int, visits: int, rows: int = 1) -> bool:
    """The two-launch path (``csrc/policy_fused.cu``) evaluates the same program for these shapes: G K16 chains,
    the 32-lane sumsq with ``4H / 256`` visits and the 128-lane block norm."""
    return (os.environ.get(FUSED_ENV, "1") != "0" and hidden in (4096, 5120) and groups in (1, 2, 4)
            and lanes == 32 and visits * 256 == 4 * hidden and norms.lanes(hidden) == (128, hidden // 1024)
            and rows <= FUSED_MAX_ROWS)


class DeferredComb:
    """The split's comb, evaluated by ``policy_sinkhorn`` on a side stream forked after the tail: nothing on the path
    to the block input waits for the Sinkhorn. ``join()`` makes the caller's stream wait for it and returns comb
    ``[..., 4, 4]``; every reader must take comb through ``join``."""

    __slots__ = ("comb", "stream")

    def __init__(self, comb, stream):
        self.comb, self.stream = comb, stream

    def join(self):
        torch.cuda.current_stream(self.comb.device).wait_stream(self.stream)
        return self.comb


@lru_cache(maxsize=32)
def _sinkhorn_stream(device, parent_stream):
    return torch.cuda.Stream(device=device)


def fused_split(x, fn, scale, base, groups, *, rms_eps, eps, iters, stats, norm_weight, prefetch_weight=False,
                row_block=0, defer_comb=False):
    """``(pre, post, comb, out, root, rstd)``: the segment projection launch, then the tail launch (which stages
    the row and runs the sum of squares while the projection runs). ``defer_comb``: comb is a
    :class:`DeferredComb` (flat ``[rows, 16]`` inside) whose Sinkhorn runs on a side stream."""
    ext = extension()
    scale, base = scale.contiguous(), base.contiguous()
    roots = ext.policy_proj(x, fn, groups, row_block, prefetch_weight)
    out = ext.policy_fused_tail(x, roots, scale, base, float(rms_eps), float(eps), int(iters), norm_weight,
                                bool(stats), bool(defer_comb))
    if not defer_comb:
        return out
    pre, post, mix, col, root, rstd = out
    parent = torch.cuda.current_stream(x.device)
    side = _sinkhorn_stream(x.device.index, parent.cuda_stream)
    side.wait_stream(parent)
    with torch.cuda.stream(side):
        comb = ext.policy_sinkhorn(mix, scale, base, float(eps), int(iters))
    mix.record_stream(side)
    comb.record_stream(parent)
    return pre, post, DeferredComb(comb, side), col, root, rstd


def split_forward(streams, fn, scale, base, *, region, rms_eps, eps, iters, stats=False, norm_weight=None,
                  defer_comb=False):
    """``defer_comb`` (forward only, fused path): comb comes back as a :class:`DeferredComb` holding
    ``[..., 4, 4]``; other paths return the tensor."""
    _check_split(streams, fn, scale, base)
    if fn.dtype != torch.bfloat16:
        raise ValueError("the policy BF16 split requires a BF16 projection weight")
    lead, hidden = streams.shape[:-2], streams.shape[-1]
    proj, _, lanes, visits = program(hidden, region)
    x = streams.contiguous().view(-1, 4, hidden)
    if stats and norm_weight is not None:
        raise ValueError("fused block norm is a forward-only binding")
    if fused_available(hidden, proj.G, lanes, visits, x.shape[0]):
        defer = defer_comb and not stats
        pre, post, comb, col, root, rstd = fused_split(
            x, fn.contiguous(), scale, base, proj.G, rms_eps=rms_eps, eps=eps, iters=iters, stats=stats,
            norm_weight=norm_weight, row_block=proj_row_block(x.shape[0]), defer_comb=defer)
        if defer:
            comb.comb = comb.comb.view(*lead, 4, 4)
        else:
            comb = comb.view(*lead, 4, 4)
        outputs = pre.view(*lead, 4), post.view(*lead, 4), comb, col.view(*lead, hidden)
        return outputs + ((root.view(*lead, 24), rstd.view(lead)),) if stats else outputs
    parts, sums = projected_inputs(x, fn, proj.G, lanes, visits)
    if stats and norm_weight is not None:
        raise ValueError("fused block norm is a forward-only binding")
    norm_lanes, norm_visits = norms.lanes(hidden) if norm_weight is not None else (0, 0)
    pre, post, comb, col, root, rstd = extension().policy_tail_from_sums(
        x, parts, scale.contiguous(), base.contiguous(), lanes, visits, float(rms_eps), float(eps),
        int(iters), sums, norm_weight, norm_lanes, norm_visits, bool(stats))
    outputs = pre.view(*lead, 4), post.view(*lead, 4), comb.view(*lead, 4, 4), col.view(*lead, hidden)
    return outputs + ((root.view(*lead, 24), rstd.view(lead)),) if stats else outputs
