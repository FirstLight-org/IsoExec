"""Four-stream BF16 split with a deployment-declared projection and an independent norm."""
from __future__ import annotations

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


def split_forward(streams, fn, scale, base, *, region, rms_eps, eps, iters, stats=False, norm_weight=None):
    _check_split(streams, fn, scale, base)
    if fn.dtype != torch.bfloat16:
        raise ValueError("the policy BF16 split requires a BF16 projection weight")
    lead, hidden = streams.shape[:-2], streams.shape[-1]
    proj, _, lanes, visits = program(hidden, region)
    x = streams.contiguous().view(-1, 4, hidden)
    parts, sums = projected_inputs(x, fn, proj.G, lanes, visits)
    if stats and norm_weight is not None:
        raise ValueError("fused block norm is a forward-only binding")
    norm_lanes, norm_visits = norms.lanes(hidden) if norm_weight is not None else (0, 0)
    pre, post, comb, col, root, rstd = extension().policy_tail_from_sums(
        x, parts, scale.contiguous(), base.contiguous(), lanes, visits, float(rms_eps), float(eps),
        int(iters), sums, norm_weight, norm_lanes, norm_visits, bool(stats))
    outputs = pre.view(*lead, 4), post.view(*lead, 4), comb.view(*lead, 4, 4), col.view(*lead, hidden)
    return outputs + ((root.view(*lead, 24), rstd.view(lead)),) if stats else outputs
