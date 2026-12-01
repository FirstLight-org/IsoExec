"""Four-stream BF16 split with a deployment-declared projection and an independent norm."""
from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn.functional as F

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


def split_forward(streams, fn, scale, base, *, region, rms_eps, eps, iters, stats=False):
    _check_split(streams, fn, scale, base)
    if fn.dtype != torch.bfloat16:
        raise ValueError("the policy BF16 split requires a BF16 projection weight")
    lead, hidden = streams.shape[:-2], streams.shape[-1]
    proj, _, lanes, visits = program(hidden, region)
    x = streams.contiguous().view(-1, 4, hidden)
    # DeepGEMM wants 16-aligned N. Padding unused output channels cannot add a
    # term to any logical dot product. Read the live weight for every invocation.
    aligned_fn = F.pad(fn, (0, 0, 0, 8))
    partials = segtree.partials(x.flatten(1), aligned_fn, proj.G, stable_weight=False)
    pre, post, comb, col, root, rstd = extension().policy_tail(
        x, partials, scale.contiguous(), base.contiguous(), lanes, visits, float(rms_eps),
        float(eps), int(iters), bool(stats))
    outputs = pre.view(*lead, 4), post.view(*lead, 4), comb.view(*lead, 4, 4), col.view(*lead, hidden)
    return outputs + ((root.view(*lead, 24), rstd.view(lead)),) if stats else outputs
