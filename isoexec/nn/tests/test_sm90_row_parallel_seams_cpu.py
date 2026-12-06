"""The nn seam entry points of the row-parallel recipes: SM90 keeps main's ``pik_tree`` until glm5.3's
``policy_segtree`` is checked on an H100, SM100 runs ``policy_segtree``. ``Seams.row_parallel`` and the owner-combine
layout's deferred partial, on ``ops/collectives/tests/test_sm90_row_parallel_cpu.py``'s forced arch and pik
recorders: the impl id, the recorded inputs and the plan, out buffer, wire dtype and root rounding each hands to
pik."""

from __future__ import annotations

import pytest
import torch
from torch import distributed as dist

from isoexec.nn._seams import Seams
from isoexec.ops.collectives.tests.test_sm90_row_parallel_cpu import (  # noqa: F401  (fixtures: forced arch, recorders)
    BOTH,
    W,
    X,
    _defaults,
    arch,
    pik_calls,
)
from isoexec.schema import Axis, Placement


def _placement(tp: int, leaf_dtype: str, *, sp: bool = False, leaves: int = 8) -> Placement:
    group = dist.ProcessGroup(0, tp)
    tp_axis, one = Axis(tp, 0, group), Axis(1, 0, None)
    return Placement(tp=tp_axis, ep=one, dp=one, pp=one, etp=tp_axis, cp=one, side="engine", leaves=leaves,
                     leaf_dtype=leaf_dtype, sp=sp)


@BOTH
@pytest.mark.parametrize("leaf_dtype", ["bf16", "fp32"])
@pytest.mark.parametrize("tp,sp", [(1, False), (2, False), (2, True)])
def test_seam_row_parallel(arch, leaf_dtype, tp, sp, pik_calls):
    bound = Seams(_placement(tp, leaf_dtype, sp=sp), "m").row_parallel()
    bound.fn(X, W)
    (call,) = pik_calls
    if arch == "sm90":
        assert bound.impl == ("pik_tree_rs" if sp else "pik_tree") and bound.version == 1
        assert dict(bound.inputs) == {"tp": tp, "leaves": 8, "leaf_dtype": leaf_dtype}
        assert call["plan"].leaf_dtype == (torch.bfloat16 if leaf_dtype == "bf16" else torch.float32)
        assert call["plan"].num_leaves == 8
    else:
        assert bound.impl == ("policy_segtree_rs" if sp else "policy_segtree")
        assert bound.inputs["leaf_dtype"] == "fp32" and "schedule_digest" in bound.inputs
        assert call["plan"].leaf_dtype == torch.float32


@BOTH
@pytest.mark.parametrize("leaf_dtype", ["bf16", "fp32"])
def test_seam_deferred_partial_and_its_finish(arch, leaf_dtype, pik_calls):
    """The owner-combine layout: main hands bf16 leaves over as bf16 when a rank's partial is one leaf, rounds the
    root to bf16 before the output dtype, and lets ti_gemm allocate; glm5.3 hands over the FP32 root."""
    bound = Seams(_placement(8, leaf_dtype, sp=True), "m").row_parallel(inside_sp_gather=True, deferred_root=True)
    fn = bound.fn
    part = fn(X, W)
    finished = fn.finish(part, torch.float32)
    gemm, reduce = pik_calls
    assert gemm["kernel"] == "ti_gemm" and reduce["kernel"] == "tree_all_reduce"
    if arch == "sm90":
        assert bound.impl == "pik_tree" and bound.inputs["leaf_dtype"] == leaf_dtype
        assert gemm["out"] is None and gemm["plan"].num_leaves == 8
        assert fn.wire_dtype() == (torch.bfloat16 if leaf_dtype == "bf16" else torch.float32)
        rounded = part.to(torch.bfloat16).to(torch.float32) if leaf_dtype == "bf16" else part
        assert torch.equal(finished, rounded)
    else:
        assert bound.impl == "policy_segtree"
        assert gemm["out"] is not None and gemm["out"].dtype == torch.float32
        assert fn.wire_dtype() == torch.float32
