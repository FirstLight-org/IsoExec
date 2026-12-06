"""SM90 keeps main's row-parallel recipe (``pik_tree``) until glm5.3's ``policy_segtree`` is checked on an H100; SM100
runs ``policy_segtree``. Forced arch, pik's kernels replaced by recorders: the impl id, the recorded inputs and the
plan, out buffer, wire dtype and root rounding each entry point hands to pik."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest
import torch
from torch import distributed as dist

from isoexec.ops import _dispatch
from isoexec.ops.collectives import tp_tree
from isoexec.schema import Axis, Placement


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    for var in ("ISOEXEC_PIK_LEAVES", "ISOEXEC_PIK_LEAF_DTYPE"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def arch(request, monkeypatch):
    monkeypatch.setattr(_dispatch, "ARCH", request.param)
    monkeypatch.setattr(tp_tree, "_POLICY_PLANS", {})   # one arch per process; these tests switch it
    return request.param


SM90 = pytest.mark.parametrize("arch", ["sm90"], indirect=True)
BOTH = pytest.mark.parametrize("arch", ["sm90", "sm100"], indirect=True)


def _placement(tp: int, leaf_dtype: str, *, sp: bool = False, leaves: int = 8) -> Placement:
    group = dist.ProcessGroup(0, tp)
    tp_axis, one = Axis(tp, 0, group), Axis(1, 0, None)
    return Placement(tp=tp_axis, ep=one, dp=one, pp=one, etp=tp_axis, cp=one, side="engine", leaves=leaves,
                     leaf_dtype=leaf_dtype, sp=sp)


@pytest.fixture
def pik_calls(monkeypatch):
    """pik's kernels replaced by recorders: each call's plan, out buffer and result dtype."""
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    ensure_pik()
    calls: list[dict] = []

    def recorder(name):
        def kernel(x, *args, **kwargs):
            calls.append({"kernel": name, **kwargs})
            if name == "tree_all_reduce":
                return x.clone()
            n = args[0].shape[0]
            return torch.zeros(x.shape[0], n, dtype=torch.float32 if name == "ti_gemm" else kwargs["out_dtype"])
        return kernel

    for mod, names in (("pik.linear", ("row_parallel_linear", "row_parallel_linear_rs")), ("pik.gemm", ("ti_gemm",)),
                       ("pik.allreduce", ("tree_all_reduce",))):
        fake = ModuleType(mod)
        for name in names:
            setattr(fake, name, recorder(name))
        monkeypatch.setitem(sys.modules, mod, fake)
        monkeypatch.setattr(sys.modules["pik"], mod.split(".")[1], fake, raising=False)
    return calls


X, W = torch.ones(4, 64, dtype=torch.bfloat16), torch.ones(32, 64, dtype=torch.bfloat16)


# ------------------------------------------------------------------------------------------------ row parallel


@BOTH
@pytest.mark.parametrize("env", [None, "bf16", "fp32"])
@pytest.mark.parametrize("tp,sp", [(1, False), (2, False), (2, True)])
def test_bind_row_parallel_recipe(arch, env, tp, sp, pik_calls, monkeypatch, capsys):
    if env is not None:
        monkeypatch.setenv("ISOEXEC_PIK_LEAF_DTYPE", env)
    bound = tp_tree.bind_row_parallel(tp_group=dist.ProcessGroup(0, tp), site="m.row_parallel", sp=sp)
    bound.fn(X, W)
    (call,) = pik_calls
    assert call["kernel"] == ("row_parallel_linear_rs" if sp else "row_parallel_linear")
    if arch == "sm90":      # main: the env's leaf dtype (bf16 by default), the caller's plan as is
        leaf = env or "bf16"
        assert bound.impl == ("pik_tree_rs" if sp else "pik_tree") and bound.version == 1
        assert dict(bound.inputs) == {"tp": tp, "leaves": 8, "leaf_dtype": leaf}
        assert (call["plan"].num_leaves, call["plan"].leaf_dtype) == (
            8, torch.bfloat16 if leaf == "bf16" else torch.float32)
        assert "SM90_ROW_PARALLEL_UNVERIFIED" not in capsys.readouterr().err
    else:                   # glm5.3: FP32 partial sums whatever the env names, the schedule digest in the identity
        assert bound.impl == ("policy_segtree_rs" if sp else "policy_segtree")
        assert dict(bound.inputs) == {"tp": tp, "leaves": 8, "leaf_dtype": "fp32",
                                      "schedule_digest": tp_tree.recipe_record(8)["schedule_digest"]}
        assert call["plan"].leaf_dtype == torch.float32 and call["plan"].num_leaves % 8 == 0


@SM90
def test_sm90_refuses_the_leaf_dtypes_main_refused(arch, monkeypatch):
    monkeypatch.setenv("ISOEXEC_PIK_LEAF_DTYPE", "fp16")
    with pytest.raises(ValueError):
        tp_tree.bind_row_parallel(tp_group=dist.ProcessGroup(0, 1), site="m.row_parallel")


@BOTH
def test_recipe_record_and_site_plan(arch):
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    plan = ensure_pik().ReductionPlan(num_leaves=8, leaf_dtype=torch.bfloat16)
    record = tp_tree.recipe_record(8)
    if arch == "sm90":
        assert record == {"recipe": "pik_tree", "d_max": 8, "schedule_digest": None}
        assert tp_tree.site_plan(plan, 4096, 2048) is plan
        assert tp_tree.row_parallel_impl() == "pik_tree" and tp_tree.row_parallel_impl(True) == "pik_tree_rs"
    else:
        assert record["recipe"] == "policy_segtree"
        derived = tp_tree.site_plan(plan, 4096, 2048)
        assert derived.leaf_dtype == torch.float32 and derived.num_leaves % 8 == 0
        assert tp_tree.row_parallel_impl() == "policy_segtree"


@BOTH
@pytest.mark.parametrize("leaf_dtype", ["bf16", "fp32"])
@pytest.mark.parametrize("tp,sp", [(1, False), (2, False), (2, True)])
def test_seam_row_parallel(arch, leaf_dtype, tp, sp, pik_calls):
    from isoexec.nn._seams import Seams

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
    from isoexec.nn._seams import Seams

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


@BOTH
def test_trainer_tp1_row_parallel(arch, pik_calls, monkeypatch):
    from isoexec.ops.collectives import pik_tp_invariant
    from isoexec.ops.collectives.trainer import row_parallel_trainer

    monkeypatch.setattr(pik_tp_invariant, "_PLAN", None)

    row_parallel_trainer(X, W)
    (call,) = pik_calls
    if arch == "sm90":
        assert (call["plan"].num_leaves, call["plan"].leaf_dtype) == (8, torch.bfloat16)
    else:
        assert call["plan"].leaf_dtype == torch.float32


@BOTH
def test_declared_row_parallel_impls(arch):
    from isoexec.ops._resolve import ResolutionError, declared_version

    for impl in ("pik_tree", "pik_tree_rs"):
        if arch == "sm90":
            assert declared_version("collectives.row_parallel", impl, site="s") == 1
        else:
            with pytest.raises(ResolutionError):
                declared_version("collectives.row_parallel", impl, site="s")
    assert declared_version("collectives.row_parallel", "policy_segtree", site="s") == 1
