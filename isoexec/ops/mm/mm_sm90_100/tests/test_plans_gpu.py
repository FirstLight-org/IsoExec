"""The Hopper side's launch plans (``hetero_gemm/plans.py``, ``hetero_gemm/csrc``) are ownership only: every plan
-- the IsoExec-owned one-launch plans, forced upstream configurations, the decode kernel -- and whatever
``plans.pick`` serves writes the literal reference's bits. GPU-only (skips without an sm90 device)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="mm_sm90_100 runs on sm90 (Hopper) devices only",
)


def test_the_owned_plans_were_built_from_this_tree_over_the_vendored_template():
    from isoexec.ops import _hetero_build as hb
    from isoexec.ops.mm import hetero_gemm
    from isoexec.ops.mm.hetero_gemm import binding, plans

    assert hb.verify_tree(hetero_gemm.TREE) == []          # the owned sources live outside kernels/
    side = binding.side("sm90")
    path = side.build_plans()
    assert hb.tree_digest(str(hetero_gemm.TREE))[:16] in path and "-owned-" in path and "sm90" in path
    ext = side.plan_ext()
    assert tuple(ext.plan_ids()) == plans.OWNED
    assert ext.cannot(20, 6144, 8) == "" and ext.cannot(20, 6144 + 128, 8) != "" and ext.cannot(20, 6144, 16) != ""
    print(f"\n[mm_sm90_100] owned plans {[ext.plan_name(i) for i in ext.plan_ids()]} from {path}")


def test_every_launch_plan_writes_the_reference_bits():
    from isoexec.ops.mm.hetero_gemm import battery, binding

    out = battery.launch_plans(binding.side("sm90"))
    print(f"\n[mm_sm90_100] LAUNCH PLANS: {out}")
    assert {"p20", "p21", "p22", "p23", "dec"} <= set(out["plan_kinds"]) and out["checks"] > 1000


def test_the_tuned_table_names_only_runnable_plans():
    """Every row of ``tuned_sm90.json`` parses, and an owned plan is listed only where it can run."""
    from isoexec.ops.mm.hetero_gemm import binding, plans

    ext = binding.side("sm90").arch_ext()
    assert plans.table(), "tuned_sm90.json is missing"
    for key, rows in plans.table().items():
        N, K, S, kind = key.split(",")
        assert kind in ("bf16", "f32") and [m for m, _ in rows] == sorted(m for m, _ in rows)
        for _, plan in rows:
            if plan == "auto":
                continue
            what, *args = plans.parse(plan)
            if what == "owned":
                assert args[0] in plans.OWNED and plans.owned_ok(int(K), int(S)), (key, plan)
            elif what == "vendored" and args[1]:
                assert ext.config_cannot(args[0], int(K), int(S), args[1]) == "", (key, plan)
