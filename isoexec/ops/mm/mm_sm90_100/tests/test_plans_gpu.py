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
    # the vendored SM90 family kernel's configurations (bf16 single-chain and FP32-node tiles) ran too
    assert sum(k.startswith("m") for k in out["plan_kinds"]) >= 20
    assert {"f0", "f1"} <= set(out["plan_kinds"])   # the owned FP32-node tiles over the family template


def test_the_family_kernel_is_built_from_the_vendored_copy():
    """``m<cfg>`` plans launch the copy under ``hetero_gemm/csrc/mm_sm90`` -- its own extension, keyed by the
    manifest -- never the live ``ops/mm/mm_sm90`` module."""
    from isoexec.ops.mm.hetero_gemm import binding
    from isoexec.ops.mm.mm_sm90 import _extension as live

    assert binding.verify_family() == []
    side = binding.side("sm90")
    path = side.build_family()
    assert f"gemm_family_{binding.family_digest()}" in path and "-owned-" in path and "sm90" in path
    fam = side.family_ext()
    assert fam.__file__ != live.extension().__file__
    names = [fam.config_info(i)["name"] for i in range(fam.num_configs())]
    assert len(names) == len(set(names)) == 50 and "co_128x256_c2" in names and "co_128x256_f32" in names
    print(f"\n[mm_sm90_100] vendored SM90 family kernel ({len(names)} configurations) from {path}")
    f32 = side.family_f32_ext()
    path = side.build_family_f32()
    assert f"gemm_family_f32_{binding.family_digest()}" in path and "-owned-" in path
    tiles = [f32.tile_name(i) for i in range(f32.num_tiles())]
    assert tiles == ["pp_128x128_c2_f32", "pp_128x128_f32"] and not set(tiles) & set(names)   # not in the family's table
    print(f"[mm_sm90_100] owned FP32-node tiles {tiles} from {path}")


def test_family_plans_equal_the_class_and_the_live_family_on_the_column_shapes():
    """S = 1 on the 27B column shapes: class entry == upstream kernel == vendored family kernel == live mm_sm90."""
    from isoexec.ops.mm.hetero_gemm import battery, binding

    out = battery.family(binding.side("sm90"))
    print(f"\n[mm_sm90_100] FAMILY PLAN: {out}")
    assert out["outputs"] == out["live_family_equal"] == 60 and out["family_configs"] >= 20 and out["checks"] > 600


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
            elif what == "family_f32":
                assert kind == "f32" and plans.family_ok(int(N), int(K), int(S), True), (key, plan)
                assert 0 <= args[0] < binding.side("sm90").family_f32_ext().num_tiles(), (key, plan)
            elif what == "family":
                fam = binding.side("sm90").family_ext()
                assert plans.family_ok(int(N), int(K), int(S), kind == "f32"), (key, plan)
                assert 0 <= args[0] < fam.num_configs(), (key, plan)
                assert bool(fam.config_info(args[0])["out_fp32"]) == (kind == "f32"), (key, plan)
