"""Cross-device evidence for ``mm_sm90_100``: the vendored Hopper kernels, built by IsoExec's build helper and
called through the class's entry points, reproduce every hash of the committed Blackwell (B200) bundle.

GPU-only (skips without an sm90 device). ``-s`` prints the counts.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="mm_sm90_100 runs on sm90 (Hopper) devices only",
)


def test_the_extensions_were_built_from_this_tree():
    from isoexec.ops import _hetero_build as hb
    from isoexec.ops.mm import hetero_gemm
    from isoexec.ops.mm.mm_sm90_100 import ops

    assert hb.verify_tree(hetero_gemm.TREE) == []
    key = hb.tree_digest(str(hetero_gemm.TREE))[:16]
    built = ops.build_all()
    assert set(built) == {"arch", "decode", "reference"}
    for name, path in built.items():
        assert key in path and "sm90" in path, (name, path)
    print(f"\n[mm_sm90_100] vendored tree {key}; extensions: {built}")


def test_reproduces_the_committed_b200_hashes():
    from isoexec.ops.mm.hetero_gemm import battery, binding

    from isoexec.ops.mm import hetero_recipe as recipe

    assert recipe.IMPL_ID == "hetero_gemm_segtree_v1"
    side = binding.side("sm90")
    side.require_device()
    out = battery.oracle(side, progress=print)
    print(f"\n[mm_sm90_100] B200 ORACLE: {out}")
    assert out["records"] == out["records_in_bundle"] == 557
    assert out["entry_mm_records"] > 300 and out["entry_row_records"] >= 40 and out["tp_emulations"] >= 160
    # the vendored SM90 family kernel as a launch plan (plans.py ``m<cfg>``) reproduces the B200 hashes too
    assert out["family_plan_records"] >= 250 and out["family_plan_configs"] >= 40
    assert out["family_f32_tile_checks"] >= 400   # both owned FP32-node tiles on every record they take
