"""The Blackwell side's launch plans (``hetero_gemm/plans_sm100.py``, ``hetero_gemm/csrc/sm100``) are ownership only:
every compiled owned tcgen05 configuration, the PDL decode launch, and whatever ``plans_sm100.pick`` serves writes the
literal reference's bits. GPU-only (skips without an sm100 device)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="mm_sm100_90 runs on sm100 (Blackwell) devices only",
)


def test_the_owned_plans_were_built_from_this_tree_outside_kernels():
    from isoexec.ops import _hetero_build as hb
    from isoexec.ops.mm import hetero_gemm
    from isoexec.ops.mm.hetero_gemm import binding

    assert hb.verify_tree(hetero_gemm.TREE) == []          # the owned sources live outside kernels/
    side = binding.side("sm100")
    for ext in (side.sm100_plan_ext(), side.decode_sm100_ext()):
        path = hb.built_from(ext)
        assert hb.tree_digest(str(hetero_gemm.TREE))[:16] in path and "-owned-" in path and "sm100" in path
    ext = side.sm100_plan_ext()
    configs = {tuple(c) for c in ext.configs()}
    assert {(128, 1, 1, 128), (256, 2, 1, 128), (144, 2, 1, 128), (48, 1, 1, 64), (80, 1, 1, 32)} <= configs
    assert ext.cannot(144, 2, 1, 1, 1, 128) == "" and ext.cannot(144, 1, 1, 4, 1, 128) != ""   # 4 x 144 > 512 TMEM
    assert ext.cannot(100, 1, 1, 1, 1, 128) != ""                                               # not compiled
    print(f"\n[mm_sm100_90] owned plans: {len(configs)} configurations from {hb.built_from(ext)}")


def test_the_pdl_decode_copy_is_the_derivation_of_the_vendored_decode_source():
    """``csrc/sm100/decode_sm100.cu`` is ``binding.derive_decode_sm100`` of ``kernels/gemm/decode/decode_gemm.cu``:
    the same program with programmatic dependent launch, never a drifted copy."""
    from isoexec.ops.mm.hetero_gemm import KERNELS, binding

    vendored = (KERNELS / "gemm" / "decode" / "decode_gemm.cu").read_text()
    owned = (binding.SM100_PLAN_DIR / binding.DECODE_SM100_SOURCE).read_text()
    assert owned == binding.derive_decode_sm100(vendored)


def test_every_launch_plan_writes_the_reference_bits():
    from isoexec.ops.mm.hetero_gemm import battery, binding

    out = battery.launch_plans(binding.side("sm100"))
    print(f"\n[mm_sm100_90] LAUNCH PLANS: {out}")
    assert "dec" in out["plan_kinds"] and out["plans"] > 200 and out["short_a"] > 50 and out["checks"] > 10000
    assert {"s1", "s2"} <= set(out["plan_kinds"]) and out["segment_fused_checks"] > 1000
    assert out["lite_checks"] > 1000


def test_the_tuned_table_names_only_runnable_plans():
    """Every row of ``tuned_sm100.json`` parses and names a compiled launch the row's (N, K, S) can take."""
    from isoexec.ops.mm.hetero_gemm import binding, plans_sm100

    ext = binding.side("sm100").sm100_plan_ext()
    lite = binding.side("sm100").lite_sm100_ext()
    assert plans_sm100.table(), "tuned_sm100.json is missing"
    for key, rows in plans_sm100.table().items():
        N, K, S, kind = key.split(",")
        assert kind in ("bf16", "f32") and [m for m, _ in rows] == sorted(m for m, _ in rows)
        for M, plan in rows:
            what, *args = plans_sm100.parse(plan)
            if what == "owned":
                bn, cl, ka, ar, splits, _ = args
                assert plans_sm100.holds(M, cl, ar), (key, M, plan)
                assert ext.cannot(bn, cl, ka, int(S), splits, ar) == "", (key, plan)
            elif what == "seg":
                mt, bn, j, box = args
                assert box in (0, 1) and plans_sm100.seg_ok(M, mt, int(S)) and (bn, j) in plans_sm100.SEG_TILES, (key, M, plan)
            elif what == "lite":
                bn, cl, ka, ar, split, budget, _ = args
                if cl == 1 and ar < 128:   # serves up to the next row: above ar, its full-height twin
                    assert lite.cannot(bn, cl, ka, 128, split, budget, int(S), ar + 1) == "", (key, M, plan)
                ar = ar if cl == 2 or M <= ar else 128
                assert lite.cannot(bn, cl, ka, ar, split, budget, int(S), M) == "", (key, M, plan)
            else:
                assert what in ("dec", "auto"), (key, M, plan)


def test_the_fast_entry_points_take_the_table_plan():
    """``Side.mm`` / ``Side.row_parallel_node`` (one prevalidated closure per shape) serve exactly
    ``Side.gemm(path="auto")``'s launch, which is the table's plan."""
    from isoexec.ops.mm import hetero_recipe as recipe
    from isoexec.ops.mm.hetero_gemm import battery, binding

    side = binding.side("sm100")
    K, N = 1536, 5120
    w = battery._rand((N, K), 11, K ** -0.5)
    for M in (1, 7, 64, 300):
        a = battery._rand((M, K), 12 + M)
        want = side.gemm(a, w, torch.float32, segments=1, path="arch")
        node = torch.empty((M, N), dtype=torch.float32, device="cuda")
        got = side.row_parallel_node(a, w, 1, node, leaves=4)
        assert torch.equal(got.view(torch.int32), want.view(torch.int32))
        assert side._fast(M, N, K, 1, True) is not None
    Kc = 5120
    wc = battery._rand((6144, Kc), 13, Kc ** -0.5)
    for M in (1, 33, 512):
        a = battery._rand((M, Kc), 14 + M)
        want = side.gemm(a, wc, torch.bfloat16, segments=recipe.column_segments(Kc), path="arch")
        assert torch.equal(side.mm(a, wc.t()).view(torch.int16), want.view(torch.int16))
