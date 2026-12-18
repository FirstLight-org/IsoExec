"""Require legal narrow-leaf schedules with BLOCK_K dividing LEAF_K, including cached and fallback configs.
A larger BLOCK_K makes the floor-divided reduction loop execute zero times, so unsupported Triton leaves must refuse."""

from __future__ import annotations

import importlib
import json
import pathlib
import sys
import types

import pytest

triton = pytest.importorskip("triton")

_PIK = pathlib.Path(__file__).resolve().parents[1] / "pik"


def _mod(name: str):
    """Import a pik submodule without running ``pik/__init__.py``, which asks for a CUDA device.

    A namespace-package stub whose ``__path__`` is the vendored pik directory is registered as ``pik``
    first, so the submodules' relative imports resolve normally and nothing touches the GPU.
    """
    if "pik" not in sys.modules or not hasattr(sys.modules["pik"], "__path__"):
        stub = types.ModuleType("pik")
        stub.__path__ = [str(_PIK)]  # type: ignore[attr-defined]
        sys.modules.setdefault("pik", stub)
    # gemm.py builds its autotune space AT IMPORT (`@triton.autotune(configs=_configs())`), and
    # `_configs` asks `arch.current()` which device this is. Pin it to Hopper for the CPU run; every
    # assertion below feeds the arch's config LIST in explicitly, so the pin decides nothing.
    a = importlib.import_module("pik.arch")
    a.current = lambda device=None: a.HOPPER  # type: ignore[assignment]
    return importlib.import_module(f"pik.{name}")


def _inject_exact(monkeypatch, gemm, available: bool):
    """Stand in for the exact leaf producer (``sm90seg``): available or not, without a GPU."""
    monkeypatch.setattr(gemm, "_sm90seg_ok", lambda m_leaves, leaf_k: available)


@pytest.fixture(scope="module")
def gemm():
    return _mod("gemm")


@pytest.fixture(scope="module")
def arch():
    return _mod("arch")


def _space(arch_configs):
    """The autotune space as ``_configs()`` builds it, without asking the GPU which arch we are on."""
    return [
        triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8}, num_warps=w, num_stages=s)
        for bm, bn, bk, w, s in arch_configs
    ]


# Every leaf width a shipped ReductionPlan can produce: K_full / G for the row-parallel sites of the
# tiny (H=256), 9B (H=4096) and 35B (H=2048) models at G in {8, 16}, plus the degenerate narrow ones.
_LEAF_WIDTHS = [4, 8, 16, 32, 64, 128, 256, 512, 768, 1536]


@pytest.mark.parametrize("arch_name", ["hopper", "blackwell"])
@pytest.mark.parametrize("leaf_k", _LEAF_WIDTHS)
def test_prune_never_returns_a_block_k_that_does_not_tile_the_leaf(gemm, arch, arch_name, leaf_k):
    space = _space(arch._HOPPER_CONFIGS if arch_name == "hopper" else arch._BLACKWELL_CONFIGS)
    if not gemm.triton_leaf_ok(leaf_k):
        with pytest.raises(ValueError, match="no legal BLOCK_K"):
            gemm._prune(space, {"LEAF_K": leaf_k})
        return
    out = gemm._prune(space, {"LEAF_K": leaf_k})
    assert out, f"LEAF_K={leaf_k} on {arch_name}: pruner returned no config at all"
    for c in out:
        bk = c.kwargs["BLOCK_K"]
        # The load-bearing assertion: LEAF_K // BLOCK_K must be at least one k-loop trip.
        assert leaf_k % bk == 0, f"{arch_name} LEAF_K={leaf_k}: BLOCK_K={bk} does not tile the leaf"
        assert leaf_k // bk >= 1, f"{arch_name} LEAF_K={leaf_k}: BLOCK_K={bk} gives a ZERO-trip k-loop"


def test_the_narrow_leaves_are_exactly_the_ones_that_used_to_be_silently_zero(gemm, arch):
    """Regression witness: both arch spaces start at BLOCK_K=64, so LEAF_K in {8, 16} reached the
    fallback and got BLOCK_K=32 -> 16 // 32 == 0 trips. 32 reached it too and was fine (1 trip)."""
    for space in (arch._HOPPER_CONFIGS, arch._BLACKWELL_CONFIGS):
        assert min(bk for _, _, bk, _, _ in space) >= 64
    assert 16 // 32 == 0  # the arithmetic that produced the zeros
    assert gemm._fallback_config(32).kwargs["BLOCK_K"] == 32  # unchanged: no bits move at LEAF_K=32
    assert gemm._fallback_config(16).kwargs["BLOCK_K"] == 16  # repaired: one trip instead of zero
    assert gemm.triton_leaf_ok(16) and gemm.triton_leaf_ok(32)
    assert not gemm.triton_leaf_ok(8) and not gemm.triton_leaf_ok(4)


def test_sched_candidates_offers_no_triton_schedule_at_a_leaf_with_no_legal_block_k(gemm, monkeypatch):
    _inject_exact(monkeypatch, gemm, True)
    narrow = gemm._sched_candidates(8, 8)
    assert narrow == ["sm90seg"], narrow
    wide = gemm._sched_candidates(8, 64)
    assert "sm90seg" in wide and "fused" in wide and "split8" in wide  # s == m is full split-K

    _inject_exact(monkeypatch, gemm, False)
    with pytest.raises(ValueError, match="no Triton schedule"):
        gemm._sched_candidates(8, 8)


def test_bench_fallback_stays_inside_the_candidate_list(gemm):
    """A schedule that computes nothing is the FASTEST; the picker must never reach one that
    ``_sched_candidates`` deliberately withheld. The old ``best or "splitk"`` did exactly that."""
    src = pathlib.Path(gemm.__file__).read_text()
    assert "return best or cands[0]" in src
    assert 'return best or "splitk"' not in src


def test_autotune_cache_drops_entries_an_older_pruner_wrote():
    ac = _mod("autotune_cache")
    poisoned = {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, "num_warps": 4, "num_stages": 3}
    legal = {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, "num_warps": 4, "num_stages": 3}
    assert not ac._cfg_legal((230, 256, 16, 8), poisoned)  # 16 % 32 -> zero-trip
    assert not ac._cfg_legal((230, 256, 8, 2), poisoned)
    assert ac._cfg_legal((230, 256, 32, 8), poisoned)  # 32 % 32 == 0
    assert ac._cfg_legal((230, 256, 512, 8), legal)
    assert ac._cfg_legal(("not", "a", "leaf", "key"), legal)  # other kernels pass through
    assert ac._cfg_legal((1, 2), {"kwargs": {}, "num_warps": 4, "num_stages": 3})


# CPU stubs test schedule admission so a fast but incorrect zero-trip kernel cannot win tuning.

torch = pytest.importorskip("torch")


def _fake_dispatch(table):
    """A `_dispatch` stand-in that writes a per-schedule answer supplied by the test."""

    def _d(x, w, out, leaf_k, m_leaves, sched, leaf_dtype=None):
        v = table[sched]
        if isinstance(v, Exception):
            raise v
        out.copy_(v)
        return out

    return _d


def _operands(m=4, n=3, leaf_k=16, m_leaves=2):
    torch.manual_seed(0)
    x = torch.randn(m, leaf_k * m_leaves)
    w = torch.randn(n, leaf_k * m_leaves)
    return x, w, torch.zeros(m, n)


def test_a_schedule_that_computes_nothing_is_rejected_before_it_can_win_the_bench(gemm, monkeypatch):
    """The whole point: exact zeros lose, even though they would win every wall-clock bench."""
    _inject_exact(monkeypatch, gemm, True)
    x, w, out = _operands()
    truth = torch.randn_like(out)
    monkeypatch.setattr(
        gemm,
        "_dispatch",
        _fake_dispatch({"sm90seg": truth, "fused": torch.zeros_like(out), "split1": truth, "split2": truth}),
    )
    admitted = gemm._admit_schedules(x, w, out, 16, 2, ["sm90seg", "fused", "split1", "split2"], torch.float32)
    assert admitted == ["sm90seg", "split1", "split2"]  # order preserved, only the zero producer dropped
    assert torch.equal(out, torch.zeros(4, 3))  # `out` is scratch-free: the admission never writes it


def test_when_every_candidate_agrees_the_candidate_list_is_returned_unchanged(gemm, monkeypatch):
    """Bit-neutrality, stated as a test: on a shape where the schedules already agree -- which is every
    shape that works today -- the bench receives exactly the list it received before this check existed,
    in the same order, so it makes exactly the same pick and the op returns exactly the same bits."""
    _inject_exact(monkeypatch, gemm, True)
    x, w, out = _operands()
    truth = torch.randn_like(out)
    cands = ["sm90seg", "fused", "split1", "split2", "split4"]
    monkeypatch.setattr(gemm, "_dispatch", _fake_dispatch({c: truth for c in cands}))
    assert gemm._admit_schedules(x, w, out, 64, 4, list(cands), torch.float32) == cands


def test_one_bit_of_difference_is_a_rejection_when_the_exact_producer_is_the_reference(gemm, monkeypatch):
    _inject_exact(monkeypatch, gemm, True)
    x, w, out = _operands()
    truth = torch.randn_like(out)
    off = truth.clone()
    off.view(-1)[0] = torch.tensor(off.view(-1)[0].item()).view(torch.int32).add(1).view(torch.float32)
    monkeypatch.setattr(gemm, "_dispatch", _fake_dispatch({"sm90seg": truth, "fused": off}))
    assert gemm._admit_schedules(x, w, out, 64, 2, ["sm90seg", "fused"], torch.float32) == ["sm90seg"]


def test_a_schedule_that_raises_is_a_rejection_not_a_silent_skip(gemm, monkeypatch):
    _inject_exact(monkeypatch, gemm, True)
    x, w, out = _operands()
    truth = torch.randn_like(out)
    monkeypatch.setattr(gemm, "_dispatch", _fake_dispatch({"sm90seg": truth, "fused": RuntimeError("no such kernel")}))
    assert gemm._admit_schedules(x, w, out, 64, 2, ["sm90seg", "fused"], torch.float32) == ["sm90seg"]


def test_no_candidate_agreeing_raises_rather_than_picking_one_by_wall_clock(gemm, monkeypatch):
    _inject_exact(monkeypatch, gemm, False)
    x, w, out = _operands()
    monkeypatch.setattr(
        gemm, "_dispatch", _fake_dispatch({"fused": torch.zeros_like(out), "split1": torch.zeros_like(out)})
    )
    with pytest.raises(ValueError, match="no schedule agrees"):
        gemm._admit_schedules(x, w, out, 16, 2, ["fused", "split1"], torch.float32)


def test_without_the_exact_producer_the_eager_leaf_tree_is_the_reference_and_still_rejects_zeros(gemm, monkeypatch):
    """No exact producer means no bitwise reference exists, so the fallback is numeric -- loose enough to
    forgive backend rounding, decisive against a kernel that computes nothing (relative error 1.0)."""
    _inject_exact(monkeypatch, gemm, False)
    x, w, out = _operands(leaf_k=16, m_leaves=2)
    eager = gemm._eager_leaf_reference(x, w, 16, 2, torch.float32)
    monkeypatch.setattr(
        gemm,
        "_dispatch",
        _fake_dispatch({"fused": eager + 1e-6, "split1": torch.zeros_like(out), "split2": eager}),
    )
    assert gemm._admit_schedules(x, w, out, 16, 2, ["fused", "split1", "split2"], torch.float32) == [
        "fused",
        "split2",
    ]


def test_the_eager_reference_is_the_leaf_tree_with_the_plan_s_rounding_point(gemm):
    x, w, _ = _operands(m=5, n=7, leaf_k=8, m_leaves=4)
    got = gemm._eager_leaf_reference(x, w, 8, 4, torch.float32)
    lv = [x[:, j * 8 : (j + 1) * 8].float() @ w[:, j * 8 : (j + 1) * 8].float().T for j in range(4)]
    assert torch.equal(got, (lv[0] + lv[1]) + (lv[2] + lv[3]))  # balanced binary tree, not a running sum
    # bf16 leaves: the leaf is the rounding point the plan pins; the tree above it stays fp32
    bf = gemm._eager_leaf_reference(x, w, 8, 4, torch.bfloat16)
    lb = [t.bfloat16().float() for t in lv]
    assert torch.equal(bf, (lb[0] + lb[1]) + (lb[2] + lb[3]))
    assert not torch.equal(bf, got)


def test_pick_schedule_admits_before_it_benches(gemm, monkeypatch):
    """Order matters: admission must gate the bench, not filter its winner afterwards (the race runs only where it
    is declared, ISOEXEC_PIK_SCHED_RACE=1, and never on Hopper)."""
    _inject_exact(monkeypatch, gemm, True)
    monkeypatch.setenv("ISOEXEC_PIK_SCHED_RACE", "1")
    monkeypatch.setattr(gemm, "_is_sm90", lambda device: False)
    x, w, out = _operands()
    calls = []
    monkeypatch.setattr(gemm, "_SCHED_CACHE", {})
    monkeypatch.setattr(gemm, "_sched_candidates", lambda m, lk: ["sm90seg", "fused"])
    monkeypatch.setattr(
        gemm,
        "_admit_schedules",
        lambda *a, **k: (calls.append("admit"), ["sm90seg"])[1],
    )
    monkeypatch.setattr(
        gemm, "_bench_schedules", lambda x, w, o, lk, m, c, ld: (calls.append(("bench", tuple(c))), c[0])[1]
    )
    assert gemm._pick_schedule(x, w, out, 16, 2) == "sm90seg"
    assert calls == ["admit", ("bench", ("sm90seg",))]

    # m == 1 degenerates to a single sm90 segment-tree GEMM: it IS the reference, so there is nothing to
    # admit and nothing to time.
    calls.clear()
    monkeypatch.setattr(gemm, "_SCHED_CACHE", {})
    assert gemm._pick_schedule(x, w, out, 16, 1) == "sm90seg"
    assert calls == []


def test_benchmark_preserves_bf16_leaf_plan_with_fp32_output(gemm, monkeypatch):
    """A BF16 leaf tree has FP32 internal nodes; benchmark the same arithmetic as execution."""
    import torch
    import triton.testing

    x, w, out = _operands()
    assert out.dtype == torch.float32
    dispatched = []
    monkeypatch.setattr(gemm, "_dispatch", lambda *args: dispatched.append(args[-1]))

    def bench(fn, **kwargs):
        fn()
        return 1.0

    monkeypatch.setattr(triton.testing, "do_bench", bench)
    assert gemm._bench_schedules(x, w, out, 16, 2, ["fused"], torch.bfloat16) == "fused"
    assert dispatched == [torch.bfloat16]


def test_schedule_reuse_isolated_by_device_and_leaf_plan(gemm, monkeypatch):
    """Same shape on another device or rounding plan must pass its own admission and (declared) timing."""
    import torch

    monkeypatch.setenv("ISOEXEC_PIK_SCHED_RACE", "1")
    x, w, out = _operands()
    monkeypatch.setattr(gemm, "_SCHED_CACHE", {})
    monkeypatch.setattr(gemm, "_sched_candidates", lambda m, lk: ["fused"])
    admitted, timed = [], []

    def admit(x, w, out, lk, m, candidates, dtype):
        admitted.append((x.device, dtype))
        return candidates

    def bench(x, w, out, lk, m, candidates, dtype):
        timed.append((x.device, dtype))
        return candidates[0]

    monkeypatch.setattr(gemm, "_admit_schedules", admit)
    monkeypatch.setattr(gemm, "_bench_schedules", bench)
    for device in (torch.device("cuda", 0), torch.device("cuda", 1)):
        # Geometry-only operands avoid allocating CUDA memory in a CPU regression.
        operand = types.SimpleNamespace(shape=x.shape, dtype=x.dtype, device=device)
        for dtype in (torch.bfloat16, torch.float32):
            for _ in range(2):
                assert gemm._pick_schedule(operand, w, out, 16, 2, dtype) == "fused"
    expected = [(torch.device("cuda", i), dtype) for i in (0, 1) for dtype in (torch.bfloat16, torch.float32)]
    assert admitted == expected
    assert timed == expected


# Disk configs bypass early_config_prune; validate the complete admission rule on cache load and repair stale entries.


def _fresh_cache(tmp_path, monkeypatch, payload):
    ac = _mod("autotune_cache")
    f = tmp_path / "autotune.json"
    f.write_text(json.dumps(payload))
    monkeypatch.setattr(ac, "_CACHE_DIR", tmp_path)
    monkeypatch.setattr(ac, "_CACHE_FILE", f)
    monkeypatch.setattr(ac, "_LOADED", {})
    monkeypatch.setattr(ac, "_dropped_on_read", 0)
    monkeypatch.setattr(ac, "_REGISTRY", {})
    # test_autotune_m_bucket_cpu reloads this module under other PIK_AUTOTUNE_M_BUCKET_FLOOR values and the last one
    # stays in the module: pin the default, or the bucketed keys asserted here depend on the test order
    monkeypatch.setattr(ac, "_BUCKET_FLOOR", 1)
    return ac, f


_POISONED = {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, "num_warps": 4, "num_stages": 3}
_LEGAL = {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, "num_warps": 4, "num_stages": 3}
_SUBMIN = {"kwargs": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 8, "GROUP_M": 8}, "num_warps": 4, "num_stages": 3}


def test_min_block_k_does_not_drift_from_the_kernels(gemm):
    """`autotune_cache` cannot import `gemm` (gemm imports IT, and calls `register` from its own
    decorators while half-initialized), so the constant is mirrored. This is the pin that keeps the
    mirror honest."""
    ac = _mod("autotune_cache")
    assert ac._MIN_BLOCK_K == gemm.MIN_BLOCK_K


def test_cfg_legal_is_the_pruners_whole_admission_not_only_divisibility():
    ac = _mod("autotune_cache")
    assert not ac._cfg_legal((230, 256, 16, 8), _POISONED)  # 16 % 32 -> zero trips
    assert ac._cfg_legal((230, 256, 32, 8), _POISONED)  # 32 % 32 == 1 trip, unchanged
    # divides exactly, and is still a config no pruner here would emit: tl.dot will not take BLOCK_K < 16
    assert not ac._cfg_legal((230, 256, 8, 2), _SUBMIN)
    assert not ac._cfg_legal((230, 256, 8, 2), _LEGAL)  # the LEAF itself is below MIN_BLOCK_K
    assert ac._cfg_legal((230, 256, 512, 8), _LEGAL)


def test_the_filter_is_applied_where_the_file_enters_the_process(tmp_path, monkeypatch):
    """Not at each call site: a reader added later must not be able to forget to ask."""
    ac, _ = _fresh_cache(
        tmp_path,
        monkeypatch,
        {
            "_fused_tree_m8": {"[230, 256, 16, 8]": _POISONED, "[230, 256, 512, 8]": _LEGAL},
            "_split_tree_g2": {"[230, 256, 32, 8]": _POISONED},
        },
    )
    got = ac._read()
    assert got == {
        "_fused_tree_m8": {"[230, 256, 512, 8]": _LEGAL},
        "_split_tree_g2": {"[230, 256, 32, 8]": _POISONED},  # legal at LEAF_K=32; nothing moves there
    }
    assert ac._dropped_on_read == 1


def test_a_poisoned_file_is_repaired_on_disk_even_when_nothing_new_was_tuned(tmp_path, monkeypatch):
    """`save` used to re-filter what `_read` handed it, so the repair rode on that pass. With the filter
    moved to `_read`, `save` has to be told the file needed repairing -- otherwise a process that tunes
    nothing writes nothing and the poison outlives it."""
    ac, f = _fresh_cache(tmp_path, monkeypatch, {"_fused_tree_m8": {"[230, 256, 16, 8]": _POISONED}})
    ac.save()
    assert json.loads(f.read_text()) == {"_fused_tree_m8": {}}


def test_a_clean_file_is_left_alone(tmp_path, monkeypatch):
    ac, f = _fresh_cache(tmp_path, monkeypatch, {"_fused_tree_m8": {"[230, 256, 512, 8]": _LEGAL}})
    before = f.stat().st_mtime_ns
    ac.save()
    assert f.stat().st_mtime_ns == before  # `changed` stayed False; no rewrite, no atomic replace


def test_register_seeds_only_what_the_current_pruner_would_have_produced(tmp_path, monkeypatch):
    ac, _ = _fresh_cache(
        tmp_path,
        monkeypatch,
        {"k": {"[230, 256, 16, 8]": _POISONED, "[230, 256, 128, 8]": _LEGAL}},
    )
    monkeypatch.setattr(ac, "_BUCKET_FLOOR", 1)

    class _Autotuner(triton.runtime.Autotuner):
        def __init__(self):  # a bare shell; only `.cache` is exercised
            self.cache = {}

    kern = ac.register("k", _Autotuner())
    assert [k for k in kern.cache] == [(256, 256, 128, 8)]


def test_resident_leaf_fold_uses_hardware_wave_and_declared_program(gemm):
    select = gemm._resident_leaf_wave
    # For N=4096 a 256-row band has 32 two-CTA jobs. A B200 can run two
    # independent cuts of that band in its 74 cluster slots.
    for rows in (1, 37, 255, 256, 384, 513, 640, 1537):
        assert not select(rows, 4096, 8, 1536, 148)
    for rows in (385, 389, 512, 641, 768, 1024, 1536, 4096):
        assert select(rows, 4096, 8, 1536, 148)
    assert not select(37, 16384, 8, 1536, 148)
    assert not select(65536, 16, 8, 1536, 148)
    assert select(256, 4096, 8, 1536, 112)
    assert not select(256, 4096, 8, 1536, 128)  # two groups exactly fit
    assert select(389, 4096, 8, 1536, 112)
    assert not select(257, 8176, 8, 1024, 148)
    assert select(385, 8176, 8, 1024, 148)
    assert not select(1024, 4096, 8, 1536, 147)
    assert select(641, 4096, 2, 1536, 148)
    assert select(641, 4096, 4, 1536, 148)
    assert not select(641, 4096, 1, 1536, 148)
    assert not select(641, 4096, 16, 1536, 148)
    assert not select(641, 4096, 8, 1552, 148)


def _hopper_picker(monkeypatch, gemm, table):
    """A Hopper picker on CPU: sm90seg available, every Triton schedule a candidate, ``table`` as the offline table,
    and every admission / bench call recorded."""
    calls = []
    _inject_exact(monkeypatch, gemm, True)
    monkeypatch.setattr(gemm, "_SCHED_CACHE", {})
    monkeypatch.setattr(gemm, "_is_sm90", lambda device: True)
    monkeypatch.setattr(gemm, "_on_sm100", lambda: False)
    monkeypatch.setattr(gemm, "_sm90seg_planned", lambda *a: False, raising=False)
    monkeypatch.setattr(gemm, "_capturing", lambda device: False)
    monkeypatch.setattr(gemm, "_sched_candidates", lambda m, lk: ["sm90seg", "fused", "split1", "split2", "split4"])
    monkeypatch.setattr(gemm, "_sm90_table", lambda: table)
    monkeypatch.setattr(gemm, "_admit_schedules",
                        lambda x, w, o, lk, m, c, ld: (calls.append(("admit", tuple(c))), list(c))[1])
    monkeypatch.setattr(gemm, "_bench_schedules",
                        lambda x, w, o, lk, m, c, ld: (calls.append(("bench", tuple(c))), c[-1])[1])
    return calls


@pytest.mark.parametrize("M", [3, 700, 1024, 1025, 1536, 2047, 4096])
def test_hopper_never_races_and_admits_only_the_tabled_pick(gemm, monkeypatch, M):
    """Hopper picks are a fixed function of the shape: never a bind-time bench, at any M, and the only schedules ever
    dispatched for admission are the sm90 producer (the reference) and the one the table names. Admitting the
    other Triton candidates would run Triton's autotuner over each of them for nothing."""
    x, w, out = _operands(m=M, leaf_k=64, m_leaves=4)
    mb = 1 << max(0, (M - 1).bit_length())
    key = gemm.sm90_schedule_key(mb, w.shape[0], 64, 4, out.dtype, torch.float32)
    calls = _hopper_picker(monkeypatch, gemm, {key: "split2"})
    got = gemm._pick_schedule(x, w, out, 64, 4, torch.float32)
    assert not [c for c in calls if c[0] == "bench"]
    if M <= gemm._SM90_STATIC_M_MAX:
        assert got == "split2" and calls == [("admit", ("sm90seg", "split2"))]
    else:  # past the table: the sm90 producer, nothing dispatched to decide it
        assert got == "sm90seg" and calls == []


def test_hopper_untabled_or_sm90seg_pick_dispatches_nothing_extra(gemm, monkeypatch):
    x, w, out = _operands(m=300, leaf_k=64, m_leaves=4)
    key = gemm.sm90_schedule_key(512, w.shape[0], 64, 4, out.dtype, torch.float32)
    for table in ({}, {key: "sm90seg"}, {key: "split64"}):  # absent, the producer itself, not a candidate
        calls = _hopper_picker(monkeypatch, gemm, table)
        assert gemm._pick_schedule(x, w, out, 64, 4, torch.float32) == "sm90seg"
        assert calls == []


def test_hopper_rejected_table_pick_falls_back_to_the_reference(gemm, monkeypatch):
    x, w, out = _operands(m=300, leaf_k=64, m_leaves=4)
    key = gemm.sm90_schedule_key(512, w.shape[0], 64, 4, out.dtype, torch.float32)
    _hopper_picker(monkeypatch, gemm, {key: "split2"})
    monkeypatch.setattr(gemm, "_admit_schedules", lambda x, w, o, lk, m, c, ld: ["sm90seg"])
    assert gemm._pick_schedule(x, w, out, 64, 4, torch.float32) == "sm90seg"


def _shell_autotuner():
    class _Autotuner(triton.runtime.Autotuner):
        def __init__(self):  # a bare shell; only `.cache` is exercised
            self.cache = {}

    return _Autotuner()


def test_the_in_tree_seed_fills_what_the_node_ledger_lacks_and_never_overrides_it(tmp_path, monkeypatch):
    """A fresh process with an empty node cache launches the tabled shapes' configs from the in-tree seed (no
    autotune inside serving / scoring); a config already in the local ledger still wins."""
    ac, _ = _fresh_cache(tmp_path, monkeypatch, {"k": {"[256, 256, 128, 8]": _LEGAL}})
    seed = tmp_path / "seed.json"
    other = dict(_LEGAL, num_warps=8)
    seed.write_text(json.dumps({"k": {"[256, 256, 128, 8]": other, "[512, 256, 128, 8]": other,
                                      "[512, 256, 16, 8]": _POISONED}}))
    monkeypatch.setattr(ac, "SEED_PATH", seed)
    saved = []
    monkeypatch.setattr(ac, "save", lambda: saved.append(1))
    kern = ac.register("k", _shell_autotuner())
    assert kern.cache[(256, 256, 128, 8)].num_warps == _LEGAL["num_warps"]  # node ledger wins
    assert kern.cache[(512, 256, 128, 8)].num_warps == 8  # seed fills the gap
    assert (512, 256, 16, 8) not in kern.cache  # the seed passes the same admission as the node file
    assert saved == []  # seeding is not a tune: nothing is written


def test_a_new_tune_is_persisted_at_once_not_only_at_exit(tmp_path, monkeypatch):
    """Ray actors and vLLM workers end by signal, so ``atexit`` never runs there: the winner Triton's autotuner stores
    must reach the node ledger when it is recorded."""
    ac, f = _fresh_cache(tmp_path, monkeypatch, {"_": {}})
    monkeypatch.setattr(ac, "SEED_PATH", tmp_path / "absent.json")
    kern = ac.register("k", _shell_autotuner())
    kern.cache[(300, 256, 128, 8)] = ac._dict_to_cfg(_LEGAL)  # what Autotuner.run does after benchmarking
    on_disk = json.loads(f.read_text())
    assert on_disk["k"] == {"[512, 256, 128, 8]": _LEGAL}
    # another rank wrote its own winner meanwhile: the next save merges, it does not drop it
    on_disk["k"]["[1024, 256, 128, 8]"] = _LEGAL
    f.write_text(json.dumps(on_disk))
    kern.cache[(2000, 256, 128, 8)] = ac._dict_to_cfg(_LEGAL)
    assert set(json.loads(f.read_text())["k"]) == {"[512, 256, 128, 8]", "[1024, 256, 128, 8]", "[2048, 256, 128, 8]"}


def test_hopper_fallbacks_are_logged_and_counted(gemm, monkeypatch, capsys):
    """An absent table entry and a bucket above the table both resolve to the sm90 producer -- and say so (once per
    key), with a census count: no silent fallback."""
    monkeypatch.setattr(gemm, "_SCHED_SAID", set())
    monkeypatch.setattr(gemm, "SCHED_COUNTS", dict.fromkeys(gemm.SCHED_COUNTS, 0))
    _hopper_picker(monkeypatch, gemm, {})
    x, w, out = _operands(m=300, leaf_k=64, m_leaves=4)
    assert gemm._pick_schedule(x, w, out, 64, 4, torch.float32) == "sm90seg"
    x2, w2, out2 = _operands(m=2 * gemm._SM90_STATIC_M_MAX, leaf_k=64, m_leaves=4)  # above the table, whatever its range
    assert gemm._pick_schedule(x2, w2, out2, 64, 4, torch.float32) == "sm90seg"
    said = capsys.readouterr().out
    assert "no Hopper table entry" in said and "above the Hopper table" in said
    # the bucket above the table is decided by the table's top row, absent here too: both said, both counted
    assert gemm.SCHED_COUNTS["sm90seg_no_entry"] == 2 and gemm.SCHED_COUNTS["above_table"] == 1


def test_missing_or_foreign_table_warns(gemm, monkeypatch, tmp_path, capsys):
    for body in (None, json.dumps({"schema": "other", "rows": {"1,2,3,4,f32,f32": ["fused", {}]}}), "{not json"):
        path = tmp_path / "t.json"
        if body is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(body)
        monkeypatch.setattr(gemm, "_SM90_TABLE_PATH", path)
        monkeypatch.setattr(gemm, "_SM90_TABLE", [])
        monkeypatch.setattr(gemm, "_SCHED_SAID", set())
        assert gemm._sm90_table() == {}
        assert "WARNING: Hopper schedule table" in capsys.readouterr().out


def test_hopper_capture_takes_the_reference_without_admission_or_cache(gemm, monkeypatch):
    x, w, out = _operands(m=300, leaf_k=64, m_leaves=4)
    key = gemm.sm90_schedule_key(512, w.shape[0], 64, 4, out.dtype, torch.float32)
    calls = _hopper_picker(monkeypatch, gemm, {key: "split2"})
    monkeypatch.setattr(gemm, "_capturing", lambda device: True)
    assert gemm._pick_schedule(x, w, out, 64, 4, torch.float32) == "sm90seg" and calls == [] and not gemm._SCHED_CACHE
    monkeypatch.setattr(gemm, "_capturing", lambda device: False)
    assert gemm._pick_schedule(x, w, out, 64, 4, torch.float32) == "split2"  # the first eager call admits it


@pytest.mark.parametrize("sm90", [True, False])
def test_no_static_rule_never_races_unless_declared(gemm, monkeypatch, sm90):
    """Where no static rule decides (no sm90 producer for the shape, or not Hopper), the pick is the first admitted
    candidate -- deterministic, logged -- and the wall-clock race runs only under ISOEXEC_PIK_SCHED_RACE=1."""
    x, w, out = _operands(m=2048, leaf_k=64, m_leaves=4)
    calls = _hopper_picker(monkeypatch, gemm, {})
    monkeypatch.setattr(gemm, "_is_sm90", lambda device: sm90)
    monkeypatch.setattr(gemm, "_sched_candidates", lambda m, lk: ["fused", "split1", "split2", "split4"])
    monkeypatch.delenv("ISOEXEC_PIK_SCHED_RACE", raising=False)
    assert gemm._pick_schedule(x, w, out, 64, 4, torch.float32) == "fused"
    assert not [c for c in calls if c[0] == "bench"]
    monkeypatch.setattr(gemm, "_SCHED_CACHE", {})
    monkeypatch.setenv("ISOEXEC_PIK_SCHED_RACE", "1")
    assert gemm._pick_schedule(x, w, out, 64, 4, torch.float32) == "split4"
    assert [c for c in calls if c[0] == "bench"]
    monkeypatch.setattr(gemm, "_SCHED_CACHE", {})
    monkeypatch.setattr(gemm, "_capturing", lambda device: True)
    with pytest.raises(RuntimeError, match="capture"):
        gemm._pick_schedule(x, w, out, 64, 4, torch.float32)


def test_a_candidate_that_raises_while_raced_is_reported_not_skipped_silently(gemm, monkeypatch, capsys):
    """The declared race (ISOEXEC_PIK_SCHED_RACE=1) times admitted schedules only; one that raises there is named in
    a WARNING and the pick comes from the rest."""
    import triton.testing

    x, w, out = _operands()

    def bench(fn, **kwargs):
        fn()
        return 1.0

    def dispatch(x, w, out, lk, m, s, leaf_dtype):
        if s == "split2":
            raise RuntimeError("launch failed")

    monkeypatch.setattr(triton.testing, "do_bench", bench)
    monkeypatch.setattr(gemm, "_dispatch", dispatch)
    assert gemm._bench_schedules(x, w, out, 16, 2, ["split2", "fused"], torch.float32) == "fused"
    said = capsys.readouterr().out
    assert "WARNING" in said and "split2" in said and "launch failed" in said


def test_the_race_switch_is_a_declared_compared_flag():
    """ISOEXEC_PIK_SCHED_RACE picks a schedule per process: declared in core/flags with a literal default (off) and
    compared across the runtimes, like every other switch read on a numerics path."""
    from isoexec.core import flags

    flag = flags.get("ISOEXEC_PIK_SCHED_RACE")
    assert flag.default == "0" and not flag.default_dynamic
    assert "ISOEXEC_PIK_SCHED_RACE" in flags.NUMERICS_SWITCHES
    assert set(flag.forwarded_by) == {flags.TRAIN, flags.ENGINE}


def test_a_rejected_tabled_pick_is_its_own_logged_fallback(gemm, monkeypatch, capsys):
    """The tabled schedule not being bit-equal here is not "no table entry": own count, own WARNING."""
    monkeypatch.setattr(gemm, "_SCHED_SAID", set())
    monkeypatch.setattr(gemm, "SCHED_COUNTS", dict.fromkeys(gemm.SCHED_COUNTS, 0))
    x, w, out = _operands(m=300, leaf_k=64, m_leaves=4)
    key = gemm.sm90_schedule_key(512, w.shape[0], 64, 4, out.dtype, torch.float32)
    _hopper_picker(monkeypatch, gemm, {key: "split2"})
    monkeypatch.setattr(gemm, "_admit_schedules", lambda x, w, o, lk, m, c, ld: ["sm90seg"])
    assert gemm._pick_schedule(x, w, out, 64, 4, torch.float32) == "sm90seg"
    assert gemm.SCHED_COUNTS["sm90seg_unadmitted"] == 1 and gemm.SCHED_COUNTS["sm90seg_no_entry"] == 0
    said = capsys.readouterr().out
    assert "WARNING" in said and "not bit-equal" in said and "split2" in said


def test_a_hopper_device_without_the_sm90_producer_warns(gemm, monkeypatch, capsys):
    """A Hopper rank that cannot run the sm90 producer (extension lost, odd leaf) takes a Triton schedule its peers
    may not: never with one quiet line. A WARNING with the reason and a census count; off Hopper there is none."""
    x, w, out = _operands(m=300, leaf_k=64, m_leaves=4)
    for sm90, n in ((True, 1), (False, 0)):
        monkeypatch.setattr(gemm, "_SCHED_SAID", set())
        monkeypatch.setattr(gemm, "SCHED_COUNTS", dict.fromkeys(gemm.SCHED_COUNTS, 0))
        _hopper_picker(monkeypatch, gemm, {})
        monkeypatch.setattr(gemm, "_is_sm90", lambda device, sm90=sm90: sm90)
        monkeypatch.setattr(gemm, "_sched_candidates", lambda m, lk: ["fused", "split1"])
        monkeypatch.setattr(gemm, "_sm90seg_why", lambda m, lk: "extension unavailable: ImportError: no .so")
        monkeypatch.delenv("ISOEXEC_PIK_SCHED_RACE", raising=False)
        assert gemm._pick_schedule(x, w, out, 64, 4, torch.float32) == "fused"
        said = capsys.readouterr().out
        assert gemm.SCHED_COUNTS["hopper_no_sm90seg"] == n
        assert ("extension unavailable: ImportError" in said and "WARNING" in said) == bool(n)


def test_above_the_table_its_top_row_decides_statically(gemm, monkeypatch, capsys):
    """M above the tabled range: the top bucket's row stands (admitted at this bucket, never raced) -- not the sm90
    producer, which is 2-3x slower than the tabled Triton pick at the 35B fc2 site."""
    monkeypatch.setattr(gemm, "_SCHED_SAID", set())
    monkeypatch.setattr(gemm, "SCHED_COUNTS", dict.fromkeys(gemm.SCHED_COUNTS, 0))
    top = gemm._SM90_STATIC_M_MAX
    x, w, out = _operands(m=2 * top + 1, leaf_k=64, m_leaves=4)
    key = gemm.sm90_schedule_key(top, w.shape[0], 64, 4, out.dtype, torch.float32)
    calls = _hopper_picker(monkeypatch, gemm, {key: "split2"})
    assert gemm._pick_schedule(x, w, out, 64, 4, torch.float32) == "split2"
    assert calls == [("admit", ("sm90seg", "split2"))]
    assert gemm.SCHED_COUNTS["above_table"] == 1 and gemm.SCHED_COUNTS["table"] == 1
    assert "above the Hopper table" in capsys.readouterr().out


# --- the producer's measured plans (mm_sm90: the TP1 bf16 root, the large-M FP32 node) and the offline table ---


def _planned_picker(monkeypatch, gemm, table):
    """``_hopper_picker`` with the REAL plan rule (it stubs the rule off) and a clean memo."""
    real = gemm._sm90seg_planned
    calls = _hopper_picker(monkeypatch, gemm, table)
    monkeypatch.setattr(gemm, "_sm90seg_planned", real)
    monkeypatch.setattr(gemm, "_PLAN_YIELDS", [None, {}])
    return calls


def _shape(M, N, k_local, bf16_root):
    x = torch.empty(M, k_local, dtype=torch.bfloat16)
    w = torch.empty(N, k_local, dtype=torch.bfloat16)
    return x, w, torch.empty(M, N, dtype=torch.bfloat16 if bf16_root else torch.float32)


def test_the_table_outranks_the_plan_rule_where_its_row_measured_the_plan(gemm, monkeypatch):
    """K-heavy TP1 site (N 5120, leaf_k 2176, 8 leaves, bf16 root), M 3072: the rule covers it (M >= 2048), and the
    table's row for the bucket (2048, 4096] was timed at M = 3072 -- on the plan the rule runs -- and names split1,
    2-4% faster (H100, four runs). The row decides, through the table path: admitted against the producer."""
    N, K = 5120, 17408
    key = gemm.sm90_schedule_key(4096, N, K // 8, 8, torch.bfloat16, torch.float32)
    assert gemm.sm90_table_timed_rows(4096) == 3072 >= gemm._sm90_plan_first(8, True)
    for M in (2049, 3072, 4096):
        calls = _planned_picker(monkeypatch, gemm, {key: "split1"})
        x, w, out = _shape(M, N, K, True)
        assert gemm._sm90_plan_covers(M, N, K, 8, True)
        assert gemm._pick_schedule(x, w, out, K // 8, 8, torch.float32) == "split1"
        assert calls == [("admit", ("sm90seg", "split1"))]
        assert gemm._pick_schedule(x, w, out, K // 8, 8, torch.float32) == "split1" and len(calls) == 1   # cached
    # the row names the producer, or there is none: the rule answers, nothing is dispatched to decide it
    for table in ({key: "sm90seg"}, {}):
        calls = _planned_picker(monkeypatch, gemm, table)
        x, w, out = _shape(3072, N, K, True)
        assert gemm._pick_schedule(x, w, out, K // 8, 8, torch.float32) == "sm90seg" and calls == []


def test_the_plan_rule_stands_where_the_table_never_measured_its_plan(gemm, monkeypatch):
    N, K = 5120, 17408
    # bucket (1024, 2048] is timed at 1536, below the rule's first M (2048): the row raced the producer's small-M plan
    key = gemm.sm90_schedule_key(2048, N, K // 8, 8, torch.bfloat16, torch.float32)
    assert gemm.sm90_table_timed_rows(2048) == 1536 < gemm._sm90_plan_first(8, True)
    calls = _planned_picker(monkeypatch, gemm, {key: "split1"})
    x, w, out = _shape(2048, N, K, True)
    assert gemm._pick_schedule(x, w, out, K // 8, 8, torch.float32) == "sm90seg" and calls == []
    x, w, out = _shape(1536, N, K, True)                      # not covered by the rule: the row, as always
    assert gemm._pick_schedule(x, w, out, K // 8, 8, torch.float32) == "split1"
    # above the table the top row is an extrapolation, not a measurement of this M: the rule stands
    top = gemm._SM90_STATIC_M_MAX
    key = gemm.sm90_schedule_key(top, N, K // 8, 8, torch.bfloat16, torch.float32)
    calls = _planned_picker(monkeypatch, gemm, {key: "split1"})
    x, w, out = _shape(top + 4096, N, K, True)
    assert gemm._pick_schedule(x, w, out, K // 8, 8, torch.float32) == "sm90seg" and calls == []
    x, w, out = _shape(top, N, K, True)                       # inside the table, timed at 6144: the row
    assert gemm._pick_schedule(x, w, out, K // 8, 8, torch.float32) == "split1"


def test_the_fp32_node_rule_yields_alike_from_its_own_first_m(gemm, monkeypatch):
    """Four local leaves: the node rule starts at M 1152 (``ops.large_node_from``), so the (1024, 2048] row, timed at
    1536, measured its plan; with two leaves it starts at 2048 and that row did not."""
    N, K4, K2 = 5120, 4 * 768, 2 * 768
    k4 = gemm.sm90_schedule_key(2048, N, 768, 4, torch.float32, torch.float32)
    k2 = gemm.sm90_schedule_key(2048, N, 768, 2, torch.float32, torch.float32)
    assert gemm._sm90_plan_first(4, False) <= 1536 < gemm._sm90_plan_first(2, False)
    calls = _planned_picker(monkeypatch, gemm, {k4: "fused", k2: "fused"})
    x, w, out = _shape(2048, N, K4, False)
    assert gemm._sm90_plan_covers(2048, N, K4, 4, False)
    assert gemm._pick_schedule(x, w, out, 768, 4, torch.float32) == "fused"
    x, w, out = _shape(2048, N, K2, False)
    assert gemm._sm90_plan_covers(2048, N, K2, 2, False)
    assert gemm._pick_schedule(x, w, out, 768, 2, torch.float32) == "sm90seg"
    assert calls == [("admit", ("sm90seg", "fused"))]


def test_the_yield_memo_follows_the_table_in_use_and_the_tuner_times_where_the_picker_assumes(gemm, monkeypatch):
    N, K = 5120, 17408
    key = gemm.sm90_schedule_key(4096, N, K // 8, 8, torch.bfloat16, torch.float32)
    _planned_picker(monkeypatch, gemm, {key: "split1"})
    assert gemm._sm90_plan_yields(3072, N, K, 8, True) and (3072, N, K, 8, True) in gemm._PLAN_YIELDS[1]
    monkeypatch.setattr(gemm, "_sm90_table", lambda: {})      # another table object: the memo is not reused
    assert not gemm._sm90_plan_yields(3072, N, K, 8, True)
    src = (_PIK / "tune_sm90_schedules.py").read_text()
    assert "return pg.sm90_table_timed_rows(mb)" in src and "M = bucket_rows(mb)" in src


def test_the_in_tree_table_and_the_plan_rule_never_disagree_silently(gemm, monkeypatch):
    """Every in-tree row whose bucket the rule covers: either it names the producer, or the picker hands the bucket
    to the row. (Before: the rule answered first and such a row was dead -- the 27B down_proj TP1 M 3072 bucket ran
    the producer 2-4% slower than the tabled split1.)"""
    monkeypatch.setattr(gemm, "_SM90_TABLE", [])
    monkeypatch.setattr(gemm, "_PLAN_YIELDS", [None, {}])
    rows = gemm._sm90_table()
    assert rows
    dead = []
    for key, pick in rows.items():
        mb, N, leaf_k, m, od, ld = key.split(",")
        mb, N, leaf_k, m, root = int(mb), int(N), int(leaf_k), int(m), od == "bf16"
        if ld != "f32" or (root and m != 8):
            continue
        M = gemm.sm90_table_timed_rows(mb)
        out = torch.empty(1, 1, dtype=torch.bfloat16 if root else torch.float32)
        if gemm._sm90_plan_covers(M, N, leaf_k * m, m, root) and pick != "sm90seg":
            if gemm._sm90seg_planned(M, N, leaf_k * m, m, out, torch.float32):
                dead.append(key)
    assert not dead, dead
