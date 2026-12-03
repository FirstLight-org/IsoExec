"""The heterogeneous op class: explicit selection, twin records, and refusal of everything it does not cover.

No kernel is built or run here. The arch is pinned the way ``test_dispatch_cpu.py`` pins it.
"""

from __future__ import annotations

import pytest

from isoexec.core import op_class_env as env
from isoexec.ops import _dispatch, _op_class, _resolve
from isoexec.ops.attention import hetero_recipe as attn_recipe
from isoexec.ops.mm import hetero_recipe as mm_recipe

NATIVE_GQA = {"sm90": "attention.gqa_sm90", "sm100": "attention.gqa_sm100"}
CLASS_GQA = {"sm90": "attention.gqa_sm90_100", "sm100": "attention.gqa_sm100_90"}
SIDE = {"sm90": "sm90_100", "sm100": "sm100_90"}


@pytest.fixture
def live(monkeypatch):
    """``live(arch, op_class=None, incomplete=None)`` pins the device arch and the two switches."""

    def pin(arch, op_class=None, incomplete=None):
        monkeypatch.setattr(_dispatch, "ARCH", arch)
        for name, value in ((env.CLASS_ENV, op_class), (env.INCOMPLETE_ENV, incomplete)):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        monkeypatch.delenv("ISOEXEC_GDN_KERNEL", raising=False)
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    yield pin
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    _op_class._reset_for_tests()


# ----------------------------------------------------------------------------- default behaviour


@pytest.mark.parametrize("arch", ["sm90", "sm100", "cpu"])
def test_no_class_is_requested_by_default(live, arch):
    live(arch)
    assert env.requested_name() is None and _op_class.requested() is None
    assert _op_class.record() is None and _op_class.side_record() is None
    assert _dispatch.selected("gqa") == NATIVE_GQA.get(arch)
    assert not any("90_100" in str(p) or "100_90" in str(p) for p in _dispatch.resolved().values())
    _op_class.guard("norms.rms", site="t")          # no-ops
    _op_class.guard_seam("norms", "norms.norms_sm90", site="t")
    assert _op_class.fell_back() == {}


def test_an_empty_value_is_no_class(live):
    live("sm90", op_class="  ")
    assert _op_class.requested() is None and _dispatch.selected("gqa") == NATIVE_GQA["sm90"]


def test_default_schedule_record_has_no_class_entry(live):
    from isoexec.ops.attention.target_batch import schedule_record

    live("sm90")
    assert "op_class" not in schedule_record()
    live("sm90", op_class="sm90_100")
    assert schedule_record()["op_class"] == _op_class.record()


# ----------------------------------------------------------------------------- selection


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
@pytest.mark.parametrize("spelling", ["explicit", "hetero"])
def test_the_class_is_the_side_of_the_device(live, arch, spelling):
    live(arch, op_class=SIDE[arch] if spelling == "explicit" else "hetero")
    assert _op_class.requested() == SIDE[arch]
    assert _dispatch.selected("gqa") == CLASS_GQA[arch]
    assert _dispatch.resolved()["gqa"] == CLASS_GQA[arch]
    assert _dispatch.selected("norms") == f"norms.norms_{SIDE[arch]}"
    # every seam the class does not cover still ENUMERATES its arch package (the registry stays total) ...
    assert _dispatch.selected("moe") == f"moe.moe_{arch}"
    # ... and the class package's own declarations list this arch
    assert {i.impl_id for i in _dispatch.declarations("gqa").IMPLS} == {attn_recipe.TRAINER_IMPL, attn_recipe.PAGED_IMPL}


@pytest.mark.parametrize("arch,wrong", [("sm90", "sm100_90"), ("sm100", "sm90_100")])
def test_the_other_side_refuses_on_this_device(live, arch, wrong):
    live(arch, op_class=wrong)
    with pytest.raises(env.OpClassError, match=f"names the {env.DEVICE_ARCH[wrong]} side"):
        _op_class.requested()
    with pytest.raises(env.OpClassError):
        _dispatch.selected("gqa")
    with pytest.raises(env.OpClassError):
        _resolve.resolve("mm", site="t")


@pytest.mark.parametrize("value", ["sm90", "sm100", "sm90-100", "heterogeneous", "1"])
def test_an_unknown_class_refuses(live, value):
    live("sm90", op_class=value)
    with pytest.raises(env.OpClassError, match="names no op class"):
        _op_class.requested()


def test_no_side_exists_off_the_two_generations(live):
    live("cpu", op_class="hetero")
    with pytest.raises(env.OpClassError, match="has a side for"):
        _op_class.requested()
    live("sm80", op_class="sm90_100")
    with pytest.raises(env.OpClassError):
        _op_class.requested()


def test_the_incomplete_switch_is_zero_or_one(live):
    live("sm90", op_class="sm90_100", incomplete="yes")
    with pytest.raises(env.OpClassError, match="must be 0 or 1"):
        env.incomplete_allowed()


# ----------------------------------------------------------------------------- what the class covers


def test_covered_ops_have_one_recipe_for_both_sides():
    assert _op_class.covers("mm") and _op_class.covers("attention.core.gqa")
    assert _op_class.recipe("mm") is mm_recipe and _op_class.recipe("attention.core.gqa") is attn_recipe
    for op in ("attention.core.mla", "norms.mla", "conv.causal", "moe.route", "embedding.lookup", "mmx"):
        assert not _op_class.covers(op), op
    # the GatedDeltaNet layer joined the class (ops/gdn/hetero_recipe*.py; ops/tests/test_op_class_gdn_cpu.py holds
    # that both sides bind one recipe id and digest for each)
    for op in ("gdn.core", "gdn.l2norm", "gdn.gating", "conv.short"):
        assert _op_class.covers(op), op
    # the sequence operators of the 27B model (ops/*/hetero_recipe*.py; each has its own recipe test)
    for op in ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final", "norms.gated_out", "norms.qk", "rope.apply",
               "mlp.act", "attention.gate", "logprobs.head", "logprobs.lm_head_slice", "logprobs.log_softmax",
               "residual.add.attn", "residual.add.mlp", "embed.lookup"):
        assert _op_class.covers(op), op
    assert set(_op_class.SEAM_PACKAGES) == {"gqa", "norms", "logprobs", "rope", "gdn", "conv"}
    for seam in _op_class.SEAM_PACKAGES:
        assert set(_op_class.SEAM_PACKAGES[seam]) == set(env.CLASSES)
        assert seam in _dispatch.FAMILIES


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_both_sides_declare_the_same_impls(arch):
    import importlib

    for family, recipe in (("mm.mm", mm_recipe), ("attention.gqa", attn_recipe)):
        spec = importlib.import_module(f"isoexec.ops.{family}_{SIDE[arch]}.spec")
        assert spec.IMPLS is recipe.IMPLS
        assert spec.ARCH == arch and spec.OP_CLASS == SIDE[arch] and spec.TWIN_OP_CLASS == env.TWIN[SIDE[arch]]
        for impl in spec.IMPLS:
            assert impl.supported_archs == frozenset({"sm90", "sm100"})
            # the registry's twin_class equates distinct impl ids of one op: the two GQA cores are such a pair,
            # the single GEMM impl id is not (core/tests/test_op_gate_alignment_cpu.py refuses a lone member)
            assert impl.twin_class == (recipe.TWIN_CLASS if len(spec.IMPLS) > 1 else "")


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_the_registry_declares_the_class_impls(live, arch):
    from isoexec.core.registry import TWIN_PROOFS

    live(arch, op_class="hetero")
    registry = _resolve.registry()
    assert registry.ops["mm"].impls[mm_recipe.IMPL_ID].version == mm_recipe.VERSION
    assert set(registry.ops["attention.core.gqa"].impls) == {attn_recipe.TRAINER_IMPL, attn_recipe.PAGED_IMPL}
    assert _resolve.declared_version("mm", mm_recipe.IMPL_ID, site="t") == mm_recipe.VERSION
    for recipe in (mm_recipe, attn_recipe):
        batteries = TWIN_PROOFS[recipe.TWIN_CLASS]
        assert any("sm90_100" in b for b in batteries) and any("sm100_90" in b for b in batteries)
    live(arch)  # without the class the arch family's GQA impls are the declared ones; mm keeps every impl
    assert attn_recipe.TRAINER_IMPL not in _resolve.registry().ops["attention.core.gqa"].impls
    assert mm_recipe.IMPL_ID in _resolve.registry().ops["mm"].impls


# ----------------------------------------------------------------------------- refusal, no silent fallback

UNCOVERED_OPS = ("norms.mla", "attention.core.mla", "moe.route")


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
@pytest.mark.parametrize("op", UNCOVERED_OPS)
def test_an_uncovered_op_refuses_at_resolution(live, arch, op):
    live(arch, op_class="hetero")
    with pytest.raises(_op_class.OpClassRefusal) as err:
        _resolve.resolve(op, site="layer.3.site")
    text = str(err.value)
    assert op in text and SIDE[arch] in text and "layer.3.site" in text and env.INCOMPLETE_ENV in text
    assert _op_class.fell_back() == {}


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_an_uncovered_seam_refuses_where_it_is_used(live, arch):
    live(arch, op_class="hetero")
    for call in (lambda: _dispatch.backend_module("moe", "integration"),
                 lambda: _resolve.kernel_package("moe", op="moe.route", site="s"),
                 lambda: _dispatch.exported("moe", "x", {"x": ("integration", None)})):
        with pytest.raises(_op_class.OpClassRefusal, match="has no implementation of 'seam:"):
            call()
    # a covered seam resolves to the class package, never the arch family's
    assert _resolve.kernel_package("gqa", op="attention.core.gqa", site="s") == CLASS_GQA[arch]


def test_process_wide_installs_of_uncovered_seams_are_not_applied(live, monkeypatch):
    live("sm90", op_class="sm90_100")
    called = []
    covered = {"gdn.conv_sm90_100"}     # the class's own install seam: applied (test_op_class_gdn_cpu.py)

    def integration(pkg):
        called.append(pkg)
        if pkg not in covered:
            pytest.fail(f"installed {pkg}")
        return type("_Integration", (), {"install": staticmethod(lambda: True)})

    monkeypatch.setattr(_dispatch, "_integration", integration)
    out = _dispatch.install_arch_impls()
    assert set(called) == covered and out
    assert {pkg for pkg, active in out.items() if active} == covered      # no arch family's install is applied
    assert {pkg for pkg in out if "90_100" in pkg} == covered


def test_the_incomplete_switch_falls_back_loudly_and_is_recorded(live, capsys):
    live("sm90", op_class="sm90_100", incomplete="1")
    _op_class.guard("norms.mla", site="layer.0.norm")
    _op_class.guard("norms.mla", site="layer.1.norm")
    _op_class.guard_seam("moe", "moe.moe_sm90", site="s")
    out = capsys.readouterr().out
    assert out.count("[ISOEXEC-OP-CLASS] INCOMPLETE FAMILY") == 2          # once per op, not per site
    assert "'norms.mla'" in out and "'seam:moe'" in out and "NOT a cross-device twin" in out
    assert set(_op_class.fell_back()) == {"norms.mla", "seam:moe"}
    assert _op_class.record()["incomplete"] == "arch-family:sm90"
    assert _op_class.side_record()["fell_back"] == _op_class.fell_back()
    # covered ops are still the class's under the switch
    assert _dispatch.selected("gqa") == CLASS_GQA["sm90"]
    _op_class.guard("mm", site="s")
    assert "mm" not in _op_class.fell_back()


# ----------------------------------------------------------------------------- the twin record


def test_the_token_draw_is_its_own_recipe_in_the_record(live):
    """The engine's token draw (temperature, top-k, top-p, Gumbel-max, lowest column) is a recipe of the class with its
    own digest, next to the log-softmax's, which it leaves unchanged; both sides record it."""
    from isoexec.core.registry import TWIN_PROOFS
    from isoexec.ops.logprobs import hetero_recipe as lp_recipe
    from isoexec.ops.logprobs import hetero_recipe_draw as draw_recipe

    assert _op_class.recipe("logprobs.draw") is draw_recipe
    assert _op_class.recipe("logprobs.log_softmax") is lp_recipe and _op_class.recipe("logprobs.shard_sample") is lp_recipe
    batteries = TWIN_PROOFS[draw_recipe.TWIN_CLASS]
    assert any("sm90_100" in b for b in batteries) and any("sm100_90" in b for b in batteries)
    assert draw_recipe.constants()["head"] == lp_recipe.SHARD_SAMPLE_IMPL
    assert draw_recipe.VERSION == 2 and draw_recipe.constants()["draw_kernel"] == draw_recipe.DRAW_KERNEL
    # the draw kernel's sources are its own: the log-softmax recipe's files (and digest) do not include them
    assert not set(draw_recipe.draw_source_files()) & set(lp_recipe.source_files())
    for arch, cls in (("sm90", "sm90_100"), ("sm100", "sm100_90")):
        live(arch, op_class=cls)
        assert _op_class.record()["recipes"]["logprobs.draw"] == {
            "recipe": draw_recipe.RECIPE_ID, "impl": draw_recipe.IMPL_ID, "version": draw_recipe.VERSION,
            "digest": draw_recipe.digest()}


def test_the_two_sides_report_the_same_record(live):
    live("sm90", op_class="sm90_100")
    hopper, hopper_side = _op_class.record(), _op_class.side_record()
    live("sm100", op_class="sm100_90")
    blackwell, blackwell_side = _op_class.record(), _op_class.side_record()
    assert hopper == blackwell
    assert hopper["twin_class"] == env.TWIN_CLASS_ID and hopper["incomplete"] is False
    assert hopper["recipes"]["mm"] == {"recipe": mm_recipe.RECIPE_ID, "impl": mm_recipe.IMPL_ID,
                                       "version": mm_recipe.VERSION, "digest": mm_recipe.digest()}
    assert hopper["recipes"]["attention.core.gqa"]["digest"] == attn_recipe.digest()
    assert (hopper_side["side"], hopper_side["twin_side"]) == ("sm90_100", "sm100_90")
    assert (blackwell_side["side"], blackwell_side["twin_side"]) == ("sm100_90", "sm90_100")
    _op_class.require_same_record(hopper, blackwell, who="trainer", here="engine")
    _op_class.require_same_record(None, None, who="trainer")


def test_either_side_refuses_a_mismatch(live):
    import copy

    live("sm90", op_class="sm90_100")
    mine = _op_class.record()
    with pytest.raises(_op_class.OpClassRefusal, match="op_class.missing: trainer runs no op class"):
        _op_class.require_same_record(mine, None, who="trainer", here="engine")
    with pytest.raises(_op_class.OpClassRefusal, match="op_class.missing: engine runs no op class"):
        _op_class.require_same_record(None, mine, who="trainer", here="engine")
    for op in mine["recipes"]:
        theirs = copy.deepcopy(mine)
        theirs["recipes"][op]["digest"] = "0" * 24
        with pytest.raises(_op_class.OpClassRefusal, match=f"op_class.recipes.{op}"):
            _op_class.require_same_record(mine, theirs, who="trainer")
        with pytest.raises(_op_class.OpClassRefusal, match=f"op_class.recipes.{op}"):
            _op_class.require_same_record(theirs, mine, who="engine")
    theirs = copy.deepcopy(mine)
    del theirs["recipes"]["mm"]
    with pytest.raises(_op_class.OpClassRefusal, match="op_class.recipes.mm"):
        _op_class.require_same_record(mine, theirs, who="trainer")


def test_the_record_carries_the_declared_d_max(live, monkeypatch):
    """Two processes at different ISOEXEC_PIK_LEAVES bind the same digests and cut a row-parallel K differently."""
    live("sm100", op_class="sm100_90")
    monkeypatch.setenv("ISOEXEC_PIK_LEAVES", "4")
    four = _op_class.record()
    monkeypatch.setenv("ISOEXEC_PIK_LEAVES", "8")
    eight = _op_class.record()
    assert (four["d_max"], eight["d_max"]) == (4, 8) and four["recipes"] == eight["recipes"]
    with pytest.raises(_op_class.OpClassRefusal, match="op_class.d_max"):
        _op_class.require_same_record(four, eight, who="trainer", here="engine")


def test_an_incomplete_class_is_a_twin_of_its_own_arch_only(live):
    live("sm90", op_class="sm90_100", incomplete="1")
    hopper_dev = _op_class.record()
    live("sm100", op_class="sm100_90", incomplete="1")
    blackwell_dev = _op_class.record()
    live("sm100", op_class="sm100_90")
    blackwell = _op_class.record()
    _op_class.require_same_record(hopper_dev, dict(hopper_dev), who="trainer")       # same arch, same switch
    for a, b in ((hopper_dev, blackwell_dev), (hopper_dev, blackwell), (blackwell, hopper_dev)):
        with pytest.raises(_op_class.OpClassRefusal, match="op_class.incomplete"):
            _op_class.require_same_record(a, b, who="trainer")


def test_the_schedule_check_refuses_a_class_on_one_party(live):
    """verl's start-up comparison (``target_batch.require_same_schedule``) carries the class record."""
    from isoexec.ops.attention import target_batch
    from isoexec.ops.attention.target_batch import require_same_schedule, schedule_record

    Refusal = target_batch.Refusal

    live("sm90")
    plain = schedule_record()
    live("sm90", op_class="sm90_100")
    hopper = schedule_record()
    live("sm100", op_class="sm100_90")
    blackwell = schedule_record()
    assert hopper["op_class"] == blackwell["op_class"]
    require_same_schedule({"op_class": hopper["op_class"]}, {"op_class": blackwell["op_class"]}, who="trainer")
    with pytest.raises(Refusal, match="attention_schedule.op_class"):
        require_same_schedule(hopper, plain, who="trainer")
    with pytest.raises(Refusal, match="attention_schedule.op_class"):
        require_same_schedule(plain, hopper, who="engine")
    stale = {**hopper, "op_class": {**hopper["op_class"], "recipes": {**hopper["op_class"]["recipes"],
                                                                     "mm": {"digest": "0" * 24}}}}
    with pytest.raises(Refusal, match=r"attention_schedule.op_class.recipes.mm"):
        require_same_schedule(hopper, stale, who="trainer")


# ----------------------------------------------------------------------------- mm / pik bindings (no kernel runs)


def test_pik_row_parallel_plan_is_the_recipe_tree(live, monkeypatch):
    torch = pytest.importorskip("torch")
    from isoexec.ops.collectives import pik_tp_invariant as tp

    live("sm90")
    monkeypatch.delenv("ISOEXEC_PIK_LEAF_DTYPE", raising=False)
    monkeypatch.delenv("ISOEXEC_PIK_LEAVES", raising=False)
    assert tp._leaf_dtype() == torch.bfloat16 and tp._num_leaves() == 8          # the arch family's defaults
    live("sm90", op_class="sm90_100")
    assert tp._leaf_dtype() == torch.float32 and tp._num_leaves() == mm_recipe.ROW_LEAVES
    monkeypatch.setenv("ISOEXEC_PIK_LEAF_DTYPE", "fp32")
    assert tp._leaf_dtype() == torch.float32
    monkeypatch.setenv("ISOEXEC_PIK_LEAF_DTYPE", "bf16")
    with pytest.raises(ValueError, match="FP32 row-parallel leaves"):
        tp._leaf_dtype()
    # The leaf count is the deployment's declared d_max and the recipe's S is the schedule policy's output for
    # it (ops/mm/hetero_recipe.schedule; was: a fixed 8, any other declaration refused). Every power of two the
    # kernels of both devices hold is a legal declaration; one above that refuses.
    for declared in (1, 2, 4, 8, 16):
        monkeypatch.setenv("ISOEXEC_PIK_LEAVES", str(declared))
        assert tp._num_leaves() == declared == mm_recipe.row_segments(6144, declared)
    monkeypatch.setenv("ISOEXEC_PIK_LEAVES", "32")
    with pytest.raises(ValueError, match="hold at most 16 segments"):
        tp._num_leaves()


def test_trainer_reads_the_class_provider_marker():
    from isoexec.ops.mm import trainer

    def provider(a, b, bias=None):
        raise AssertionError

    provider._isoexec_hetero_impl = mm_recipe.IMPL_ID
    assert trainer._live_impl_id(provider) == mm_recipe.IMPL_ID


def test_attention_plan_gives_every_row_its_own_border():
    import random

    from isoexec.ops.attention.hetero_attn import plan

    rng = random.Random(7)
    shapes = [
        ([5], [5]), ([1] * 6, [10, 10, 11, 4000, 4001, 9000]), ([0, 3, 0], [7, 9, 0]),
        ([100, 1, 1, 37], [100, 8193, 500, 8192]), ([4000, 30, 4000], [4000, 30, 4000]),
    ]
    for _ in range(200):
        n = rng.randint(1, 40)
        k = [rng.choice([1, 2, 127, 128, 129, 1000, 8191, 8192, 8193, rng.randint(1, 20000)]) for _ in range(n)]
        shapes.append(([rng.choice([0, 1, kk, rng.randint(1, kk)]) for kk in k], k))
    for q, k in shapes:
        for ratio in (1, 4, 8):
            for cells in (None, 4096, 1 << 22):
                rects = plan.plan(q, k, ratio=ratio, max_cells=cells)
                plan.check(rects, q, k)
                assert rects == plan.plan(q, k, ratio=ratio, max_cells=cells)
                if cells is not None:
                    assert all(r.batch * r.Sk <= cells or r.batch == 1 for r in rects)
    with pytest.raises(ValueError, match="suffix of the keys"):
        plan.plan([3], [2])
    # uniform decode and a single prefill are one rectangle each, without dropped rows
    (r,) = plan.plan([1] * 64, [777] * 64, ratio=4)
    assert (r.batch, r.Sq, r.Sk, set(r.row0)) == (64, 1, 777, {0})
    (r,) = plan.plan([4096], [4096])
    assert (r.batch, r.Sq, r.Sk, r.row0) == (1, 4096, 4096, (0,))
