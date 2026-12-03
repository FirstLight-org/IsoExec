"""The heterogeneous GDN recipes: every schedule number is ``schedule_policy``'s output, there is ONE value for
both devices, and it reaches the kernels only through the recipe module (no GPU, no build)."""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

import pytest

from isoexec.ops import schedule_policy as policy
from isoexec.ops.gdn import hetero_recipe as recipe
from isoexec.ops.gdn import hetero_recipe_conv as conv_recipe
from isoexec.ops.gdn.hetero_gdn import KERNELS, TREE

CORE = KERNELS / "core"
HOPPER = KERNELS / "core_sm90"
SIDES = {"sm90": "sm90_100", "sm100": "sm100_90"}


def _strip_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", text, flags=re.S))


def test_the_recipes_are_stated_against_the_current_policy_cpu():
    assert recipe.POLICY_VERSION == policy.VERSION == conv_recipe.POLICY_VERSION
    assert recipe.constants()["schedule"]["policy"] == policy.VERSION


def test_the_recurrence_is_rule_1_on_the_built_block_cpu():
    seg = recipe.segments()
    assert seg == policy.no_merge(max(recipe.BLOCKS))
    assert (seg.S, seg.G, seg.merge) == (64, None, "continued")
    assert recipe.BLOCK == seg.S == recipe.schedule()["recurrence"]["block"]


def test_the_contractions_are_one_segment_reduced_sequentially_in_k16_blocks_cpu():
    for n in (recipe.HEAD_DIM, recipe.BLOCK):
        seg = recipe.contraction(n)
        assert seg == policy.reduce(n, b=recipe.K_STEP)
        assert (seg.S, seg.G, seg.merge) == (n, 1, "tree")        # whole K16 steps, no second segment
    assert recipe.contraction_lanes() == policy.lanes(None) == 1
    assert recipe.K_STEP == 16 and recipe.TENSOR_CORE_INSTRUCTION.startswith("mma.sync.aligned.m16n8k16.")


def test_the_l2_fold_is_one_segment_on_the_policys_lanes_cpu():
    seg = recipe.l2_segments()
    assert seg == policy.reduce(recipe.HEAD_DIM, b=recipe.L2_LEAF) and (seg.S, seg.G) == (128, 1)
    lanes = recipe.l2_lanes()
    assert lanes == policy.lanes(recipe.L2_ACCUMULATORS) == 32
    visits = seg.S // (recipe.L2_LEAF * lanes)
    assert visits == 1 and visits * recipe.L2_LEAF * lanes == seg.S          # one leaf per lane tiles the segment


def test_the_solve_sums_are_lane_reducers_with_one_leaf_per_lane_cpu():
    assert recipe.x_lanes(16) == policy.lanes(recipe.X_BLOCK_ACCUMULATORS) == 4
    assert recipe.x_lanes(64) == policy.lanes(recipe.X_ROW_ACCUMULATORS) == 16
    for terms in (16, 64):
        assert recipe.x_lanes(terms) * recipe.X_LEAF == terms
    with pytest.raises(recipe.RecipeError):
        recipe.x_lanes(32)


def test_the_conv_tap_sum_is_one_sequential_segment_cpu():
    assert conv_recipe.segments() == policy.reduce(conv_recipe.WIDTH)
    assert (conv_recipe.segments().S, conv_recipe.segments().G, conv_recipe.lanes()) == (4, 1, policy.lanes(None))
    text = _strip_comments((KERNELS / "conv" / "common.cuh").read_text())
    chain = re.search(r"float preact\(.*?\{(.*?)\n\}", text, flags=re.S).group(1)
    # the policy's reducer: a sequential chain from a +0 seed, oldest tap first (conv_sm90 recipe v2)
    assert re.sub(r"\s+", " ", chain).strip() == (
        "float acc = 0.f; acc = __fadd_rn(acc, __fmul_rn(w0, h3)); acc = __fadd_rn(acc, __fmul_rn(w1, h2)); "
        "acc = __fadd_rn(acc, __fmul_rn(w2, h1)); acc = __fadd_rn(acc, __fmul_rn(w3, x0)); return acc;")
    assert conv_recipe.SEED == "+0" == conv_recipe.schedule()["taps"]["seed"]
    assert conv_recipe.schedule() == {"policy": policy.VERSION, "taps": {
        "segment": policy.reduce(4).S, "segments": policy.reduce(4).G, "lanes": policy.lanes(None),
        "order": "oldest tap first", "seed": "+0"}}
    assert "__fdividef(a, __fadd_rn(1.f, expf(-a)))" in text      # the SiLU the recipe states


def test_the_bound_schedule_equals_the_policy_output_cpu():
    """What the build receives and what a loaded module must read back, recomputed from the policy alone."""
    block = policy.no_merge(64).S
    lanes = policy.lanes(32)
    step = 16                                   # the k extent of m16n8k16: the exact block b of a contraction
    assert policy.reduce(128, b=step).S == 128 and policy.reduce(64, b=step).S == 64      # whole steps, G = 1
    assert recipe.cuda_defines() == (f"-DGDN_HET_CHUNK={block}", f"-DGDN_HET_L2_LANES={lanes}",
                                     f"-DGDN_HET_K_STEP={step}")
    assert recipe.module_schedule() == {"head_dim": 128, "chunk": block, "l2_lanes": lanes,
                                        "l2_leaf": 128 // lanes, "k_step": 16}
    assert recipe.schedule() == {
        "policy": policy.VERSION,
        "recurrence": {"split": "anchored(64)", "combine": "continued", "block": 64},
        "l2": {"segment": 128, "segments": 1, "lanes": 32, "leaf": 4, "combine": "adjacent-pair tree"},
        "contraction": {"over_d": 128, "over_rows": 64, "segments": 1, "lanes": 1, "k_step": 16,
                        "order": "ascending", "steps_over_d": policy.reduce(128, b=step).S // step,
                        "steps_over_rows": policy.reduce(64, b=step).S // step,
                        "past_the_row": "literal +0 operands", "decode_step_program": "prog.chain64.prune"},
        "solve": {"leaf": 4, "lanes_block": 4, "lanes_rows": 16, "combine": "adjacent-pair tree"},
    }


def test_the_kernel_source_has_no_schedule_value_of_its_own_cpu():
    for root in (CORE, HOPPER):      # both executions take the ONE set of values, from the recipe module
        text = _strip_comments((root / "recipe.cuh").read_text())
        for name in ("GDN_HET_CHUNK", "GDN_HET_L2_LANES", "GDN_HET_K_STEP"):
            assert re.search(rf"#ifndef {name}\s*\n\s*#error", text), f"a build without {name} must not compile"
        assert "constexpr int C = GDN_HET_CHUNK;" in text and "constexpr int NC = GDN_HET_L2_LANES;" in text
        assert "constexpr int CE = D / NC;" in text and "constexpr int KS = GDN_HET_K_STEP;" in text
        assert not re.search(r"constexpr int (C|NC|CE|KS) = \d+;", text)
    hop = _strip_comments((HOPPER / "prefill.cu").read_text())
    assert 'return {{"head_dim", D}, {"chunk", C}, {"l2_lanes", NC}, {"l2_leaf", CE}, {"k_step", KS}};' in hop
    assert 'm.def("schedule", &gdn_hsm90_schedule);' in _strip_comments((HOPPER / "bindings.cpp").read_text())
    for path in sorted(p for p in KERNELS.rglob("*") if p.is_file() and p.suffix != ".md"):
        body = _strip_comments(path.read_text())
        assert not re.search(r"#\s*(define|undef)\s+GDN_HET_", body), path.name
    binds = _strip_comments((CORE / "bindings.cu").read_text())
    for field in ('{"chunk", gdn_hetero::C}', '{"l2_lanes", gdn_hetero::NC}', '{"l2_leaf", gdn_hetero::CE}',
                  '{"k_step", gdn_hetero::KS}', '{"head_dim", gdn_hetero::D}'):
        assert field in binds, field


def test_the_source_reduces_in_the_stated_order_cpu():
    """The reducer interiors the recipe names, read off the source: fma leaves from +0, ascending butterfly,
    adjacent-pair trees, ascending K16 steps."""
    text = re.sub(r"\s+", " ", _strip_comments((CORE / "recipe.cuh").read_text()))
    assert "ss[r] = 0.f; #pragma unroll for (int e = 0; e < CE; ++e) ss[r] = ffma(x[r][e], x[r][e], ss[r]);" in text
    assert "for (int off = 1; off < NC; off *= 2)" in text
    assert "ss[r] = fadd(ss[r], __shfl_xor_sync(0xffffffffu, ss[r], off));" in text
    assert "return __frsqrt_rn(fadd(folded_sum_sq, 1e-6f));" in text
    assert "for (int e = 0; e < 4; ++e) part[c] = ffma(a[4 * c + e], b[4 * c + e], part[c]);" in text
    assert "return -fadd(fadd(part[0], part[1]), fadd(part[2], part[3]));" in text
    assert ("for (int span = 1; span < 16; span *= 2) #pragma unroll for (int c = 0; c + span < 16; c += 2 * span) "
            "part[c] = fadd(part[c], part[c + span]);") in text
    assert text.count("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32") == 2      # mma and its guarded form


def _joined(*subs: str) -> str:
    return " ".join(re.sub(r"\s+", " ", _strip_comments(p.read_text())) for sub in subs
                    for p in sorted((KERNELS / sub).rglob("*")) if p.is_file())


def test_each_execution_uses_only_its_stated_tensor_core_instructions_cpu():
    """The portable witness holds mma.sync.m16n8k16 and nothing else. The chunk-form source holds its chains twice:
    as wgmma (compiled for sm_90a only) and as tcgen05 (compiled for sm_100a only, behind GDN_CHAINS_TCGEN05), the
    same number of sites, each tcgen05 step accumulating; no K step other than 16 anywhere."""
    assert set(recipe.EXECUTIONS) == {"portable", "hopper", "tcgen05"}
    assert recipe.EXECUTIONS["tcgen05"]["dir"] == "core_sm90" and recipe.EXECUTIONS["tcgen05"]["archs"] == ("sm100",)
    assert recipe.EXECUTIONS["portable"] == {"dir": "core", "archs": ("sm90", "sm100"),
                                             "tensor_core": (recipe.TENSOR_CORE_INSTRUCTION,)}
    assert recipe.EXECUTIONS["hopper"]["dir"] == "core_sm90" and recipe.EXECUTIONS["hopper"]["archs"] == ("sm90",)
    assert recipe.constants()["executions"] == json.loads(json.dumps(recipe.EXECUTIONS))     # in the digest
    both = _joined("core", "conv", "reference")
    for foreign in ("wgmma", "tcgen05", "f32x2", "mma.sync.aligned.m16n8k8", "mma.sync.aligned.m16n8k32"):
        assert foreign not in both, f"{foreign}: not an instruction both generations execute"
    assert both.count("mma.sync.aligned.") == 3            # recipe.cuh's two and the reference's single-element dot
    hop = _joined("core_sm90")
    for foreign in ("f32x2", "mma.sync.aligned.m16n8k8", "mma.sync.aligned.m16n8k32"):
        assert foreign not in hop, foreign
    # the two realisations of the chunk chains are alternatives of one preprocessor flag, never both in a build
    from isoexec.ops.gdn.hetero_gdn import _derive

    tile = (KERNELS / "core_sm90" / "tile.cuh").read_text()
    assert tile.index("#if GDN_CHAINS_TCGEN05\n// The chunk chains run on tcgen05") < tile.index("wgmma.mma_async") \
        < tile.index("#endif  // GDN_CHAINS_TCGEN05")
    header = _strip_comments((KERNELS / "core_sm90" / "tc.cuh").read_text())
    assert header.count("tcgen05.mma.cta_group::1.kind::f16") == 1          # one instruction form: M 64, K 16
    assert re.findall(r"tc_mma\(([^;]*)\);", header) == ["c.taddr + col, adesc, bdesc, idesc_hi, true"]
    sites = [new for file, old, new in _derive.TC_EDITS if "wgmma_" in old]
    assert len(sites) == 9 and all(new.count("#if GDN_CHAINS_TCGEN05") == 1 and old in new for file, old, new in _derive.TC_EDITS
                                   if "wgmma_" in old)
    for new in sites:   # every tcgen05 chain stores its seed and issues only accumulating steps
        tc = new[: new.index("#else")]
        assert "tc_seed(tc, " in tc and "tc_seeded(tc);" in tc and "tc_step(tc, " in tc and "tc_mma(" not in tc
    assert "tc_mma(" not in "".join(_strip_comments(p.read_text()) for p in (KERNELS / "core_sm90").iterdir() if p.name != "tc.cuh")
    from isoexec.ops.gdn.hetero_gdn import _extension as ext

    assert ext.TCGEN05_FLAG == "-DGDN_CHAINS_TCGEN05=1"
    shapes = set(re.findall(r"wgmma\.mma_async\.sync\.aligned\.(m\d+n\d+k\d+)\.f32\.bf16\.bf16", hop))
    assert shapes == {"m64n16k16", "m64n32k16", "m64n64k16", "m64n128k16"}          # every wgmma is one K16 step
    assert not re.search(r"wgmma\.mma_async\.sync\.aligned\.m\d+n\d+k(?!16\.)", hop)
    assert hop.count("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32") == hop.count("mma.sync.aligned.") == 1
    from isoexec.ops.gdn.hetero_gdn import _extension

    assert all(s.startswith("core_sm90/") for s in _extension.HOPPER_SOURCES)
    assert all(s.startswith("core/") for s in _extension.CORE_SOURCES)      # what sm_100a compiles: no wgmma
    for root in ("core", "core_sm90"):
        every = _joined(root)
        for ks_loop in ("for (int ks = 0; ks < 8; ++ks)", "for (int ks = 0; ks < 4; ++ks)"):
            assert ks_loop in every                                # k-steps only ever ascend
        assert "--ks" not in every


def test_decode_runs_the_k_step_skip_with_literal_zero_coefficients_cpu():
    """The schedule's chain over a chunk's rows is its four K16 steps with +0 past the row; both executions'
    decode runs the proved step program (steps 0 .. row div 16) and stores the coefficients past the row as
    literal +0."""
    assert recipe.DECODE_STEP_PROGRAM == "prog.chain64.prune"
    assert recipe.schedule()["contraction"]["steps_over_rows"] == recipe.BLOCK // recipe.K_STEP == 4
    assert recipe.schedule()["contraction"]["past_the_row"] == "literal +0 operands"
    assert recipe.schedule()["contraction"]["decode_step_program"] == recipe.DECODE_STEP_PROGRAM
    for row in range(recipe.BLOCK):
        steps = recipe.decode_k16_steps(row)
        assert steps == tuple(range(row // 16 + 1)) and steps[0] == 0        # step 0 always runs
    with pytest.raises(recipe.RecipeError):
        recipe.decode_k16_steps(64)
    port = re.sub(r"\s+", " ", _strip_comments((CORE / "decode.cu").read_text()))
    assert "switch (B)" in port and port.count("mask_rows(a[NS - 1], 16 * (NS - 1), j, tq);") == 3
    for n in (1, 2, 3, 4):
        assert f"chains(std::integral_constant<int, {n}>{{}});" in port
    assert "sm.xu[m] = m <= j ? xu_entry(x, sm.beta[m]) : uint16_t(0);" in port
    assert "sm.xw[m] = m <= j ? xw_entry(x, sm.beta[m], sm.gam[m]) : uint16_t(0);" in port
    hop = re.sub(r"\s+", " ", _strip_comments((HOPPER / "decode.cu").read_text()))
    assert "switch (B)" in hop and "if (ks > B) break;" in hop


def test_the_build_passes_exactly_the_recipe_definitions_cpu(monkeypatch):
    from isoexec.ops import _hetero_build as hb
    from isoexec.ops.gdn.hetero_gdn import _extension

    seen = {}

    class _Mod:
        def schedule(self):
            return list(recipe.module_schedule().items())

    def fake(name, arch, tree, sources, **kw):
        seen[(name, arch)] = (tree, tuple(sources), kw)
        return _Mod()

    monkeypatch.setattr(hb, "build", fake)
    monkeypatch.setattr(_extension, "require_toolkit", lambda: None)
    _extension.core.cache_clear()
    _extension.core_hopper.cache_clear()
    try:
        for arch in ("sm90", "sm100"):
            _extension.core(arch)
        a, b = seen[("gdn_core", "sm90")], seen[("gdn_core", "sm100")]
        assert a == b, "the two targets must receive the same tree, sources and definitions"
        assert a[0] == TREE and a[1] == _extension.CORE_SOURCES
        defines = [f for f in a[2]["extra_cuda_flags"] if f.startswith("-D")]
        assert tuple(defines) == recipe.cuda_defines()
        # the Hopper execution: sm_90a only, the same tree and the same definitions
        _extension.core_hopper()
        assert [key for key in seen if key[0] == "gdn_core_wg"] == [("gdn_core_wg", "sm90")]
        h = seen[("gdn_core_wg", "sm90")]
        assert h[0] == TREE and h[1] == _extension.HOPPER_SOURCES
        assert tuple(f for f in h[2]["extra_cuda_flags"] if f.startswith("-D")) == recipe.cuda_defines()
        assert tuple(h[2]["extra_cuda_flags"]) == tuple(a[2]["extra_cuda_flags"])
    finally:
        _extension.core.cache_clear()
        _extension.core_hopper.cache_clear()


def test_a_module_built_with_another_schedule_is_refused_cpu(monkeypatch):
    from isoexec.ops import _hetero_build as hb
    from isoexec.ops.gdn.hetero_gdn import _extension

    class _Mod:
        __file__ = "/nowhere/stale.so"

        def schedule(self):
            return list({**recipe.module_schedule(), "chunk": 32}.items())

    monkeypatch.setattr(hb, "build", lambda *a, **k: _Mod())
    monkeypatch.setattr(_extension, "require_toolkit", lambda: None)
    _extension.core.cache_clear()
    _extension.core_hopper.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="compiled with schedule"):
            _extension.core("sm90")
        with pytest.raises(RuntimeError, match="compiled with schedule"):
            _extension.core_hopper()
    finally:
        _extension.core.cache_clear()
        _extension.core_hopper.cache_clear()


def test_another_toolkit_release_is_refused_cpu(monkeypatch):
    from isoexec.ops.gdn.hetero_gdn import _extension

    monkeypatch.setattr(_extension, "toolkit_release", lambda: "13.2.51")
    with pytest.raises(_extension.ToolkitMismatch, match="13.0.88"):
        _extension.require_toolkit()
    assert recipe.constants()["cuda_toolkit"] == conv_recipe.constants()["cuda_toolkit"] == "13.0.88"


def test_the_numerical_profile_is_the_class_profile_cpu():
    from isoexec.ops import _hetero_build as hb

    assert tuple(recipe.NUMERICS_FLAGS) == tuple(hb.NUMERICS_FLAGS) == tuple(conv_recipe.NUMERICS_FLAGS)
    assert "--fmad=false" in recipe.NUMERICS_FLAGS and "--ftz=false" in recipe.NUMERICS_FLAGS


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_both_sides_bind_the_one_recipe_cpu(arch):
    side = SIDES[arch]
    for family, rec in (("gdn", recipe), ("conv", conv_recipe)):
        spec = importlib.import_module(f"isoexec.ops.gdn.{family}_{side}.spec")
        assert spec.IMPLS is rec.IMPLS and spec.ARCH == arch and spec.OP_CLASS == side
        assert spec.TWIN_OP_CLASS == SIDES[{"sm90": "sm100", "sm100": "sm90"}[arch]]
        assert (spec.RECIPE_ID, spec.IMPL_ID, spec.RECIPE_VERSION) == (rec.RECIPE_ID, rec.IMPL_ID, rec.VERSION)
        for impl in spec.IMPLS:
            assert impl.supported_archs == frozenset({"sm90", "sm100"})
            assert impl.impl_id == rec.IMPL_ID and impl.twin_class == ""      # one id: nothing to equate
        integ = importlib.import_module(f"isoexec.ops.gdn.{family}_{side}.integration")
        assert integ.IMPL == rec.IMPL_ID
    core = importlib.import_module(f"isoexec.ops.gdn.gdn_{side}.integration")
    assert tuple(core._OWNED) == ("gdn.l2norm", "gdn.gating")
    assert {s.op for s in recipe.IMPLS} == {"gdn.core", "gdn.l2norm", "gdn.gating"}
    assert {s.op for s in conv_recipe.IMPLS} == {"conv.short"}


def test_the_record_names_no_side_and_changes_with_any_constant_cpu(monkeypatch):
    rec = recipe.record()
    assert "sm90" not in str(rec) and "sm100" not in str(rec)
    assert rec["recipe_digest"] == recipe.digest() and len(recipe.digest()) == 24
    before = recipe.digest()
    recipe.digest.cache_clear()
    monkeypatch.setattr(recipe, "CUDA_TOOLKIT", "13.2.51")
    try:
        assert recipe.digest() != before, "the toolkit release is part of the recipe"
    finally:
        monkeypatch.undo()
        recipe.digest.cache_clear()
    assert recipe.digest() == before
    assert conv_recipe.digest() != recipe.digest()


def test_geometries_outside_the_recipe_refuse_cpu():
    for hk, hv in ((2, 6), (4, 12), (8, 24), (16, 48), (16, 16)):
        assert recipe.refuse_reason(hk, hv, 128, 128) is None
    assert "head dims" in recipe.refuse_reason(16, 48, 64, 128)
    assert "multiple" in recipe.refuse_reason(16, 40, 128, 128)
    with pytest.raises(recipe.RecipeError):
        recipe.check_geometry(16, 48, 128, 256)


def test_importing_the_class_packages_builds_nothing_cpu():
    import subprocess
    import sys

    code = ("import isoexec.ops.gdn.gdn_sm90_100 as a, isoexec.ops.gdn.gdn_sm100_90 as b;"
            "import isoexec.ops.gdn.conv_sm90_100, isoexec.ops.gdn.conv_sm100_90;"
            "import isoexec.ops.gdn.gdn_sm90_100.integration, isoexec.ops.gdn.conv_sm100_90.integration;"
            "import isoexec.ops.gdn.hetero_gdn.engine_state, isoexec.ops.gdn.hetero_gdn.reference;"
            "import isoexec.ops.gdn.hetero_gdn.hopper, isoexec.ops.gdn.hetero_gdn.hopper_integration;"
            "import isoexec.ops.gdn.gdn_sm90_100.ops, isoexec.ops.gdn.gdn_sm90_100.engine_state;"
            "from isoexec.ops.gdn.hetero_gdn import _extension as e;"
            "assert e.core.cache_info().currsize == e.conv.cache_info().currsize == e.reference.cache_info().currsize == 0;"
            "assert e.core_hopper.cache_info().currsize == e.live_core.cache_info().currsize == 0;"
            "print('clean')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                         cwd=str(Path(recipe.__file__).resolve().parents[3]))
    assert out.returncode == 0 and "clean" in out.stdout, (out.stdout[-2000:], out.stderr[-2000:])


def test_the_hopper_side_has_no_per_call_choice_of_execution_cpu():
    """Every entry of the Hopper side is the Hopper execution's own function: no rule on shapes or values picks
    between the two executions (the portable one is a witness the batteries compare against)."""
    from isoexec.ops.gdn.gdn_sm90_100 import ops as side
    from isoexec.ops.gdn.hetero_gdn import hopper, ops_hopper

    for name in ("prefill", "decode", "trainer_forward", "CprState"):
        assert getattr(hopper, name) is getattr(ops_hopper, name) and getattr(side, name) is getattr(ops_hopper, name), name
    assert not hasattr(hopper, "stateless_execution") and set(hopper.EXECUTIONS) == {"hopper", "portable"}