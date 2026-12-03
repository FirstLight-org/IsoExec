"""The class's norm recipe on the CPU: schedule == policy on the 27B widths, the bound kernel plan == the
recipe, the literal reference == the arch family's own statement, registration on both sides. Builds nothing."""

from __future__ import annotations

import re

import pytest
import torch

from isoexec.core import op_class_env as env
from isoexec.ops import _dispatch, _hetero_corpus as C, _hetero_source as hs, _op_class, _resolve
from isoexec.ops import schedule_policy as policy
from isoexec.ops.norms import hetero_recipe as recipe
from isoexec.ops.norms.hetero_norms import reference as R

SIDE = {"sm90": "sm90_100", "sm100": "sm100_90"}
SUPPORTED = (128, 384) + tuple(range(256, 16384 + 1, 256))


@pytest.fixture
def live(monkeypatch):
    def pin(arch, op_class=None):
        monkeypatch.setattr(_dispatch, "ARCH", arch)
        monkeypatch.delenv(env.INCOMPLETE_ENV, raising=False)
        monkeypatch.delenv(env.CLASS_ENV, raising=False) if op_class is None else monkeypatch.setenv(env.CLASS_ENV, op_class)
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    yield pin
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    _op_class._reset_for_tests()


def test_the_schedule_is_the_policy_output_on_the_27b_widths():
    assert policy.VERSION == recipe.POLICY_VERSION == "7.4"
    assert recipe.WIDTHS_27B == {"hidden": 5120, "gdn_value_head": 128}
    cap = policy.lanes(recipe.ACCUMULATORS)
    for n in recipe.WIDTHS_27B.values():
        # rule 3, no hardware specification, an unsharded axis: one segment, the row
        assert recipe.segment(n) == policy.reduce(n // recipe.HIDDEN_SHARDS) == policy.Segments(n, 1, "tree")
        L, K = recipe.lanes(n)
        leaves = recipe.segment(n).S // recipe.LEAF
        assert L <= cap and leaves % L == 0 and L * K * recipe.LEAF == n
        assert 2 * L > cap or leaves % (2 * L), "L is the LARGEST power of two <= policy.lanes(A) dividing S / leaf"
    assert recipe.lanes(5120) == (32, 20) and recipe.lanes(128) == (16, 1)


def test_the_hardware_specification_is_one_value_the_deployment_minimum():
    from isoexec.ops.norms.norms_sm90 import reference as sm90_reference
    from isoexec.ops.norms.norms_sm100 import schedule as sm100_schedule

    family = {"sm90": sm90_reference.lanes(5120)[0], "sm100": sm100_schedule.lanes(5120)[0]}
    assert family == recipe.FAMILY_ACCUMULATORS_AT_5120 == {"sm90": 32, "sm100": 128}   # the families differ today
    assert recipe.ACCUMULATORS == min(family.values()) == 32
    assert recipe.constants()["accumulators"] == 32 and recipe.constants()["lanes_27b"] == {"gdn_value_head": [16, 1],
                                                                                           "hidden": [32, 20]}


def test_the_bound_kernel_plan_is_the_recipe():
    """``csrc/plan.h::fwd_lanes`` (read as text) and the instantiated widths against the recipe's (L, K)."""
    plan = (recipe.CSRC / "plan.h").read_text()
    body = " ".join(plan[plan.index("inline Lanes fwd_lanes(int64_t n) {"):].split("\n}\n", 1)[0].split())
    m = re.search(r"if \(n % (\d+) == 0\) return \{(\d+), int\(n / (\d+)\)\}; TORCH_CHECK\(n == (\d+) \|\| n == (\d+),"
                  r".*\); return \{(\d+), int\(n / (\d+)\)\};", body)
    assert m, body
    mod, la, da, n1, n2, lb, db = map(int, m.groups())
    for n in SUPPORTED:
        header = (la, n // da) if n % mod == 0 else (lb, n // db)
        assert n % mod == 0 or n in (n1, n2)
        assert header == recipe.lanes(n), n
        assert recipe.supported(n)
    assert not recipe.supported(5000) and not recipe.supported(0)
    launch = (recipe.CSRC / "launch_fwd.cu").read_text()
    assert "X(20, 32)" in launch                                  # N = 5120: K = 20, L = 32
    assert re.search(r"#define GATED_WIDTHS\(X\) X\(1, 16\)", launch)  # N = 128: K = 1, L = 16
    fwd = (recipe.CSRC / "fwd.cuh").read_text()
    assert "acc = __fadd_rn(acc, __fmul_rn(v[c], v[c]));" in fwd and "__frsqrt_rn(__fadd_rn(__fdiv_rn(ssq, float(n)), eps))" in (
        recipe.CSRC / "common.cuh").read_text()


def test_the_literal_reference_is_the_stated_dag():
    """``reference.py`` (built from ``recipe.members`` / ``strides``) == norms_sm90's own executable statement."""
    from isoexec.ops.norms.norms_sm90 import reference as F

    for n in (5120, 128, 2048, 384):
        x = C.bf16(f"t|{n}", (37, n), 3.0)
        w = C.bf16(f"w|{n}", (n,), 0.5, specials=False)
        assert C.same(R.row_sum_of_squares(x), F.row_sum_of_squares(x))
        for zc in (False, True):
            assert C.same(R.rms_norm(x, w, 1e-6, zc), F.rms_norm(x, w, 1e-6, zc))
    assert sorted(c for lane in range(32) for c in recipe.members(5120, lane)) == list(range(5120))
    assert recipe.members(5120, 3)[:9] == (24, 25, 26, 27, 28, 29, 30, 31, 280) and recipe.strides(5120) == (16, 8, 4, 2, 1)
    x, r = C.bf16("t|x", (9, 5120), 3.0), C.bf16("t|r", (9, 5120), 3.0)
    y, h = R.add_rms_norm(x, r, C.bf16("w|5120", (5120,), 0.5, specials=False), 1e-6, True)
    assert C.same(h, x + r) and y.dtype == torch.bfloat16


def test_the_source_is_arch_portable_and_digested():
    text = "".join(p.read_text() for p in recipe.source_files() if p.suffix != ".py")
    for banned in ("wgmma", "tcgen05", "mma.sync", "__fdividef", "__CUDA_ARCH__", "cutlass", "fmaf("):
        assert banned not in text, banned
    # the one arch-conditional part is the launch (PDL on the sm_100a build): nothing numeric inside it
    for block in re.findall(r"#if \w+_PDL\n(.*?)#(?:else|endif)", text, re.S):
        assert "_rn(" not in block and "exp" not in block and any(
            k in block for k in ("griddepcontrol", "cudaLaunchKernelEx", "pdl_begin();")), block
    assert len(recipe.digest()) == 24 and recipe.digest() == hs.recipe_digest(recipe.constants(), recipe.source_digest())
    assert recipe.source_digest() == hs.files_digest(recipe.source_files())
    assert hs.recipe_digest({**recipe.constants(), "accumulators": 128}, recipe.source_digest()) != recipe.digest()
    assert hs.TOOLKIT == "13.0"


def test_the_owner_collective_epilogue_admits_the_class_norm_apart_from_the_arch_familys():
    """pik's fused add + RMSNorm epilogue admits a norm program by impl id. The class's id is not on the arch
    family's list (unchanged); it is on the class list, whose members fuse only after the owner path's live bit
    compare against this recipe's standalone kernel (``pik_owner_hetero_class_gpu.py``)."""
    owner = (recipe.CSRC.parents[2] / "collectives" / "pik" / "owner.py").read_text()
    m = re.search(r"_NORM_IMPLS = frozenset\(\{([^}]*)\}\)", owner)
    assert m and recipe.ADD_RMS_IMPL not in m.group(1) and '"sm90_add_rms_v1"' in m.group(1)
    c = re.search(r"_CLASS_NORM_IMPLS = frozenset\(\{([^}]*)\}\)", owner)
    assert c and c.group(1).strip() == f'"{recipe.ADD_RMS_IMPL}"'
    # the epilogue is the 32-lane program: the class norm must be that at every width a pair defers at
    assert all(recipe.lanes(n)[0] == 32 for n in range(256, 16384 + 1, 256))


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_both_sides_bind_the_one_recipe(live, arch):
    import importlib

    spec = importlib.import_module(f"isoexec.ops.norms.norms_{SIDE[arch]}.spec")
    assert spec.IMPLS is recipe.IMPLS and spec.ARCH == arch and spec.OP_CLASS == SIDE[arch]
    assert all(i.supported_archs == frozenset({"sm90", "sm100"}) and not i.twin_class for i in spec.IMPLS)
    for op in (*recipe.RMS_STAGES, "norms.gated_out"):
        assert _op_class.recipe(op) is recipe
    assert not _op_class.covers("norms.mla")
    assert _op_class.SEAM_PACKAGES["norms"][SIDE[arch]] == f"norms.norms_{SIDE[arch]}"
    live(arch, op_class="hetero")
    assert _dispatch.selected("norms") == f"norms.norms_{SIDE[arch]}"
    from isoexec.ops import norms

    # the facade's names resolve to this side's binding (``recipe`` is the kernel's plan query, not a module)
    assert callable(norms.recipe) and callable(norms.rms_norm) and norms.supported_width(5120) and norms.RECIPE_VERSION == 1
    rec = _op_class.record()["recipes"]
    assert rec["norms.rms"] == rec["norms.gated_out"] == {"recipe": recipe.RECIPE_ID, "impl": recipe.IMPL_ID,
                                                           "version": recipe.VERSION, "digest": recipe.digest()}
    for stage in recipe.RMS_STAGES:
        bound = _resolve.resolve(stage, site="t", convention="rms_zero_centered", width=5120)
        assert (bound.impl, bound.version, bound.provider) == (recipe.RMS_IMPL, 1, f"ops.norms.norms_{SIDE[arch]}")
        fused = _resolve.resolve(stage, site="t", convention="rms_zero_centered", width=5120, residual="residual.add.mlp")
        assert fused.impl == recipe.ADD_RMS_IMPL and fused.owns == {"residual.add.mlp": recipe.ADD_RMS_IMPL}
    gated = _resolve.resolve("norms.gated_out", site="t", convention="gated_rms_zero_centered", width=128)
    assert gated.impl == recipe.GATED_IMPL
    with pytest.raises(_resolve.ResolutionError):
        _resolve.resolve("norms.rms.final", site="t", convention="rms", width=5000)
    with pytest.raises(_op_class.OpClassRefusal):
        _resolve.resolve("norms.mla", site="t", convention="rms", width=512)
    live(arch)  # without the class: the arch family, untouched
    assert _dispatch.selected("norms") == f"norms.norms_{arch}"
    assert _resolve.resolve("norms.rms.final", site="t", convention="rms", width=5120).impl.startswith(arch)


def test_a_side_refuses_to_run_on_the_other_device(monkeypatch):
    from isoexec.core import arch as core_arch
    from isoexec.ops.norms.hetero_norms.binding import Side

    monkeypatch.setattr(core_arch, "live_device_arch", lambda: "sm90")
    with pytest.raises(RuntimeError, match="runs on sm100 devices"):
        Side.ext(type("S", (), {"arch": "sm100", "_ext": None, "_ready": False})())
    # ... also when the extension was already BUILT in this process (building is allowed anywhere)
    with pytest.raises(RuntimeError, match="runs on sm100 devices"):
        Side.ext(type("S", (), {"arch": "sm100", "_ext": object(), "_ready": False})())
