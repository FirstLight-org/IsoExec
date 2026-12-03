"""The class's ``attention.gate`` recipe on the CPU: registration on both sides, the source's rounding points,
digest. Elementwise: the schedule policy has nothing to schedule. Builds nothing."""

from __future__ import annotations

import re

import pytest

from isoexec.core import op_class_env as env
from isoexec.ops import _dispatch, _hetero_source as hs, _op_class, _resolve
from isoexec.ops.attention import hetero_recipe_gate as recipe

SIDE = {"sm90": "sm90_100", "sm100": "sm100_90"}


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


def test_no_reduction_so_no_schedule_and_no_hardware_specification():
    assert recipe.REDUCTIONS == () and recipe.constants()["reductions"] == []
    assert recipe.HEADS_27B == {tp: 24 // tp for tp in (1, 2, 4, 8)} and recipe.HEAD_DIM_27B == 256


def test_the_source_states_every_rounding_point_and_is_arch_portable():
    cu = (recipe.CSRC / "gate.cu").read_text()
    code = "\n".join(line.split("//")[0] for line in cu.splitlines())
    for banned in ("wgmma", "tcgen05", "mma.sync", "__fdividef", "__CUDA_ARCH__", "fmaf", " / (", "132"):
        assert banned not in code, banned
    # the one arch-conditional part is the launch (PDL on the sm_100a build): nothing numeric inside it
    for block in re.findall(r"#if \w+_PDL\n(.*?)#(?:else|endif)", code, re.S):
        assert "_rn(" not in block and "exp" not in block and any(
            k in block for k in ("griddepcontrol", "cudaLaunchKernelEx", "pdl_begin();")), block
    assert "__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)))" in code
    assert "__fmul_rn(lo(xw), sigmoid_rn(lo(gw)))" in code
    # no bare float operator on a value path: every float product / sum / quotient is an intrinsic
    assert not re.search(r"\b(?:sg|dy|x|g|dx|dg)\s*[*+/-]\s*(?:sg|dy|x|g|1\.0f)\b", code)
    assert len(recipe.digest()) == 24 and recipe.digest() == hs.recipe_digest(recipe.constants(), recipe.source_digest())
    assert recipe.BINDING in recipe.source_files()


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_both_sides_bind_the_one_recipe(live, arch):
    import importlib

    spec = importlib.import_module(f"isoexec.ops.attention.gate_{SIDE[arch]}.spec")
    assert spec.IMPLS is recipe.IMPLS and spec.ARCH == arch and spec.OP_CLASS == SIDE[arch]
    assert spec.TWIN_OP_CLASS == env.TWIN[SIDE[arch]]
    assert _op_class.recipe("attention.gate") is recipe
    live(arch, op_class="hetero")
    bound = _resolve.resolve("attention.gate", site="t", gate="sigmoid")
    assert (bound.impl, bound.version, bound.provider) == (recipe.IMPL_ID, 1, f"ops.attention.gate_{SIDE[arch]}")
    assert bound.inputs == {"recipe_digest": recipe.digest()}
    with pytest.raises(_resolve.ResolutionError, match="sigmoid gate only"):
        _resolve.resolve("attention.gate", site="t", gate="swish")
    live(arch)
    assert _resolve.resolve("attention.gate", site="t", gate="sigmoid").impl == "compiled_sigmoid_gate_fp32"
