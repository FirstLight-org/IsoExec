"""The class's ``mlp.act`` recipe on the CPU: registration on both sides, the source's rounding points, digest.
Elementwise: the schedule policy has nothing to schedule (asserted as a statement). Builds nothing."""

from __future__ import annotations

import re

import pytest

from isoexec.core import op_class_env as env
from isoexec.ops import _dispatch, _hetero_source as hs, _op_class, _resolve
from isoexec.ops.mlp import hetero_recipe as recipe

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
    assert recipe.SHARD_WIDTHS_27B == {tp: 17408 // tp for tp in (1, 2, 4, 8)}


def test_the_source_states_every_rounding_point_and_is_arch_portable():
    cu = (recipe.CSRC / "silu_mul.cu").read_text()
    code = "\n".join(line.split("//")[0] for line in cu.splitlines())
    for banned in ("wgmma", "tcgen05", "mma.sync", "__fdividef", "__CUDA_ARCH__", "fmaf("):
        assert banned not in code, banned
    # the one arch-conditional part is the launch (PDL on the sm_100a build): nothing numeric inside it
    for block in re.findall(r"#if \w+_PDL\n(.*?)#(?:else|endif)", code, re.S):
        assert "_rn(" not in block and "exp" not in block and any(
            k in block for k in ("griddepcontrol", "cudaLaunchKernelEx", "pdl_begin();")), block
    assert "__fdiv_rn(g, __fadd_rn(1.0f, expf(-g)))" in code and "__fmul_rn(" in code and "__fadd_rn(" in code
    assert len(recipe.digest()) == 24 and recipe.digest() == hs.recipe_digest(recipe.constants(), recipe.source_digest())


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_both_sides_bind_the_one_recipe(live, arch):
    import importlib

    spec = importlib.import_module(f"isoexec.ops.mlp.mlp_{SIDE[arch]}.spec")
    assert spec.IMPLS is recipe.IMPLS and spec.ARCH == arch and spec.OP_CLASS == SIDE[arch]
    assert spec.TWIN_OP_CLASS == env.TWIN[SIDE[arch]]
    assert _op_class.recipe("mlp.act") is recipe
    live(arch, op_class="hetero")
    bound = _resolve.resolve("mlp.act", site="t", activation="silu_mul")
    assert (bound.impl, bound.version, bound.provider) == (recipe.IMPL_ID, recipe.VERSION, f"ops.mlp.mlp_{SIDE[arch]}")
    assert bound.inputs == {"recipe_digest": recipe.digest()}
    assert _op_class.record()["recipes"]["mlp.act"]["digest"] == recipe.digest()
    with pytest.raises(_resolve.ResolutionError):
        _resolve.resolve("mlp.act", site="t", activation="gelu")
    live(arch)
    assert _resolve.resolve("mlp.act", site="t").impl == f"{arch}_fused_v1"
