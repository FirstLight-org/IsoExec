"""The GatedDeltaNet operators inside the heterogeneous op class: selection, resolution, records (no kernel is
built or run; the arch is pinned the way ``test_op_class_cpu.py`` pins it)."""

from __future__ import annotations

from pathlib import Path

import pytest

from isoexec.core import op_class_env as env
from isoexec.ops import _dispatch, _op_class, _resolve
from isoexec.ops.gdn import hetero_recipe as gdn_recipe
from isoexec.ops.gdn import hetero_recipe_conv as conv_recipe

SIDE = {"sm90": "sm90_100", "sm100": "sm100_90"}
NATIVE = {"sm90": ("gdn.gdn_recurrent_sm90", "gdn.conv_sm90"), "sm100": ("gdn.gdn_cpr_sm100", "gdn.conv_sm100")}
REPO = Path(_op_class.__file__).resolve().parents[2]


@pytest.fixture
def live(monkeypatch):
    def pin(arch, op_class=None, incomplete=None, kernel=None):
        monkeypatch.setattr(_dispatch, "ARCH", arch)
        for name, value in ((env.CLASS_ENV, op_class), (env.INCOMPLETE_ENV, incomplete), ("ISOEXEC_GDN_KERNEL", kernel)):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    yield pin
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    _op_class._reset_for_tests()


def test_the_class_covers_the_gdn_layer_ops_with_one_recipe_each():
    for op in ("gdn.core", "gdn.l2norm", "gdn.gating"):
        assert _op_class.covers(op) and _op_class.recipe(op) is gdn_recipe, op
    assert _op_class.covers("conv.short") and _op_class.recipe("conv.short") is conv_recipe
    assert not _op_class.covers("conv.causal") and not _op_class.covers("conv")
    for seam, family in (("gdn", "gdn"), ("conv", "conv")):
        assert seam in _dispatch.FAMILIES
        assert _op_class.SEAM_PACKAGES[seam] == {env.HOPPER_SIDE: f"gdn.{family}_sm90_100",
                                                 env.BLACKWELL_SIDE: f"gdn.{family}_sm100_90"}


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
@pytest.mark.parametrize("kernel", [None, "cpr", "recurrent"])
def test_the_class_package_replaces_every_arch_gdn_kernel(live, arch, kernel):
    """Whatever ``ISOEXEC_GDN_KERNEL`` names, the class binds its own core: the Triton recurrent composition
    (the sm90 default) is never on the heterogeneous path."""
    live(arch, op_class="hetero", kernel=kernel)
    assert _dispatch.selected("gdn") == f"gdn.gdn_{SIDE[arch]}"
    assert _dispatch.selected("conv") == f"gdn.conv_{SIDE[arch]}"
    assert _dispatch.resolved()["gdn"] == f"gdn.gdn_{SIDE[arch]}"
    live(arch, kernel=None)
    assert (_dispatch.selected("gdn"), _dispatch.selected("conv")) == NATIVE[arch]


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_resolution_binds_the_recipe_identity_on_both_sides(live, arch):
    live(arch, op_class="hetero")
    core = _resolve.resolve("gdn.core", site="layer.0.gdn")
    assert (core.impl, core.version, core.provider) == (gdn_recipe.IMPL_ID, gdn_recipe.VERSION,
                                                        f"ops.gdn.gdn_{SIDE[arch]}")
    assert dict(core.owns) == {op: gdn_recipe.IMPL_ID for op in ("gdn.core", "gdn.l2norm", "gdn.gating")}
    conv = _resolve.resolve("conv.short", site="layer.0.conv")
    assert (conv.impl, conv.version, conv.provider) == (conv_recipe.IMPL_ID, conv_recipe.VERSION,
                                                        f"ops.gdn.conv_{SIDE[arch]}")
    assert _op_class.fell_back() == {}


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_the_registry_declares_the_class_impls_only_under_the_class(live, arch):
    live(arch, op_class="hetero")
    reg = _resolve.registry()
    for op in gdn_recipe.OPS:
        assert set(reg.ops[op].impls) == {gdn_recipe.IMPL_ID}, op
    assert set(reg.ops["conv.short"].impls) == {conv_recipe.IMPL_ID}
    live(arch)
    reg = _resolve.registry()
    assert gdn_recipe.IMPL_ID not in reg.ops["gdn.core"].impls
    assert conv_recipe.IMPL_ID not in reg.ops["conv.short"].impls


def test_the_two_sides_report_the_same_gdn_recipes(live):
    live("sm90", op_class="sm90_100")
    hopper = _op_class.record()
    live("sm100", op_class="sm100_90")
    blackwell = _op_class.record()
    assert hopper == blackwell
    assert hopper["recipes"]["gdn"] == {"recipe": gdn_recipe.RECIPE_ID, "impl": gdn_recipe.IMPL_ID,
                                         "version": gdn_recipe.VERSION, "digest": gdn_recipe.digest()}
    assert hopper["recipes"]["conv.short"]["digest"] == conv_recipe.digest()
    _op_class.require_same_record(hopper, blackwell, who="trainer")
    other = {**blackwell, "recipes": {**blackwell["recipes"], "gdn": {**blackwell["recipes"]["gdn"], "digest": "0" * 24}}}
    with pytest.raises(_op_class.OpClassRefusal, match="op_class.recipes.gdn"):
        _op_class.require_same_record(hopper, other, who="trainer")


def test_the_twin_class_batteries_exist_for_both_sides():
    from isoexec.core.registry import TWIN_PROOFS

    for recipe in (gdn_recipe, conv_recipe):
        batteries = TWIN_PROOFS[recipe.TWIN_CLASS]
        assert any("sm90_100" in b for b in batteries) and any("sm100_90" in b for b in batteries)
        for path in batteries:
            assert (REPO / path).is_file(), path


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_the_conv_install_is_the_class_packages(live, monkeypatch, arch):
    """``conv`` is applied as a process-wide rebind; under the class the rebind is the class kernel's, and the
    trainer's identity check names the same function."""
    live(arch, op_class="hetero")
    seen = []

    class _Integ:
        @staticmethod
        def install():
            return True

    monkeypatch.setattr(_dispatch, "_integration", lambda pkg: seen.append(pkg) or _Integ)
    out = _dispatch.install_arch_impls()
    assert seen == [f"gdn.conv_{SIDE[arch]}"] and out[f"gdn.conv_{SIDE[arch]}"] is True
    monkeypatch.undo()
    live(arch, op_class="hetero")
    from isoexec.ops.gdn import trainer
    from isoexec.ops.gdn.hetero_gdn import conv_integration

    trainer._conv_kernel.cache_clear()
    try:
        package, kernel = trainer._conv_kernel(arch)
        assert package == f"gdn.conv_{SIDE[arch]}" and kernel is conv_integration.gdn_native_conv
        assert kernel.reads_row_windows is True
    finally:
        trainer._conv_kernel.cache_clear()


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_the_family_facade_reaches_the_class_package(live, arch):
    live(arch, op_class="hetero")
    pkg = _dispatch.backend_module("gdn", "")
    assert pkg.__name__ == f"isoexec.ops.gdn.gdn_{SIDE[arch]}" and pkg.ARCH == arch
    for name in ("gdn_core", "build_state_pool", "refuse_incompatible_flags", "prefill", "decode", "CprState"):
        assert callable(getattr(pkg, name)), name
    integ = _dispatch.backend_module("gdn", "integration")
    assert integ.IMPL == gdn_recipe.IMPL_ID and tuple(integ._OWNED) == gdn_recipe.OWNED


def test_the_engine_binding_refuses_the_recurrent_branch(live, monkeypatch):
    """The class's engine state rides the ``cpr`` branch; a deployment that leaves the sm90 default
    (``recurrent``) is refused by name rather than run on other state."""
    live("sm90", op_class="sm90_100")
    from isoexec.ops.gdn.hetero_gdn import engine_state

    with pytest.raises(RuntimeError, match="ISOEXEC_GDN_KERNEL='recurrent'"):
        engine_state.refuse_incompatible_flags()


def test_both_sides_publish_the_prefix_cache_contract(monkeypatch):
    """``runtimes/vllm/cpr_apc.py`` admits a GDN pool class that captures and installs boundary checkpoints; the
    class's pool is one such class on both sides, and its flag check accepts the boundary store only with resume."""
    import importlib

    from isoexec.ops.gdn.hetero_gdn import engine_state

    # one state machine and ONE pool class for both sides: the chunk-form execution's record (wgmma chains on
    # Hopper, tcgen05 chains on Blackwell), so a pool means the same bytes on both
    pools = {"sm90_100": ("HopperGDN", "ops_hopper"), "sm100_90": ("HopperGDN", "ops_hopper")}
    for side in SIDE.values():
        mod = importlib.import_module(f"isoexec.ops.gdn.gdn_{side}.engine_state")
        name, execution = pools[side]
        cls = getattr(mod, name)
        assert cls is getattr(engine_state, name) and issubclass(cls, engine_state.HeteroGDN)
        assert cls.OPS.__name__ == f"isoexec.ops.gdn.hetero_gdn.{execution}"
        assert cls.capture_boundaries is engine_state.capture_boundaries
        assert cls.install_boundaries is engine_state.install_boundaries
        assert cls.prefill is engine_state.HeteroGDN.prefill and cls.decode is engine_state.HeteroGDN.decode
    assert engine_state.boundary_bytes() == 128 * 128 * 4
    for bad in ([0], [63], [-64], [64, 100]):
        with pytest.raises(ValueError, match="multiples of 64"):
            engine_state.capture_boundaries([], [1] * len(bad), bad)
    for name, value in {"ISOEXEC_GDN_KERNEL": "cpr", "ISOEXEC_GDN_NATIVE_KERNELS": "1", "ISOEXEC_GDN_NATIVE_STATE": "0",
                        "ISOEXEC_GDN_CPR_APC": "1", "ISOEXEC_GDN_CHUNKED_PREFILL": "1"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(engine_state, "_NOTED", True)
    engine_state.refuse_incompatible_flags()
    monkeypatch.setenv("ISOEXEC_GDN_CHUNKED_PREFILL", "0")
    with pytest.raises(RuntimeError, match="needs chunked-prefill resume"):
        engine_state.refuse_incompatible_flags()
