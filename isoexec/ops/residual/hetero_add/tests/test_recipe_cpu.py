"""The residual join in the heterogeneous class: registered with a statement, resolved to the arch-neutral eager
binding on both sides, nothing for the schedule policy to schedule. CPU only."""

from __future__ import annotations

import pytest

from isoexec.core import op_class_env as env
from isoexec.ops import _dispatch, _op_class, _resolve
from isoexec.ops.residual import hetero_recipe as recipe, spec

OPS = ("residual.add.attn", "residual.add.mlp")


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


def test_the_statement_has_no_reduction_and_no_class_kernel():
    assert recipe.REDUCTIONS == () and recipe.IMPLS == () and recipe.IMPL_ID == "eager"
    assert recipe.constants()["statement"] == recipe.STATEMENT and len(recipe.digest()) == 24
    # the binding both arch families already resolve is declared for both device arches
    for op in OPS:
        (impl,) = [i for i in spec.IMPLS if i.op == op]
        assert impl.impl_id == "eager" and impl.supported_archs == frozenset({"sm90", "sm100"})
    source = recipe.SOURCE.read_text()
    assert "cuda" not in source.lower() and "current_arch" not in source      # nothing arch-specific to bind


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_both_sides_resolve_the_same_eager_binding(live, arch):
    live(arch)
    native = {op: _resolve.resolve(op, site="t") for op in OPS}
    live(arch, op_class="hetero")
    for op in OPS:
        assert _op_class.recipe(op) is recipe
        bound = _resolve.resolve(op, site="t")
        assert (bound.impl, bound.version, bound.provider) == ("eager", 1, "ops.residual")
        assert bound.fn is native[op].fn                                       # one function, class or not
    key = OPS[0].rsplit(".", 1)[0] if len(OPS) > 1 else OPS[0]
    assert _op_class.record()["recipes"][key] == {"recipe": recipe.RECIPE_ID, "impl": "eager", "version": 1,
                                                  "digest": recipe.digest()}
    assert _op_class.fell_back() == {}
