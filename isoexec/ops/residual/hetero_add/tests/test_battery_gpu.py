"""The residual join battery of the heterogeneous class, through the op table under the class of the live device.

Runs on either device: on Hopper (``sm90_100``) it wrote the bundle and reproduces it; on Blackwell
(``sm100_90``) the scenario comparison is the cross-device check -- NOT YET EXECUTED on Blackwell (written on a
Hopper node). Skips without an sm90 / sm100 GPU."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10),
    reason="the heterogeneous class runs on sm90 (Hopper) and sm100 (Blackwell) devices",
)


@pytest.fixture
def bound(monkeypatch):
    from isoexec.core import op_class_env as env
    from isoexec.ops import _dispatch, _op_class, _resolve

    def clear():
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    monkeypatch.delenv(env.INCOMPLETE_ENV, raising=False)
    monkeypatch.setenv(env.CLASS_ENV, "hetero")
    clear()
    op = _resolve.resolve("residual.add.attn", site="t")
    assert op.impl == "eager" and _op_class.fell_back() == {}
    yield op.fn
    clear()


def test_bound_op_equals_the_literal_statement(bound):
    from isoexec.ops.residual.hetero_add import battery

    out = battery.reference(bound)
    print(f"\n[residual hetero] REFERENCE: {out}")
    assert out["checks"] >= 8


def test_invariance(bound):
    from isoexec.ops.residual.hetero_add import battery

    out = battery.invariance(bound)
    print(f"\n[residual hetero] INVARIANCE: {out}")
    assert out["checks"] >= 20


def test_scenarios_equal_the_hopper_written_bundle(bound):
    from isoexec.ops import _hetero_corpus as C
    from isoexec.ops.residual.hetero_add import ORACLE, battery

    assert C.read_bundle(ORACLE) is not None, f"{ORACLE} is missing: nothing to be a twin of"
    out = battery.scenarios(bound)
    print(f"\n[residual hetero] SCENARIOS: {out}")
    assert out["twin_bundle_hashes_compared"] == out["records"] >= 5
