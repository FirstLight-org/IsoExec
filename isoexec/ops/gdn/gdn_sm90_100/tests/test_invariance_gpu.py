"""The Hopper side's invariance matrix for ``hetero_gdn_cpr_v1`` (GPU-only: skips without an sm90 device).

Bitwise identities between the kernels' own call shapes (``hetero_gdn/battery.py::invariance``): repeated runs,
a poisoned record pool, pack composition / batch size / row position, one-shot prefill == chunked prefill ==
prefill + decode steps == decode only, slot moves and forks, every execution plan and decode split, the trainer
forward, and the TP shards of the 27B layer; then the class seam itself. ``ISOEXEC_HETERO_GDN_TIER=full`` runs the
whole corpus.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from isoexec.ops.gdn.hetero_gdn.tests._gate import EXECUTIONS, HOPPER, tier  # noqa: E402

pytestmark = HOPPER


@pytest.mark.parametrize("execution", EXECUTIONS)
def test_invariance_matrix(execution):
    """Once per execution this side binds: the Hopper execution (the side's pool, decode and autograd forward)
    and the portable one (its stateless shapes; what the Blackwell side runs)."""
    from isoexec.ops.gdn.hetero_gdn import battery

    out = battery.invariance(tier(), progress=print, which=execution)
    print(f"\n[gdn_sm90_100] INVARIANCE ({execution}): {out}")
    assert out["failed"] == 0 and out["checks"] > ((1500 if execution == "hopper" else 2500) if tier() == "full" else 300) and out["execution"] == execution
    assert [s.split(":")[0] for s in out["tp_layouts"]] == ["tp8", "tp4", "tp2", "tp1"]


def test_the_seam_resolves_to_this_side_and_runs(monkeypatch):
    from isoexec.ops import _dispatch, _op_class, _resolve
    from isoexec.ops.gdn import hetero_recipe as recipe
    from isoexec.ops.gdn.hetero_gdn import battery, corpus

    monkeypatch.setenv("ISOEXEC_OP_CLASS", "sm90_100")
    monkeypatch.delenv("ISOEXEC_OP_CLASS_INCOMPLETE", raising=False)
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    try:
        bound = _resolve.resolve("gdn.core", site="test.gdn")
        assert (bound.impl, bound.provider) == (recipe.IMPL_ID, "ops.gdn.gdn_sm90_100")
        assert _op_class.record()["recipes"]["gdn"]["digest"] == recipe.digest()
        inp = corpus.inputs(corpus.case("geometry/tp4/normal"))
        want = battery.oneshot(inp)[0]                      # the portable execution's stateful prefill
        with battery.execution("hopper"):
            assert battery.biteq(battery.oneshot(inp)[0], want)
        got = bound.fn(inp.q, inp.k, inp.v, inp.a, inp.b, inp.A_log, inp.dt_bias, inp.cu)
        assert battery.biteq(got, want)
        q = inp.q.clone().requires_grad_(True)
        out = bound.fn(q, inp.k, inp.v, inp.a, inp.b, inp.A_log, inp.dt_bias, inp.cu)
        assert out.requires_grad and battery.biteq(out.detach(), want)
        out.float().square().sum().backward()
        assert bool(torch.isfinite(q.grad.float()).all()) and float(q.grad.float().abs().max()) > 0
    finally:
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()


def test_the_backward_is_fla_s_on_this_forward_s_saves():
    """The backward is not part of the recipe; it must still be the gradient of the function the forward
    computes. Compared with autograd through the float64 token recurrence (bf16 inputs, so a loose bound). This
    side's backward is the sm90 family's (``hetero_gdn/hopper_integration.py``)."""
    from isoexec.ops.gdn.gdn_cpr_sm100.reference import gdn_reference
    from isoexec.ops.gdn.gdn_sm90_100 import integration
    from isoexec.ops.gdn.hetero_gdn import corpus

    inp = corpus.inputs(corpus.Case("backward", 2, 6, (70, 5, 129), "normal", seed=911))
    leaves = [t.clone().float().requires_grad_(True) for t in (inp.q, inp.k, inp.v, inp.a, inp.b)]
    probe = torch.from_numpy(corpus.normalish(912, (inp.q.size(0), 6, 128))).to(inp.q.device)
    out = integration.gdn_core(*(t.to(torch.bfloat16) for t in leaves), inp.A_log, inp.dt_bias, inp.cu)
    (out.double() * probe).sum().backward()
    got = [t.grad.double() for t in leaves]
    ref_leaves = [t.detach().double().requires_grad_(True) for t in (inp.q, inp.k, inp.v, inp.a, inp.b)]
    ref, _ = gdn_reference(*ref_leaves, inp.A_log.double(), inp.dt_bias.double(), inp.cu)
    (ref * probe).sum().backward()
    for name, g, r in zip("qkvab", got, ref_leaves):
        err = float((g - r.grad).norm() / r.grad.norm())
        print(f"[gdn_sm90_100] backward d{name}: relative error {err:.3e}")
        assert err < 5e-2, (name, err)
