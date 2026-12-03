"""The Blackwell side's battery for ``gqa_sm100_90``. GPU-only: skips without an sm100 device.

NOT YET EXECUTED ANYWHERE: this file was written on a Hopper node. It runs the battery ``gqa_sm90_100`` runs
(``ops/attention/hetero_attn/battery.py``, one code path for both sides) on the tcgen05 prefill kernel and the
shared decode / reference kernels built for sm_100a:

* the committed B200 bundle (upstream's own Blackwell run), directly and through IsoExec's two cores;
* the invariance matrix (trainer rows == paged prefill == continuation == decode rows);
* the v2 kernels' variable-length entry (per-sequence lengths, paged K/V read in place) against the vendored
  reference, and CUDA-graph capture of the two cores replayed over other lengths;
* IsoExec's variable-length scenarios against ``oracle/h100_attn_isoexec.json``, which the Hopper side wrote:
  the cross-device comparison through the cores. A mismatch there is this side refusing the twin claim.

The backward here is ``gqa_sm100``'s FA4 backward on the saved ``(q, k, v, out, lse [T, Hq])``; nothing on this
node could run it, so the seam test below is the first thing to run on a B200.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="gqa_sm100_90 runs on sm100 (Blackwell) devices only",
)

D = 128


def _side():
    from isoexec.ops.attention.hetero_attn import binding

    side = binding.side("sm100")
    side.require_device()
    return side


def test_reproduces_the_committed_b200_hashes():
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.oracle(_side(), progress=print)
    print(f"\n[gqa_sm100_90] B200 ORACLE: {out}")
    assert out["records"] == out["records_in_bundle"] == 152


def test_invariance_matrix():
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.invariance(_side(), progress=print)
    print(f"\n[gqa_sm100_90] INVARIANCE: {out}")
    assert out["checks"] > 380
    assert {c.rsplit(":", 1)[1] for c in out["head_shard_tp_cases"]} == {"tp2", "tp4", "tp8"}


def test_variable_lengths_inside_the_kernels_equal_the_vendored_reference():
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.in_kernel(_side(), progress=print)
    print(f"\n[gqa_sm100_90] IN-KERNEL: {out}")
    assert out["checks"] > 1500 and out["kernel_calls"] > 750


def test_cores_are_captured_in_cuda_graphs_and_replayed_over_other_lengths():
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.capture(_side())
    print(f"\n[gqa_sm100_90] CAPTURE: {out}")
    assert out["replays"] >= 15


def test_the_reference_is_accurate_at_both_head_dims():
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.accuracy(_side())
    print(f"\n[gqa_sm100_90] ACCURACY vs float64: {out}")


@pytest.mark.parametrize("name", ["RATIOS", "D256", "27B"])
def test_kernels_equal_the_reference_bitwise_v2(name):
    """Recipe v2: ratios 3 and 6 at head dim 128; head dim 256 (key tile 64); the 27B geometries."""
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.in_kernel(_side(), geometries=getattr(battery, f"VARLEN_GEOMETRIES_{name}"), progress=print)
    print(f"\n[gqa_sm100_90] IN-KERNEL {name}: {out}")
    assert out["checks"] > 1500


def test_ownership_switches_change_no_bit():
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.ownership(_side(), progress=print)
    print(f"\n[gqa_sm100_90] OWNERSHIP: {out}")
    assert len(out["switches"]) == 9 and out["checks"] > 9 * 2000


def test_skewed_decode_steps_equal_the_reference_under_the_hybrid_launch():
    """The engine's large decode steps (a few long sequences among many short ones) at the 27B rank geometries:
    on sm_100a the hybrid launch serves the longest in split-leaf clusters; == the reference, also with it off."""
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.decode_skewed(_side(), progress=print)
    print(f"\n[gqa_sm100_90] SKEWED DECODE: {out}")
    assert out["checks"] == 2 * 2 * 3 * len(battery.DECODE_SKEWED_GEOMETRIES)
    assert out["hybrid_long_sequences"] >= len(battery.DECODE_SKEWED_GEOMETRIES)


@pytest.mark.parametrize("name", ["27B", "V2"])
def test_invariance_matrix_v2(name):
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.invariance(_side(), geometries=getattr(battery, f"INVARIANCE_GEOMETRIES_{name}"), progress=print)
    print(f"\n[gqa_sm100_90] INVARIANCE {name}: {out}")
    assert out["checks"] > (150 if name == "27B" else 250)


@pytest.mark.parametrize("hq,hk", [(12, 2), (6, 1)])
def test_capture_at_the_27b_rank_geometries(hq, hk):
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.capture(_side(), Hq=hq, Hkv=hk, head_dim=256)
    print(f"\n[gqa_sm100_90] CAPTURE {hq}x{hk} d256: {out}")
    assert out["replays"] >= 15


@pytest.mark.parametrize("span", [640, 1280, 2560, 5120, 10240, 8192])
def test_invariance_at_every_policy_span(span):
    from isoexec.ops.attention import hetero_recipe as recipe
    from isoexec.ops.attention.hetero_attn import battery

    with recipe.bound_span(span):
        out = battery.invariance(_side(), geometries=battery.INVARIANCE_GEOMETRIES_SPANS, seed0=span)
    print(f"\n[gqa_sm100_90] INVARIANCE span {span}: {out}")
    assert out["checks"] > 120


def test_host_bounds_change_no_bit_and_an_understated_bound_is_loud():
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.bounds(_side(), progress=print)
    print(f"\n[gqa_sm100_90] BOUNDS: {out}")
    assert out["checks"] > 700


def test_scenarios_equal_the_hopper_written_bundle():
    from isoexec.ops.attention.hetero_attn import battery, corpus

    assert corpus.twin_bundle() is not None, "oracle/h100_attn_isoexec.json is missing: nothing to be a twin of"
    out = battery.scenarios(_side(), spans="bundle")       # every policy span, and upstream's 8192
    print(f"\n[gqa_sm100_90] SCENARIOS vs H100: {out}")
    assert out["spans"] == list(corpus.bundle_spans())
    assert out["twin_bundle_hashes_compared"] >= 6 * len(corpus.SCENARIOS) * 8


def test_the_seam_resolves_and_backward_runs(monkeypatch):
    from isoexec.ops import _dispatch, _op_class, _resolve
    from isoexec.ops.attention import hetero_recipe as recipe
    from isoexec.ops.attention.hetero_attn import battery, corpus

    monkeypatch.setenv("ISOEXEC_OP_CLASS", "sm100_90")
    monkeypatch.delenv("ISOEXEC_OP_CLASS_INCOMPLETE", raising=False)
    _dispatch._assert_proven.cache_clear()
    _resolve._registry.cache_clear()
    try:
        bound = _resolve.resolve("attention.core.gqa", site="test.attn")
        assert (bound.impl, bound.provider) == (recipe.TRAINER_IMPL, "ops.attention.gqa_sm100_90")
        integ = _dispatch.backend_module("gqa", "integration")
        receipt = integ.install()
        assert receipt["backward"]["owner"] == "attention.gqa_sm100"
        lens = [5, 129, 300, 1, 64]
        q, k, v, cu = corpus.packed(lens, 8, 2, seed=99)
        scale = D ** -0.5
        qg, kg, vg = (t.clone().requires_grad_(True) for t in (q, k, v))
        out = bound.fn(qg, kg, vg, cu, max(lens), scale)
        want = battery._reference_rows(_side(), q, k, v, lens, scale)[0]
        assert torch.equal(out.detach().view(torch.int16), want.view(torch.int16))
        out.backward(torch.ones_like(out))
        for grad in (qg.grad, kg.grad, vg.grad):
            assert grad is not None and torch.isfinite(grad.float()).all()
    finally:
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()
