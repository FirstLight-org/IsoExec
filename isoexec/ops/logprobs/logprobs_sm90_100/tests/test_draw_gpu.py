"""The Hopper side's token-draw battery (recipe ``ops/logprobs/hetero_recipe_draw.py``). GPU-only: skips without an sm90
device; needs vLLM and Triton at the recipe's pins.

NOT YET EXECUTED ANYWHERE: written on the B200 host. It runs the battery ``logprobs_sm100_90`` runs (one code path,
``ops/logprobs/hetero_logprobs/draw_battery.py``) on the sm_90a build of the same sources: the head equals vLLM's
gathered draw on this device, the class's head GEMM on the 27B vocabulary shards feeds it the TP1 logits, the draw
kernel (temperature, top-k, top-p) equals the CPU reference and the head, and the 27B scenarios (the draw kernel's
tokens among them) equal ``oracle/b200_draw_bitwise.json`` (written on a B200): the cross-device comparison.

Then write the Hopper bundle the Blackwell side compares with:
``CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=. $PY -c "from isoexec.ops.logprobs.hetero_logprobs import DRAW_ORACLE_H100 as P, draw_battery as D, binding as B; print(D.write_bundle(B.side('sm90'), P))"``
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm.v1.worker.gpu.sample.gumbel")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="logprobs_sm90_100 runs on sm90 (Hopper) devices only",
)


def _side():
    from isoexec.ops.logprobs.hetero_logprobs import binding

    return binding.side("sm90")


def test_head_equals_vllms_gathered_draw_on_this_device():
    from isoexec.ops.logprobs.hetero_logprobs import draw_battery

    out = draw_battery.vs_vllm(_side())
    print(f"\n[logprobs_sm90_100] DRAW vs vLLM: {out}")
    assert out["checks"] >= 174


def test_class_head_gemm_shards_feed_the_head_the_tp1_row(monkeypatch):
    from isoexec.core import op_class_env as env
    from isoexec.ops import _dispatch, _op_class, _resolve
    from isoexec.ops.logprobs.hetero_logprobs import draw_battery

    def clear():
        _dispatch._assert_proven.cache_clear()
        _resolve._registry.cache_clear()
        _op_class._reset_for_tests()

    monkeypatch.delenv(env.INCOMPLETE_ENV, raising=False)
    monkeypatch.setenv(env.CLASS_ENV, "sm90_100")
    clear()
    try:
        out = draw_battery.head_chain(_side())
    finally:
        clear()
    print(f"\n[logprobs_sm90_100] HEAD CHAIN: {out}")
    assert out["checks"] >= 60


def test_27b_draw_scenarios_equal_the_b200_written_bundle():
    from isoexec.ops import _hetero_corpus as C
    from isoexec.ops.logprobs.hetero_logprobs import DRAW_ORACLE_B200, draw_battery

    assert C.read_bundle(DRAW_ORACLE_B200) is not None, f"{DRAW_ORACLE_B200} is missing: nothing to be a twin of"
    out = draw_battery.scenarios(_side(), DRAW_ORACLE_B200)
    print(f"\n[logprobs_sm90_100] DRAW SCENARIOS vs B200: {out}")
    assert out["twin_bundle_hashes_compared"] == out["records"] >= 17

def test_draw_kernel_mass_and_target_equal_the_cpu_reference():
    from isoexec.ops.logprobs.hetero_logprobs import draw_battery

    out = draw_battery.conformance(_side())
    print(f"\n[logprobs_sm90_100] DRAW KERNEL CONFORMANCE: {out}")
    assert out["checks"] >= 45


def test_draw_kernel_equals_the_cpu_reference_and_the_head():
    from isoexec.ops.logprobs.hetero_logprobs import draw_battery

    out = draw_battery.topkp_vs_reference(_side())
    print(f"\n[logprobs_sm90_100] DRAW KERNEL vs REFERENCE: {out}")
    assert out["checks"] >= 50


def test_draw_kernel_against_vllms_seeded_path_is_measured():
    from isoexec.ops.logprobs.hetero_logprobs import draw_battery

    out = draw_battery.topkp_vs_vllm(_side())
    print(f"\n[logprobs_sm90_100] DRAW KERNEL vs vLLM seeded path (measured): {out}")
    # top-k alone at t = 1: vLLM's Qrita keeps exactly k, boundary ties lowest column first, as the recipe
    for name in ("peaked", "flat"):
        assert out[f"{name}|t=1|kept_sets_equal"].split("/")[0] != "0"
