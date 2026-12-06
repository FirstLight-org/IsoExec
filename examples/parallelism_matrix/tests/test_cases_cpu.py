"""CPU checks for the parallelism forward matrix definition."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location("pm_cases", Path(__file__).resolve().parents[1] / "cases.py")
assert _SPEC and _SPEC.loader
cases = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = cases  # dataclasses resolve their module through sys.modules
_SPEC.loader.exec_module(cases)


def test_every_case_fits_and_ids_are_unique():
    ids = [c.case_id for c in cases.CASES]
    assert len(ids) == len(set(ids))
    assert all(1 <= c.gpus <= cases.MAX_GPUS for c in cases.CASES)


def test_inference_modes_use_the_declared_shapes():
    enabled = {c.parallel for c in cases.CASES if c.phase == "inference" and c.mode == "enabled"}
    native = {c.parallel for c in cases.CASES if c.phase == "inference" and c.mode == "native"}
    assert enabled == {p for _, p, _ in cases.VLLM_SHAPES}
    assert native == {p for _, p, _ in cases.VLLM_NATIVE_SHAPES}
    assert native <= enabled
    assert all(p.pcp > 1 for p in enabled - native)


def test_native_megatron_mirrors_runnable_native_vllm():
    native = {c.parallel.label(): c for c in cases.CASES if c.runtime == "megatron" and c.mode == "native"}
    assert sorted(native) == sorted(["base", "tp2-sp", "tp2-sp-ep2", "tp4-sp", "tp4-sp-ep4", "tp8-sp", "tp8-sp-ep8"])
    sources = {label: [s.case_id for s in cases.native_vllm_sources(c.parallel)] for label, c in native.items()}
    assert sources["tp4-sp"] == ["vllm-native-tp4", "vllm-native-tp4-dcp2"]
    assert sources["tp2-sp-ep2"] == ["vllm-native-tp2-ep2"]
    assert sources["tp4-sp-ep4"] == ["vllm-native-tp4-ep4", "vllm-native-tp4-ep4-dcp2"]
    assert all(native[label].gpus == cases.megatron_world(native[label].parallel) for label in native)


def test_order_is_inference_then_scoring_and_gpus_ascend():
    rows = cases.ordered(cases.CASES)
    modes = [c.mode for c in rows]
    assert modes == sorted(modes, key=cases.MODE_ORDER.__getitem__)
    for mode in cases.MODE_ORDER:
      for phase in cases.PHASE_ORDER:
        gpus = [c.gpus for c in rows if c.phase == phase and c.mode == mode]
        assert gpus == sorted(gpus)
        assert gpus[0] == 1
      phases = [c.phase for c in rows if c.mode == mode]
      assert phases == sorted(phases, key=cases.PHASE_ORDER.__getitem__)


@pytest.mark.parametrize("case_id,gpus,nodes", [
    ("megatron-enabled-tp2-sp-ep8", 8, 2),
    ("megatron-enabled-ep4", 4, 1),
    ("megatron-enabled-tp2-sp-ep2-cp2", 4, 1),
    ("vllm-enabled-tp2-ep4-pcp2", 4, 1),
    ("vllm-enabled-tp4-dcp2", 4, 1),
    ("vllm-enabled-tp8-dcp4", 8, 2),
    ("vllm-enabled-tp4-ep8-pcp2-dcp2", 8, 2),
    ("vllm-enabled-tp4-pcp2-dcp2", 8, 2),
    ("vllm-enabled-tp2-sp", 2, 1),
    ("vllm-enabled-tp8-sp", 8, 2),
    ("vllm-enabled-tp2-sp-pcp2", 4, 1),
    ("vllm-enabled-tp2-sp-ep4-pcp2", 4, 1),
    ("vllm-enabled-tp8-sp-ep8", 8, 2),
])
def test_gpu_counts(case_id, gpus, nodes):
    c = cases.by_id(case_id)
    assert (c.gpus, c.nodes) == (gpus, nodes)


def test_blocked_cases_name_their_work():
    assert cases.by_id("megatron-enabled-cp2").unverified() == ("megatron_cp",)
    assert cases.by_id("vllm-enabled-tp2-ep2").unverified() == ("vllm_ep",)
    assert cases.by_id("vllm-enabled-tp2").runnable()
    cp_ep = cases.Case("scoring", "megatron", "enabled", "full", cases.Parallel(tp=2, ep=2, cp=2), 4,
                       cases._megatron_requires("enabled", cases.Parallel(tp=2, ep=2, cp=2)))
    assert cp_ep.unverified() == ("megatron_cp", "megatron_cp_ep")
    assert cases.by_id("vllm-native-tp2").unverified() == ("native_full_rows_vllm",)


def test_validate_rejects_bad_shapes():
    bad = cases.Case("inference", "vllm", "enabled", "ep", cases.Parallel(ep=4, dp=2), 2)
    with pytest.raises(ValueError, match="EP is derived"):
        cases.validate((bad,))
    sp = cases.Case("scoring", "megatron", "enabled", "tp_sp", cases.Parallel(sp=True), 1)
    with pytest.raises(ValueError, match="SP requires"):
        cases.validate((sp,))
    vllm_sp = cases.Case("inference", "vllm", "enabled", "tp_sp", cases.Parallel(sp=True), 1)
    with pytest.raises(ValueError, match="SP requires"):
        cases.validate((vllm_sp,))
    staged = cases.Case("inference", "vllm", "enabled", "tp_sp", cases.Parallel(tp=2, sp=True, pp=2), 4)
    with pytest.raises(ValueError, match="engine SP requires PP=1"):
        cases.validate((staged,))


@pytest.mark.parametrize("mode", ["enabled", "native"])
def test_vllm_all_on_uses_derived_ep(mode):
    c = cases.by_id(f"vllm-{mode}-tp4-ep8-pcp2-dcp2")
    assert c.parallel.ep == c.parallel.tp * c.parallel.dp * c.parallel.pcp == 8


@pytest.mark.parametrize("tp,dcp,legal", [(2, 2, False), (4, 2, True), (4, 4, False), (8, 4, True), (8, 8, False)])
def test_enabled_gqa_dcp_rule_without_pcp(tp, dcp, legal):
    c = cases.Case("inference", "vllm", "enabled", "cp", cases.Parallel(tp=tp, dcp=dcp), tp)
    if legal:
        cases.validate((c,))
    else:
        with pytest.raises(ValueError, match="DCP"):
            cases.validate((c,))


@pytest.mark.parametrize("mode", ["enabled", "native"])
def test_sp_scoring_names_padding(mode):
    c = cases.by_id(f"megatron-{mode}-tp8-sp")
    completed = frozenset(cases.REQUIREMENTS) - {"megatron_sp_padding"}
    assert c.missing(completed) == ("megatron_sp_padding",)


@pytest.mark.parametrize("tp,pcp,dcp,legal", [
    (4, 2, 2, True), (8, 1, 4, True), (4, 1, 2, True),
    (1, 4, 4, False), (2, 2, 2, False), (4, 2, 4, False), (2, 4, 2, False), (2, 1, 4, False),
])
def test_vllm_dcp_rules(tp, pcp, dcp, legal):
    p = cases.Parallel(tp=tp, pcp=pcp, dcp=dcp)
    c = cases.Case("inference", "vllm", "native", "combo", p, tp * pcp)
    if legal:
        cases.validate((c,))
    else:
        with pytest.raises(ValueError, match="DCP"):
            cases.validate((c,))


def test_selected_shapes_and_resources():
    megatron = {
        "base": 1, "tp2-sp": 2, "tp4-sp": 4, "tp8-sp": 8,
        "ep2": 2, "ep4": 4, "ep8": 8, "cp2": 2, "tp2-sp-cp2": 4, "tp2-sp-ep8": 8, "tp4-sp-ep8": 8,
        "tp2-sp-ep2-cp2": 4,
        "cp4": 4, "ep4-cp2": 4, "ep2-cp4": 4, "ep4-cp4": 4,
    }
    inference = {
        "base": 1, "tp2": 2, "tp4": 4, "tp8": 8, "tp2-ep2": 2, "tp4-ep4": 4, "tp8-ep8": 8,
        "pcp2": 2, "pcp4": 4, "tp4-dcp2": 4, "tp8-dcp4": 8, "tp2-ep4-pcp2": 4,
        "tp4-pcp2-dcp2": 8, "tp4-ep8-pcp2-dcp2": 8,
        "tp2-sp": 2, "tp4-sp": 4, "tp8-sp": 8, "tp2-sp-pcp2": 4, "tp2-sp-ep4-pcp2": 4, "tp8-sp-ep8": 8,
        "tp4-ep4-dcp2": 4, "ep2-pcp2": 2, "ep4-pcp4": 4, "ep2-pcp2-dcp2": 2,
        "tp2-ep4-pcp2-dcp2": 4, "pcp4-dcp4": 4, "ep4-pcp4-dcp4": 4,
    }
    enabled_only = {
        "ep2-pcp2", "ep4-pcp4", "ep2-pcp2-dcp2",
        "tp2-ep4-pcp2-dcp2", "pcp4-dcp4", "ep4-pcp4-dcp4",
    }
    for runtime, expected in (("megatron", megatron), ("vllm", inference)):
        for mode in ("enabled",) if runtime == "megatron" else ("enabled", "native"):
            actual = {c.parallel.label(): (c.gpus, c.nodes)
                      for c in cases.CASES if c.runtime == runtime and c.mode == mode}
            wanted = expected if mode == "enabled" else {
                label: gpus for label, gpus in expected.items() if label not in enabled_only
            }
            assert actual == {label: (gpus, 2 if gpus == 8 else 1) for label, gpus in wanted.items()}
    assert len(cases.CASES) == 71  # vLLM 27 Enabled + 21 Native; Megatron 16 Enabled + 7 Native


def test_megatron_dense_and_expert_worlds_agree():
    for c in cases.CASES:
        if c.runtime != "megatron":
            continue
        p = c.parallel
        etp = 1 if p.ep > 1 else p.tp
        assert c.gpus % (p.tp * p.cp * p.pp) == 0
        assert c.gpus % (etp * p.ep * p.pp) == 0


def test_native_megatron_cp_does_not_require_isoexec_cp():
    # Native Megatron has no CP shape: its only CP source (vLLM PCP2) is refused by stock vLLM.
    assert not any(c.runtime == "megatron" and c.mode == "native" and c.parallel.cp > 1 for c in cases.CASES)


def test_validate_rejects_gpu_count_inconsistent_with_world():
    bad = cases.Case("inference", "vllm", "enabled", "tp", cases.Parallel(tp=8), 1)
    with pytest.raises(ValueError, match="world size requires 8 GPUs"):
        cases.validate((bad,))


def test_blocked_today_is_only_native_pcp_and_native_sp():
    assert {c.runtime for c in cases.CASES} == {"vllm", "megatron"}
    for c in cases.CASES:
        assert set(c.missing()) <= {"vllm_native_pcp_non_mla", "vllm_native_sp_compile"}


@pytest.mark.parametrize("max_gpus,counts", [
    (4, {"enabled": (20, 12), "native": (14, 5)}),
    (8, {"enabled": (27, 16), "native": (21, 7)}),
])
def test_current_run_is_vllm_and_megatron(monkeypatch, max_gpus, counts):
    monkeypatch.setattr(cases, "ACTIVE_MAX_GPUS", max_gpus)
    active = [c for c in cases.CASES if c.active]
    assert {c.runtime for c in active} == {"vllm", "megatron"}
    for mode, (inference_count, scoring_count) in counts.items():
        assert sum(c.phase == "inference" and c.mode == mode for c in active) == inference_count
        assert sum(c.phase == "scoring" and c.mode == mode for c in active) == scoring_count
    assert all(c.runnable() for c in active if c.mode == "enabled" or c.runtime == "megatron")
    refused = [c.case_id for c in active if not c.runnable()]
    assert refused and all(c.startswith("vllm-native-") and ("pcp" in c or "-sp" in c) for c in refused)


@pytest.mark.parametrize("label", ["tp2-sp", "tp4-sp", "tp8-sp", "tp2-sp-pcp2", "tp2-sp-ep4-pcp2", "tp8-sp-ep8"])
def test_vllm_sp_shapes_run_isoexec_engine_sp_and_native_sp_stays_blocked(label):
    enabled, native = cases.by_id(f"vllm-enabled-{label}"), cases.by_id(f"vllm-native-{label}")
    assert enabled.parallel.sp and enabled.parallel.pp == 1
    assert {"vllm_engine_sp", "vllm_runner_v2"} <= set(enabled.requires) and enabled.runnable()
    assert native.missing() == ("vllm_native_sp_compile",) or set(native.missing()) == {
        "vllm_native_sp_compile", "vllm_native_pcp_non_mla"}
    assert "vllm_native_sp_compile" not in cases.IMPLEMENTED


def test_engine_sp_adds_no_requirement_to_tensor_parallel_shapes():
    for label in ("tp2", "tp4", "tp8", "tp2-ep2", "tp2-ep4-pcp2", "tp4-dcp2"):
        assert "vllm_engine_sp" not in cases.by_id(f"vllm-enabled-{label}").requires
    assert cases.by_id("vllm-enabled-tp2").requires == ()


@pytest.mark.parametrize("runtime,axis,missing", [
    ("megatron", "cp", set()),
    ("vllm", "pcp", {(4, 2)}),
    ("vllm", "dcp", {(4, 2)}),
])
def test_enabled_cp_ep_cells_within_four_gpus(runtime, axis, missing):
    actual = {
        (getattr(c.parallel, axis), c.parallel.ep)
        for c in cases.CASES
        if c.runtime == runtime and c.mode == "enabled" and c.gpus <= 4 and c.runnable()
    }
    wanted = {(cp, ep) for cp in (1, 2, 4) for ep in (1, 2, 4)}
    assert wanted - actual == missing


@pytest.mark.parametrize("mode", ["enabled", "native"])
@pytest.mark.parametrize("tp,pcp,dcp,enabled,native", [
    (1, 2, 2, True, False),
    (1, 4, 4, True, False),
    (2, 2, 2, True, False),
    (2, 2, 4, False, False),
    (2, 4, 2, False, False),
    (4, 1, 2, True, True),
    (4, 1, 4, False, False),
    (8, 1, 4, True, True),
])
def test_validate_keeps_pcp_dcp_admission_specific_to_enabled(mode, tp, pcp, dcp, enabled, native):
    p = cases.Parallel(tp=tp, pcp=pcp, dcp=dcp)
    case = cases.Case("inference", "vllm", mode, "combo", p, cases.inference_world(p))
    legal = enabled if mode == "enabled" else native
    if legal:
        cases.validate((case,))
    else:
        with pytest.raises(ValueError, match="DCP"):
            cases.validate((case,))


def test_additions_run_after_earlier_layouts():
    def tier(runtime, gpus):
        return [c.parallel.label() for c in cases.ordered(cases.CASES)
                if c.runtime == runtime and c.mode == "enabled" and c.gpus == gpus]
    assert tier("vllm", 2)[-2:] == ["ep2-pcp2", "ep2-pcp2-dcp2"]
    assert tier("megatron", 4)[-4:] == ["cp4", "ep4-cp2", "ep2-cp4", "ep4-cp4"]
