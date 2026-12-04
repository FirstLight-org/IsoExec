"""The V4.1 low-bit capacity estimate on CPU (``scripts/estimate_v41_flash_lowbit_training_capacity.py``): the native
rule reproduces the parameter count Megatron logged for the three-layer slice, and the IsoExec census places the
trainer as the binding does."""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/estimate_v41_flash_lowbit_training_capacity.py"
spec = importlib.util.spec_from_file_location("estimate_v41_capacity", SCRIPT)
cap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cap)


@pytest.fixture(scope="module")
def tensors():
    return cap.census(cap.FIXTURES / "checkpoint_index.json")


def test_native_rule_reproduces_the_logged_slice(tensors):
    # SkyRL's native Megatron run of release layers 0, 1, 20 at TP1 / EP4 logged 12,176,311,522 parameters and DDP
    # buckets of 1,975,730,944 BF16 dense, 2,949,474 FP32 and 10,192,158,720 expert elements; the rest is the frozen
    # indexer (layer 20), which no bucket holds
    c = cap.native_rank(tensors, ep=4, layers={0, 1, 20})
    assert (c["dense_bf16"], c["fp32"], c["routed"]) == (1975730944, 2949474, 10192158720)
    assert c["dense_bf16"] + c["fp32"] + c["routed"] + c["frozen_bf16"] == 12176311522


def test_native_full_model_per_rank(tensors):
    for ep, local in ((32, 12), (24, 16)):
        c = cap.native_rank(tensors, ep=ep)
        assert c["routed"] == 40 * local * 3 * 2304 * 5120          # 40 MoE layers, w1 / w3 / w2 of the local experts
        assert c["engram_table_rows"] == 384006168 + 384016682


def test_isoexec_rank_census():
    raw = json.loads((cap.FIXTURES / "config.json").read_text())
    raw["isoexec_recipe"] = "sm100_lowbit_native"
    held = cap.isoexec_rank(raw, ep=32)
    count = lambda role, trainable: sum(n for _, r, _, n, t, _ in held if r == role and t == trainable)  # noqa: E731
    assert count("routed", True) == 40 * 12 * 3 * 2304 * 5120       # the BF16 masters of the 12 local experts
    assert count("indexer", True) == 0                              # the indexer is frozen
    assert all(e for _, r, _, _, t, e in held if r in ("routed", "shared") and t)   # expert tensors: expert DP 1
    s = cap.isoexec_storage(held, ep=32)
    assert s["gpu"]["main_grads"] == 4 * sum(n for *_, n, t, _ in held if t)
    assert s["gpu"]["derived"] == 0                                 # no resident decode or MegaMoE pack
