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
    s = cap.isoexec_storage(held, dp=32)
    assert s["gpu"]["main_grads"] == 4 * sum(n for *_, n, t, _ in held if t)
    assert s["gpu"]["derived"] == 0                                 # no resident decode or MegaMoE pack


def test_native_tp4_shards_megatron_and_the_v41_port(tensors):
    # wq_b / attn_sink by heads, wo_a by head groups, wo_b row-parallel, the shared expert column / row-parallel, the
    # embedding and the output layer by vocabulary: 7,437,027,840 of the 8,255,489,648 dense elements
    c1, c4 = cap.native_rank(tensors, ep=24), cap.native_rank(tensors, ep=24, tp=4)
    assert c4["tp_sharded"] * 4 == 7437027840
    assert c1["dense_bf16"] + c1["fp32"] - (c4["dense_bf16"] + c4["fp32"]) == 7437027840 * 3 // 4
    assert c4["routed"] == c1["routed"] and c4["frozen_bf16"] == c1["frozen_bf16"]


def test_isoexec_tp4_shards_heads_groups_and_the_head_only():
    """IsoExec's holders split wq_b, attn_sink, wo_a and wo_b (codes, scales and masters) and the FP32 head; the
    embedding and the shared expert stay whole on each rank (its rows run at home)."""
    import re

    raw = json.loads((cap.FIXTURES / "config.json").read_text())
    raw["isoexec_recipe"] = "sm100_lowbit_native"
    one = {n: k for n, _, _, k, _, _ in cap.isoexec_rank(raw, ep=24)}
    four = {n: k for n, _, _, k, _, _ in cap.isoexec_rank(raw, ep=24, tp=4)}
    assert one.keys() == four.keys()
    shrunk = {n for n in one if one[n] != four[n]}
    assert all(one[n] == 4 * four[n] for n in shrunk)
    assert shrunk == {n for n in one if re.search(r"\.attn\.(w(q_b|o_a|o_b)\.(weight|scale|master)|attn_sink)$", n)
                      or n == "head.weight"}
    assert not any(".shared_experts." in n or n.startswith("embed.") for n in shrunk)
