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


def test_megamoe_workspace_bytes_reproduces_a_logged_buffer():
    # the cross-host gate's log: "MegaMoE EP 649 MiB" for the low-bit EP = 2 dispatch workspace at cap 5760
    # (v41-lowbit-bench/xhost/logs/gates2.log); the trainer's fixed-order EP = 1 buffers at EP24 (16 local experts)
    assert round(cap.megamoe_workspace_bytes(2, 384, 5760, 6, 5120, 2304, num_shared=1) / 2**20) == 649
    ws = cap.trainer_workspaces(dict(hidden_size=5120, moe_intermediate_size=2304, n_routed_experts=384,
                                     num_experts_per_tok=6), tp=4, ep=24, gpus_per_node=8)
    assert set(ws) == {"fixed_order_routed", "fixed_order_shared"} and 0.5 < sum(ws.values()) / 2**30 < 0.65


def test_caching_allocator_rules():
    a = cap.CachingAllocator()
    for i in range(3):
        a.alloc(i, 5_898_240)                       # 5.6 MiB: three per 20 MiB segment, 3.1 MiB left over
    assert a.stats()["reserved"] == 20 << 20
    a.alloc("big", 23_592_960)                      # > 10 MiB: its own segment, rounded to 2 MiB
    a.free(0)
    a.empty_cache()                                 # the code segment still holds live blocks
    s = a.stats()
    assert s["reserved"] == (20 << 20) + (24 << 20) and s["allocated"] == 2 * 5_898_240 + 23_592_960
    a.free("big")
    a.empty_cache()
    assert a.stats()["reserved"] == 20 << 20


@pytest.fixture(scope="module")
def three_by_eight():
    from isoexec.models.deepseek_v4_1_flash import deployment as D
    raw = json.loads((cap.FIXTURES / "config.json").read_text())
    raw["isoexec_recipe"] = "sm100_lowbit_native"
    dep = D.load(D.DEPLOY / "node3x8_gsm8k_lowbit.json")
    held = cap.isoexec_rank(raw, dep.trainer.ep, tp=dep.trainer.tp, dp=dep.trainer.dp)
    return raw, dep, held, cap.lever_table(raw, dep, held, cap.MEASURED_3X8)


def test_init_point_reproduces_the_3x8_operator(three_by_eight):
    """The operator's measurement at the expert grad buffer (PR #16): 75.35 GiB allocated for a request of 89.94 GiB,
    3.25 GiB reserved but free, about 0.5 GiB short."""
    _, _, _, table = three_by_eight
    as_is = table["rows"][0]
    assert as_is["levers"] == []
    init = as_is["init"]
    assert abs(init["allocated"] / 2**30 - 75.35) < 0.01
    assert abs(init["grad_request"] / 2**30 - 89.94) < 0.01
    assert 2.5 < init["reserved_free"] / 2**30 <= 3.25
    assert -0.6 < as_is["activation_room"] / 2**30 < -0.4


def test_levers_bring_isoexec_to_natives_static(three_by_eight, tensors):
    raw, dep, held, table = three_by_eight
    rows = {tuple(r["levers"]): r for r in table["rows"]}
    G = 2**30
    base = rows[()]["static"]
    assert abs((base - rows[("vocab_embed",)]["static"]) / G - 2.77) < 0.01
    assert abs((base - rows[("derived_codes",)]["static"]) / G - 13.59) < 0.01
    assert abs((base - rows[("derived_fp4",)]["static"]) / G - 10.54) < 0.01        # the routed experts' codes
    first = rows[cap.FIRST_PIN]
    # the engine's dispatch workspace at ceil(4096 / 8) rows instead of 8192 (R1): 1,351 -> 339 MiB kept asleep
    assert abs(first["engine_freed"] / 2**20 - 1011.3) < 0.5 and rows[()]["engine_freed"] == 0
    assert 16 < first["activation_room"] / G < 16.5                                     # the first pin
    full = rows[("vocab_embed", "shared_tp", "derived_codes")]
    native = sum(cap.native_storage(cap.native_rank(tensors, dep.trainer.ep, tp=dep.trainer.tp), dep.trainer.dp)
                 ["gpu"].values())
    assert 0 < (full["static"] - native) / G < 1                     # the E8M0 scales stay
    assert full["init"]["reserved_free"] / G < 0.5                     # no FP4 codes left to fragment segments
    derived = cap.apply_levers(held, ("derived_codes",), dep.trainer.tp)
    frozen = {n for n, _, _, _, t, _ in derived if not t}
    assert not any(n.endswith(".weight") and n[: -len("weight")] + "master" in frozen for n in frozen)
    assert all(n.endswith((".scale", "gate.bias")) or ".indexer." in n or ".engram.embed." in n for n in frozen)


def test_the_isoexec_trainers_nccl_communicators_and_step_one_at_3x8(three_by_eight):
    """The communicators of ``integrations/skyrl/nccl.GROUP_USES`` at TP4 / DP6 / EP24 on 8-GPU nodes: TP 4 on a
    node (NVLS-eligible), DP 6 at 2 per node (never NVLS), expert DP 1, and the world's rank set four times; under
    ``share_world`` five communicators remain. Usable memory is the operator's 177.55 GiB."""
    _, dep, _, table = three_by_eight
    g = {r["name"]: r for r in cap.nccl_groups(dep)}
    assert (g["tp"]["ranks"], g["tp"]["per_node"], g["tp"]["nvls"]) == (4, 4, True)
    assert (g["dp_cp"]["ranks"], g["dp_cp"]["per_node"], g["dp_cp"]["nvls"]) == (6, 2, False)
    assert g["expt_dp"]["ranks"] == 1 and not g["expt_dp"]["nvls"]
    assert [n for n, r in g.items() if r["world"]] == ["world", "ep", "tp_dp_cp", "intra_dist_opt"]
    assert cap.nccl_after_init(dep, nvls=False, share_world=True)["communicators"] == 5
    assert cap.nccl_after_init(dep, nvls=True, share_world=False)["communicators"] == 8
    assert abs(cap.USABLE_3X8_GIB - 177.55) < 1e-9
    st = cap.step_one(table, dep)
    assert st["fp8_n1_n2"]["margin"] > st["pin_n1_n2"]["margin"] > st["pin"]["margin"]
    assert abs(st["fp8"]["room_after_init"] - st["pin"]["room_after_init"] - 3.70) < 0.01   # the FP8 codes
