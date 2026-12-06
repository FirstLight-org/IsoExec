"""The V4.1 trainer EP preflight's arithmetic on CPU: groups, cross-host pairs, wire bytes, the per-step projection,
the flagged items and the verdict (``scripts/v41_trainer_ep_preflight.py``; the timings themselves need GPUs)."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/v41_trainer_ep_preflight.py"
spec = importlib.util.spec_from_file_location("v41_trainer_ep_preflight", SCRIPT)
pre = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pre)

HOSTS_4X8 = [f"node{r // 8}" for r in range(32)]


def test_stats_median_and_nearest_rank_p90():
    s = pre.stats([5, 1, 4, 2, 3, 10, 9, 8, 7, 6])
    assert s["median_ms"] == 5.5 and s["p90_ms"] == 9 and s["min_ms"] == 1 and s["max_ms"] == 10 and s["iters"] == 10
    assert pre.stats([3.0])["p90_ms"] == 3.0


def test_layout_groups_and_refusals():
    g = pre.layout(32, 4, 32)
    assert g["tp"][1] == [4, 5, 6, 7] and g["dp"][0] == list(range(0, 32, 4)) and g["ep"] == [list(range(32))]
    assert g["edp"][3] == [3]
    g = pre.layout(32, 4, 8)
    assert g["ep"][2] == list(range(16, 24)) and g["edp"][1] == [1, 9, 17, 25]
    with pytest.raises(ValueError):
        pre.layout(32, 3, 32)
    with pytest.raises(ValueError):
        pre.layout(32, 4, 12)


def test_cross_host_pairs_4x8():
    g = pre.layout(32, 4, 32)
    assert pre.directed_pairs(g["ep"], HOSTS_4X8) == {"directed": 992, "cross_host": 768}
    assert pre.directed_pairs(g["tp"], HOSTS_4X8) == {"directed": 96, "cross_host": 0}
    assert pre.directed_pairs(g["dp"], HOSTS_4X8) == {"directed": 224, "cross_host": 192}
    assert pre.directed_pairs(pre.layout(32, 4, 8)["ep"], HOSTS_4X8)["cross_host"] == 0      # EP8 = one host
    assert pre.directed_pairs(pre.layout(32, 4, 16)["ep"], HOSTS_4X8) == {"directed": 480, "cross_host": 256}


def test_home_rows_and_microbatches():
    assert [pre.home_rows(1536, 4, r) for r in range(4)] == [384] * 4
    assert [pre.home_rows(10, 4, r) for r in range(4)] == [2, 3, 2, 3]
    assert pre.default_microbatches(512, 8) == 64 and pre.default_microbatches(512, 32) == 16
    assert pre.default_microbatches(512, 3) == 171


def test_wire_and_pass_bytes():
    H, E = 5120, 384
    w = pre.wire(H, E)
    assert w["isoexec_forward"] == {"out": 2 * H + 8, "back": 2 * H, "counts": 8}     # BF16 row, int32 id, FP32 w
    assert w["isoexec_backward"]["back"] == 2 * H + 4               # BF16 dX rows and FP32 route-weight gradients
    assert w["isoexec_lowbit_forward"] == {"out": 2 * H + 4, "back": 2 * H, "counts": 8}
    assert w["isoexec_lowbit_backward"] == {"out": 2 * H, "back": 2 * H, "counts": 0}  # kept rows: dE out, dX back
    assert w["native_backward"] == {"out": 2 * H, "back": 2 * H + 4, "counts": 0}
    hosts = ["a", "a", "b", "b"]
    send, recv = [5, 1, 2, 3], [4, 0, 6, 1]
    spec = {"out": 10, "back": 100, "counts": 1}
    off, xh = pre.pass_bytes(spec, send, recv, 0, hosts)
    assert off == (1 * 10 + 0 + 1) + (2 * 10 + 6 * 100 + 1) + (3 * 10 + 1 * 100 + 1)
    assert xh == (2 * 10 + 6 * 100 + 1) + (3 * 10 + 1 * 100 + 1)


def test_replicated_bytes():
    b = pre.replicated_bytes(384, 5120, 2304, 32, 8, 1, 4, 40)
    whole = 384 * 5120 + 3 * 2304 * 5120                            # 37.4M FP32 per MoE layer, once per step
    assert b["isoexec_elements"] == 40 * whole and b["isoexec_bytes"] == 2 * 40 * whole * 4 * 31 // 32
    assert b["isoexec_edp_elements"] == 0 and b["isoexec_edp_bytes"] == 0
    native = 384 * 5120 + 3 * 2304 * 5120 // 4
    assert b["native_elements"] == 40 * native and b["native_bytes"] == 2 * 40 * native * 4 * 7 // 8
    b = pre.replicated_bytes(384, 5120, 2304, 8, 8, 4, 4, 40)
    assert b["isoexec_edp_elements"] == 40 * (384 * 5120 + 3 * 2304 * 5120)


def _t(ms):
    return {"median_ms": ms, "p90_ms": ms * 1.2}


def _exchange(tokens, iso_f, iso_b, nat_f, nat_b, lowbit=None):
    e = {"tokens": tokens, "isoexec": {"forward": _t(iso_f), "backward": _t(iso_b)},
         "native": {"forward": _t(nat_f), "backward": _t(nat_b), "GBps": 20.0}}
    if lowbit is not None:
        e["isoexec_lowbit"] = {"forward": _t(lowbit[0]), "backward": _t(lowbit[1])}
    return e


def test_projection_items_and_verdict():
    exchange = [_exchange(512, 1.0, 2.0, 1.0, 1.5, lowbit=(0.6, 2.5)), _exchange(1536, 3.0, 4.5, 3.0, 4.0)]
    for e, (iso_f, iso_b, nat_f, nat_b) in zip(exchange, ((0.5, 1.2, 0.5, 0.8), (2.0, 3.0, 2.0, 2.0))):
        e["isoexec"]["forward"]["a2a_median_ms"], e["isoexec"]["backward"]["a2a_median_ms"] = iso_f, iso_b
        e["native"]["forward"]["a2a_median_ms"], e["native"]["backward"]["a2a_median_ms"] = nat_f, nat_b
    sums = {"isoexec": {"per_step": _t(500.0)}, "isoexec_edp": _t(0.0), "native": _t(400.0)}
    proj = pre.project(exchange, sums, microbatches=64, moe_layers=40, logprob_passes=1)
    p = proj[0]
    assert p["isoexec"]["exchange"] == pytest.approx(64 * 40 * 3.0 / 1e3)
    assert p["isoexec"]["forward_only_pass"] == pytest.approx(64 * 40 * 1.0 / 1e3)
    assert p["isoexec"]["replicated_sum"] == pytest.approx(0.5)                       # once per step
    assert p["native"]["replicated_sum"] == pytest.approx(0.4)
    iso = 7.68 + 2.56 + 0.5
    nat = 64 * 40 * 2.5 / 1e3 + 2.56 + 0.4
    assert p["isoexec"]["step"] == pytest.approx(iso) and p["native"]["step"] == pytest.approx(nat)
    assert p["ratio"] == pytest.approx(iso / nat)
    low = 64 * 40 * (0.6 + 2.5) / 1e3 + 64 * 40 * 0.6 / 1e3 + 0.5                     # its own STE backward
    assert p["isoexec_lowbit"]["step"] == pytest.approx(low) and "isoexec_lowbit" not in proj[1]
    assert p["ratio_lowbit"] == pytest.approx(low / nat)

    items = {c["item"]: c for c in pre.compare(exchange, proj, 1.10)}
    assert not items["exchange_forward@512"]["flag"] and items["exchange_forward@512"]["ratio"] == 1.0
    row = items["exchange_backward@512"]
    assert row["flag"] and row["ratio"] == pytest.approx(2.0 / 1.5)
    assert items["exchange_backward@1536"]["flag"] and items["exchange_backward@1536"]["ratio"] == 1.125
    assert not items["exchange_forward@1536"]["flag"]
    assert items["exchange_forward_lowbit@512"]["ratio"] == pytest.approx(0.6)
    assert items["projected_step_lowbit@512"]["ratio"] == pytest.approx(low / nat)
    assert items["exchange_backward_lowbit@512"]["ratio"] == pytest.approx(2.5 / 1.5)
    assert not items["exchange_forward_a2a@512"]["flag"]
    assert items["exchange_backward_a2a@512"]["ratio"] == pytest.approx(1.5)
    row = items["exchange_backward_a2a@1536"]
    assert row["flag"] and row["unit"].startswith("ms in")
    assert items["replicated_grads_per_step"]["flag"] and items["replicated_grads_per_step"]["unit"] == "s per step"
    assert items["projected_step@512"]["flag"] and items["projected_step@512"]["ratio"] == pytest.approx(iso / nat)
    row = items["projected_step@1536"]                    # 64 x 40 x 10.5 ms + 0.5 s vs 64 x 40 x 10 ms + 0.4 s
    assert not row["flag"] and row["ratio"] == pytest.approx((26.88 + 0.5) / (25.6 + 0.4))

    v = pre.verdict(list(items.values()), exchange, single_host=False, min_native_gbps=8.0, max_ratio=1.10)
    assert v["result"] == "REVIEW" and v["fabric_ok"] and v["native_exchange_tokens"] == 1536
    assert "replicated_grads_per_step" in v["flags"]
    assert pre.verdict([], exchange, single_host=False, min_native_gbps=25.0, max_ratio=1.1)["result"] == "FABRIC"
    v = pre.verdict([], exchange, single_host=True, min_native_gbps=25.0, max_ratio=1.1)
    assert v["result"] == "OK" and v["fabric_ok"] is None


def test_native_without_traffic_is_flagged_not_divided():
    exchange = [_exchange(512, 1.0, 1.0, 1.0, 1.0)]
    sums = {"isoexec": {"per_step": _t(1.0)}, "isoexec_edp": _t(0.0), "native": _t(0.0)}     # DP 1
    proj = pre.project(exchange, sums, microbatches=1, moe_layers=1, logprob_passes=0)
    items = {c["item"]: c for c in pre.compare(exchange, proj, 1.1)}
    row = items["replicated_grads_per_step"]
    assert row["ratio"] is None and row["flag"]
    assert "exchange_forward_a2a@512" not in items                 # no comm clock in this record


def test_model_shapes_and_admission_from_the_released_config():
    cfg, shapes = pre.model_shapes(pre.CONFIG)
    assert (shapes["hidden"], shapes["experts"], shapes["top_k"], shapes["shared_experts"],
            shapes["moe_intermediate"], shapes["moe_layers"]) == (5120, 384, 6, 1, 2304, 40)
    assert shapes["moe_rows"] == list(range(40)) and shapes["hash_routed_rows"] == []
    assert pre.isoexec_admission(cfg, 1, 32, 32) == {"admitted": True}
    assert pre.isoexec_admission(cfg, 4, 4, 8) == {"admitted": True}
    assert pre.isoexec_admission(cfg, 4, 32, 8) == {"admitted": True}           # TP4 / DP8 / EP32 / ETP1
    refused = pre.isoexec_admission(cfg, 4, 2, 8)                               # an EP group inside a TP group
    assert not refused["admitted"] and refused["code"] == "EP_GROUP"


def test_layout_comes_from_the_declaration():
    a = pre.parse([])
    assert (a.deployment.name, a.tp, a.ep, a.world) == ("node3x8_gsm8k_lowbit.json", 4, 24, 24)
    assert pre.default_microbatches(a.sequences_per_step, 6) == 64            # 96 prompts x 4 samples over DP6
    assert pre.layout(24, 4, 24)["dp"][0] == list(range(0, 24, 4))
    four = pre.DEPLOYMENT.with_name("node4x8_gsm8k_lowbit.json")
    a = pre.parse(["--deployment", str(four)])
    assert (a.tp, a.ep, a.world) == (4, 32, 32) and pre.default_microbatches(a.sequences_per_step, 8) == 48
    a = pre.parse(["--tp", "1"])
    assert (a.tp, a.ep) == (1, 24) and pre.default_microbatches(a.sequences_per_step, 24) == 16
