"""The shared exchange-graph pool of a rank (``graphs.SharedPool``) on the host: which graph lands in
which pool, the capture order, the copy out of the pool, and the named refusals of the invariant I1 - I3
(``graphs`` module docstring). No device: the CUDA graph class, the pool token and the side stream are replaced by
recorders (``graphs._CUDAGraph`` / ``_pool_handle`` / ``_side_stream`` / ``_live_bytes`` / ``_reserved_bytes`` /
``_pool_stats``).
What needs a device -- that the bits under a shared pool are those of private pools, and the pool's measured size --
is ``test_parallel_gpu.py`` / ``test_decode_graphs_gpu.py`` (not run here)."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from isoexec.models.glm5_3_flash import graphs


class FakeGraph:
    """Records what a ``torch.cuda.CUDAGraph`` would be asked."""
    log: list = []

    def __init__(self, keep_graph: bool = False) -> None:
        self.pool_token = None

    def capture_begin(self, pool=None, capture_error_mode="global"):
        self.pool_token = pool
        FakeGraph.log.append(("begin", pool))

    def capture_end(self):
        FakeGraph.log.append(("end", self.pool_token))

    def replay(self):
        FakeGraph.log.append(("replay", self.pool_token))


def fake_device(monkeypatch):
    """The device calls of ``graphs`` as host recorders. ``state.live`` / ``state.reserved`` are what the fake
    allocator reports. The process flags of ``graphs`` (out-of-memory seen, exchange windows) are fresh."""
    state = SimpleNamespace(handles=0, live=0, reserved=0)

    def handle():
        state.handles += 1
        return ("pool", state.handles)

    @contextmanager
    def side():
        yield

    FakeGraph.log = []
    monkeypatch.setattr(graphs, "_CUDAGraph", FakeGraph)
    monkeypatch.setattr(graphs, "_pool_handle", handle)
    monkeypatch.setattr(graphs, "_side_stream", side)
    monkeypatch.setattr(graphs, "_live_bytes", lambda: state.live)
    monkeypatch.setattr(graphs, "_reserved_bytes", lambda: state.reserved)
    # the pool's own segments: the fake allocator has one pool at a time under test unless a test says otherwise
    # (``state.pools``: {token: [reserved, live]})
    state.pools = {}
    monkeypatch.setattr(graphs, "_pool_stats", lambda handle: tuple(state.pools.get(handle, (state.reserved, 0))))
    monkeypatch.setattr(graphs, "OOM_SEEN", {})
    graphs._stack().clear()
    return state


@pytest.fixture
def device(monkeypatch):
    return fake_device(monkeypatch)


def _rungs(pool, key, rows, ladder, state=None, grow=0, calls=None, breaks=0):
    out = torch.zeros(rows, 4)
    calls = [] if calls is None else calls

    def program(capacity):
        calls.append(("program", key, rows, capacity))
        if state is not None:
            state.reserved += grow * capacity
        for _ in range(breaks):
            graphs.cut(lambda: None)
        return torch.full((rows, 4), float(capacity))

    r = graphs.Rungs(ladder, program, lambda ladder_: (ladder_[0], 1), lambda c: calls.append(("synthetic", c)),
                     out=out, pool=pool, key=key)
    return r, out, calls


def test_one_pool_per_rank_holds_every_layer_size_and_capacity(device):
    """Every exchange graph of a rank -- 3 MoE layers x 2 capture sizes x the ladder -- is captured with the SAME
    pool token; another rank's graphs with another one; the pool's records say which graph it holds."""
    comm0, comm1 = SimpleNamespace(rank=0, size=2), SimpleNamespace(rank=1, size=2)
    pool0, pool1 = graphs.exchange_pool(comm0), graphs.exchange_pool(comm1)
    assert graphs.exchange_pool(comm0) is pool0 and pool0 is not pool1
    ladders = {8: (16, 32, 64), 4: (16, 32)}
    for layer in ("layers.3.mlp", "layers.4.mlp", "layers.5.mlp"):
        for rows, ladder in ladders.items():
            _rungs(pool0, layer, rows, ladder)[0].capture_all()
    _rungs(pool1, "layers.3.mlp", 8, ladders[8])[0].capture_all()
    begins = [token for kind, token in FakeGraph.log if kind == "begin"]
    assert len(begins) == 3 * 5 + 3 and set(begins[:15]) == {pool0.handle()} and set(begins[15:]) == {pool1.handle()}
    assert pool0.handle() != pool1.handle() and device.handles == 2
    assert pool0.graphs() == 15 and pool1.graphs() == 3
    assert pool0.by_key() == {layer: {8: (64, 32, 16), 4: (32, 16)}
                              for layer in ("layers.3.mlp", "layers.4.mlp", "layers.5.mlp")}
    assert all(r["segments"] == 1 and r["live_delta"] == 0 for r in pool0.records)


def test_a_transport_without_attributes_still_has_one_pool(device):
    class Slotted:
        __slots__ = ("rank", "size")

        def __init__(self):
            self.rank, self.size = 0, 1
    comm = Slotted()
    assert graphs.exchange_pool(comm) is graphs.exchange_pool(comm)
    assert graphs.exchange_pool(Slotted()) is not graphs.exchange_pool(comm)


def test_the_largest_capacity_is_captured_first_after_its_eager_pass(device):
    pool = graphs.SharedPool("r0")
    rungs, _, calls = _rungs(pool, "moe", 8, (16, 32, 64))
    rungs.capture_all()
    assert calls == [("synthetic", 64), ("program", "moe", 8, 64), ("synthetic", 32), ("program", "moe", 8, 32),
                     ("synthetic", 16), ("program", "moe", 8, 16)]
    assert set(rungs.chains) == {16, 32, 64} and [r["capacity"] for r in pool.records] == [64, 32, 16]


def test_the_result_is_copied_out_of_the_pool_by_the_capture(device):
    """``Rungs`` owns the copy into the step's output rows (I2): the program returns its result; a program that
    returns nothing is refused by name."""
    pool = graphs.SharedPool("r0")
    rungs, out, _ = _rungs(pool, "moe", 8, (16,))
    rungs.capture_all()
    assert float(out.min()) == float(out.max()) == 16.0            # the (host) copy ran inside the capture scope
    bad = graphs.Rungs((16,), lambda capacity: None, lambda ladder: (16, 1), lambda c: None, out=out, pool=pool, key="x")
    with pytest.raises(graphs.PoolError, match="GLM_EXCHANGE_POOL_RESULT"):
        bad.capture_all()
    assert graphs.enclosing() is None                               # the refused capture left no chain open


def test_a_step_chain_in_the_exchange_pool_is_refused(device):
    """I1: the enclosing step chain must not capture into the rank's exchange pool."""
    pool = graphs.SharedPool("r0")
    rungs, _, _ = _rungs(pool, "moe", 8, (16,))
    with graphs.capture(pool=pool.handle()):                        # a step chain given the exchange pool's token
        with pytest.raises(graphs.PoolError, match="GLM_EXCHANGE_POOL_ALIAS"):
            graphs.cut(lambda: None, at_capture=rungs.capture_all)
    other, _, _ = _rungs(pool, "moe", 8, (16,))
    with graphs.capture(pool=("pool", "vllm")):                     # a step chain in another pool: admitted
        graphs.cut(lambda: None, at_capture=other.capture_all)
    assert pool.graphs() == 1 and other.chains[16].pool() == pool.handle()


def test_two_graphs_of_one_pool_are_never_in_flight_together(device):
    """I3: a replay (or a capture) of a graph of the pool that begins inside another graph's replay is refused by
    name; a graph of ANOTHER pool may run there (another rank at a barrier of the multiplexed transport)."""
    pool, peer = graphs.SharedPool("r0"), graphs.SharedPool("r1")
    a, _, _ = _rungs(pool, "layers.3.mlp", 8, (16,), breaks=1)      # two segments, one host break
    b, _, _ = _rungs(pool, "layers.4.mlp", 8, (16,))
    c, _, _ = _rungs(peer, "layers.3.mlp", 8, (16,))
    for r in (a, b, c):
        r.capture_all()
    assert pool.records[0]["segments"] == 2
    kind, inside = a.chains[16].items[1]
    assert kind == "break"
    seen = []

    def nested():
        c.run()                                                     # another pool: fine
        with pytest.raises(graphs.PoolError, match="GLM_EXCHANGE_POOL_INTERLEAVED"):
            b.run()
        late, _, _ = _rungs(pool, "layers.5.mlp", 8, (16,))
        with pytest.raises(graphs.PoolError, match="GLM_EXCHANGE_POOL_INTERLEAVED"):
            late.capture_all()
        seen.append(1)
    a.chains[16].items[1] = ("break", nested)
    a.run()
    assert seen == [1]
    b.run()                                                         # after a's replay ended: admitted
    a.chains[16].items[1] = (kind, inside)
    assert [r["replays"] for r in pool.records[:2]] == [1, 1] and peer.records[0]["replays"] == 1
    # an error inside a replay leaves the pool usable (the flight ends with the replay)
    a.chains[16].items[1] = ("break", lambda: (_ for _ in ()).throw(ValueError("boom")))
    with pytest.raises(ValueError):
        a.run()
    b.run()


def test_replays_in_any_order_use_the_pools_graphs_and_count(device):
    pool = graphs.SharedPool("r0")
    order = []
    sets = []
    for layer in ("l3", "l4"):
        r, _, _ = _rungs(pool, layer, 8, (16, 32))
        r.capture_all()
        sets.append(r)
    picks = iter([32, 16, 16, 32, 32])
    for r in (sets[0], sets[1], sets[0], sets[1], sets[1]):
        r._choose = lambda ladder, p=picks: (next(p), 3)
        r.run()
        order.append(r.key)
    replays = [token for kind, token in FakeGraph.log if kind == "replay"]
    assert replays == [pool.handle()] * 5
    assert sets[0].chosen == {32: 1, 16: 1} and sets[1].chosen == {16: 1, 32: 2}
    assert {(r["key"], r["capacity"]): r["replays"] for r in pool.records} == {
        ("l3", 32): 1, ("l3", 16): 1, ("l4", 32): 2, ("l4", 16): 1}


def test_the_pool_reports_its_growth_and_what_outlived_a_capture(device):
    """``reserved_delta`` per graph is what the capture added to the allocator's reserved bytes: with the largest
    graph first the later ones add nothing (the fake allocator grows only above its high-water mark, as blocks a
    capture freed are reused by the next); a one-segment capture that leaves live bytes is listed by ``leaked``."""
    pool = graphs.SharedPool("r0")
    peak = {"v": 0}
    out = torch.zeros(8, 4)

    def program(capacity):
        need = 1000 * capacity
        if need > peak["v"]:
            device.reserved += need - peak["v"]
            peak["v"] = need
        return torch.ones(8, 4)

    for layer in ("l3", "l4"):
        graphs.Rungs((16, 32, 64), program, lambda ladder: (16, 1), lambda c: None, out=out, pool=pool,
                     key=layer).capture_all()
    assert [r["reserved_delta"] for r in pool.records] == [64000, 0, 0, 0, 0, 0]
    assert pool.grown_bytes() == 64000 and pool.leaked() == []

    def leaking(capacity):
        device.live += 512
        return torch.ones(8, 4)
    graphs.Rungs((16,), leaking, lambda ladder: (16, 1), lambda c: None, out=out, pool=pool, key="l5").capture_all()
    assert [(r["key"], r["live_delta"]) for r in pool.leaked()] == [("l5", 512)]


def test_the_seam_names_one_pool_per_ep_transport():
    """``seams._ep_decode`` takes the pool of the rank's EP transport: the debug path's one-rank group is ONE
    transport object per process."""
    from isoexec.models.glm5_3_flash import seams

    a, b = seams._one_rank_group(288), seams._one_rank_group(288)
    assert a.comm is b.comm and graphs.exchange_pool(a.comm) is graphs.exchange_pool(b.comm)


def test_the_pool_records_its_own_exact_bytes_not_the_process_counters(device):
    """``pool_bytes`` / ``pool_delta`` / ``pool_live`` come from the pool's own segments (``graphs._pool_stats`` of the
    pool's token): what another pool or ordinary memory reserves meanwhile (the process-wide ``reserved_delta``)
    is not in them; bytes of the pool still allocated after a capture are listed by ``leaked`` whatever the
    number of segments."""
    pool, peer = graphs.SharedPool("r0"), graphs.SharedPool("r1")
    out = torch.zeros(8, 4)

    def program(capacity):
        device.pools[pool.handle()] = [max(device.pools.get(pool.handle(), [0, 0])[0], 1000 * capacity), 0]
        device.reserved += 5000 * capacity            # the process: this pool, a peer's, ordinary memory
        return torch.ones(8, 4)

    device.pools[peer.handle()] = [777, 0]
    graphs.Rungs((16, 64), program, lambda ladder: (16, 1), lambda c: None, out=out, pool=pool, key="l3").capture_all()
    assert [(r["capacity"], r["pool_bytes"], r["pool_delta"], r["pool_live"]) for r in pool.records] == [
        (64, 64000, 64000, 0), (16, 64000, 0, 0)]
    assert [r["reserved_delta"] for r in pool.records] == [320000, 80000] and pool.pool_bytes() == 64000
    assert pool.leaked() == []

    def leaking(capacity):
        graphs.cut(lambda: None)                      # two segments
        device.pools[pool.handle()] = [64000, 512]
        return torch.ones(8, 4)
    graphs.Rungs((16,), leaking, lambda ladder: (16, 1), lambda c: None, out=out, pool=pool, key="l4").capture_all()
    assert [(r["key"], r["segments"], r["pool_live"]) for r in pool.leaked()] == [("l4", 2, 512)]


# ------------------------------------------------- the measured pool against the fitted model
def _records(*rows_capacity_pool):
    return [{"key": "l3", "rows": r, "capacity": c, "pool_bytes": b} for r, c, b in rows_capacity_pool]


def test_the_pool_model_has_explicit_terms_and_an_error_bar():
    """``EXCHANGE_POOL_MODEL``: fixed + per exchanged row of the largest graph (ep x capacity) + per row of its expert
    program (the FP8 kernel's static row capacity) + per MoE layer + per rung + per capture size; the estimate
    used as a bound is the model + the fit's residual."""
    from isoexec.models.glm5_3_flash import preflight
    from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0

    m = preflight.EXCHANGE_POOL_MODEL
    assert set(m) == {"fixed", "per_row", "per_program_row", "per_layer", "per_rung", "per_size", "residual"}
    assert m["per_row"] > 0 and m["per_program_row"] > 0 and m["residual"] >= 0
    assert all(m[k] >= 0 for k in ("fixed", "per_layer", "per_rung", "per_size"))
    # the expert program's rows are the FP8 kernel's: routes + a partial tile per expert, rounded to the tile
    for routes, experts in ((4160, 37), (4224, 73), (4352, 145), (520, 37), (65, 37), (5, 289)):
        tile = ue8m0.alignment_for(routes, experts)
        want = -(-(routes + min(experts, routes) * (tile - 1)) // tile) * tile
        assert preflight.expert_program_rows(routes, experts) == want
    assert preflight.expert_program_rows(4160, 37) == 8960 and preflight.expert_program_rows(0, 37) == 0
    # node8x8's largest graph: EP 8, 512 seats -> 64 home rows, capacity 512, 36 owned experts + the shared one
    t = preflight.exchange_pool_terms(8, 512, 64, 37, moe_layers=42, rungs=256, sizes=51)
    assert (t["exchanged_rows"], t["program_rows"]) == (4096, 8960)
    want = {"fixed": m["fixed"], "rows": m["per_row"] * 4096, "program": m["per_program_row"] * 8960,
            "layers": m["per_layer"] * 41, "rungs": m["per_rung"] * 255, "sizes": m["per_size"] * 50}
    assert all(abs(t[k] - v) <= 1 for k, v in want.items())
    assert abs(t["model"] - sum(want.values())) <= 3 and t["residual"] == int(m["residual"])
    assert t["estimate"] == t["model"] + t["residual"] == preflight.exchange_pool_bytes(8, 512, 64, 37, 42, 256, 51)
    # the terms of the largest graph alone
    one = preflight.exchange_pool_terms(2, 64, 8, 145)
    assert one["layers"] == one["rungs"] == one["sizes"] == 0 and one["exchanged_rows"] == 128


def test_a_measured_pool_within_the_estimate_passes_and_is_printed_beside_the_model():
    """Per rank and capture size: the exact pool, what the size added, and the model for what has been captured
    so far (the largest graph, rungs per MoE layer, sizes); exactly the estimate is not an excess."""
    from isoexec.models.glm5_3_flash import preflight

    first = preflight.exchange_pool_terms(2, 64, 8, 145, moe_layers=1, rungs=2, sizes=1)
    second = preflight.exchange_pool_terms(2, 64, 8, 145, moe_layers=1, rungs=4, sizes=2)
    records = _records((8, 64, first["model"]), (8, 32, first["model"]), (4, 32, second["estimate"]),
                       (4, 16, second["estimate"]))
    rep = preflight.pool_growth_report({"ep rank 0 of 2": records}, ep=2, local_experts=145, moe_layers=1,
                                       size_of={8: 16, 4: 8})
    assert rep["ok"] and rep["failures"] == []
    a, b = rep["ranks"]["ep rank 0 of 2"]
    assert (a["rows"], a["size"], a["graphs"], a["largest_capacity"], a["rungs"], a["sizes"]) == (8, 16, 2, 64, 2, 1)
    assert a["pool"] == a["grown"] == first["model"] and a["estimate"] == first["estimate"] and not a["over"]
    assert (b["rungs"], b["sizes"], b["pool"], b["grown"]) == (4, 2, second["estimate"], second["estimate"] - first["model"])
    assert b["estimate"] == second["estimate"] and not b["over"]
    text = "\n".join(rep["lines"])
    assert f"pool {first['model']} B exact" in text and f"estimate {first['estimate']} B" in text
    assert "[ep 2 x 64]" in text and "145 experts" in text and rep["lines"][-1].startswith("[GLM53-POOL] verdict: PASS")
    # several MoE layers: the rungs are counted per layer (6 graphs of 3 layers are 2 rungs)
    three = _records(*[(8, c, first["model"]) for c in (64, 32)] * 3)
    rep = preflight.pool_growth_report({"r": three}, ep=2, local_experts=145, moe_layers=3)
    assert rep["ranks"]["r"][0]["rungs"] == 2 and rep["ranks"]["r"][0]["graphs"] == 6
    # the largest graph so far is the one the estimate is taken for: a small size captured first is judged on its own
    small = preflight.exchange_pool_terms(2, 32, 4, 145, 1, 1, 1)
    rep = preflight.pool_growth_report({"r": _records((4, 32, small["estimate"]), (8, 64, small["estimate"]))}, ep=2,
                                       local_experts=145, moe_layers=1)
    assert [e["largest_capacity"] for e in rep["ranks"]["r"]] == [32, 64] and rep["ok"]


def test_a_measured_pool_above_the_estimate_fails_by_name():
    from isoexec.models.glm5_3_flash import preflight

    kw = {"ep": 2, "local_experts": 145, "moe_layers": 1}
    est = preflight.exchange_pool_bytes(2, 64, 8, 145)
    rep = preflight.pool_growth_report({"r0": _records((8, 64, est + 1))}, size_of={8: 16}, **kw)
    assert not rep["ok"] and rep["ranks"]["r0"][0]["over"]
    assert rep["failures"][0].startswith("GLM_EXCHANGE_POOL_OVER_ESTIMATE") and f"{est + 1} B measured > {est} B" in rep["failures"][0]
    assert "EXCEEDS THE ESTIMATE" in rep["lines"][0] and rep["lines"][-1].startswith("[GLM53-POOL] verdict: FAIL")
    # every rank is judged on its own pool: one rank over, one within
    rep = preflight.pool_growth_report({"r0": _records((8, 64, est)), "r1": _records((8, 64, est + 1))}, **kw)
    assert not rep["ok"] and [rows[0]["over"] for rows in rep["ranks"].values()] == [False, True]
    # a pool that only exceeds the estimate at a later, smaller size fails there
    late = preflight.exchange_pool_bytes(2, 64, 8, 145, 1, 2, 2)
    rep = preflight.pool_growth_report({"r0": _records((8, 64, est), (4, 32, late + 1))}, **kw)
    assert not rep["ok"] and [e["over"] for e in rep["ranks"]["r0"]] == [False, True]
    # the EP degree is part of the estimate: the same bytes at twice the exchanged rows are within it
    assert preflight.pool_growth_report({"r0": _records((8, 64, est + 1))}, ep=4, local_experts=145, moe_layers=1)["ok"]


def test_a_missing_measurement_is_a_failure_not_a_pass():
    from isoexec.models.glm5_3_flash import preflight

    for pools in ({}, {"r0": []}, {"r0": _records((8, 64, None))},
                  {"r0": [{"key": "l3", "rows": 8, "capacity": 64, "reserved_delta": 10}]}):
        rep = preflight.pool_growth_report(pools, ep=2, local_experts=145, moe_layers=1)
        assert not rep["ok"] and all(f.startswith("GLM_EXCHANGE_POOL_UNMEASURED") for f in rep["failures"]), rep


def test_the_records_of_a_fake_run_feed_the_report(device):
    """``SharedPool.records`` as ``Rungs.capture_all`` writes them are what the report reads."""
    from isoexec.models.glm5_3_flash import preflight

    pool = graphs.SharedPool("r0")
    size = preflight.exchange_pool_terms(2, 32, 8, 145, 1, 2, 1)["model"]

    def program(capacity):
        device.pools[pool.handle()] = [size, 0]
        return torch.ones(8, 4)

    graphs.Rungs((16, 32), program, lambda ladder: (16, 1), lambda c: None, out=torch.zeros(8, 4), pool=pool,
                 key="l3").capture_all()
    rep = preflight.pool_growth_report({"r0": pool.records}, ep=2, local_experts=145, moe_layers=1, size_of={8: 16})
    assert rep["ok"] and rep["ranks"]["r0"][0]["pool"] == size and rep["ranks"]["r0"][0]["largest_capacity"] == 32


def test_only_full_capacity_needs_no_peer_count_on_the_engine():
    import torch
    from isoexec.ops.moe.glm_checkpoint_sm100 import ep

    ids = torch.empty((2, 8), dtype=torch.int32)
    ladder = ep.capacity_ladder(2, 8, 8)
    assert ladder == (16,)
    assert ep.choose_capacity(ids, None, None, ladder, measure_largest=False) == (16, None)
