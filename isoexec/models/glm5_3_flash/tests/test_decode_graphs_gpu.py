"""Captured decode steps of the slice model (TP 1 / EP 1, ``model.GlmEngine(decode_graphs=...)``) on RELEASED weights.

A step in which every request advances by one token replays a captured CUDA graph (``graphs.Chain``) of the smallest
capture size that holds it; prefill chunks and mixed steps run eagerly. Requests join (chunked prefill) and finish at
different steps, so the composition of the captured batch changes between replays and several capture sizes are used.

* the decode step has no host synchronisation (``torch.cuda.set_sync_debug_mode("error")`` around the eager step);
* graph replay == the eager engine at every step == the trainer's whole-sequence pass at every position (logits and
  log-probs, bit for bit), both latent caches;
* after an in-place weight update and the refresh, the graphs captured BEFORE it produce the new weights' bits;
* the EP size-class path on one rank (``seams.EP1_CAPACITY_ENV``: router, capacity choice as a break of the chain,
  one captured graph per capacity) == the same.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path

import pytest
import torch

from isoexec.core.arch import live_device_arch

SLICE = Path(os.environ["ISOEXEC_GLM53_SLICE"]) if os.environ.get("ISOEXEC_GLM53_SLICE") else None
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100" or SLICE is None or not SLICE.is_dir(),
                                reason="needs an SM100 device and the four-layer GLM-5.3-Flash FP8 slice")

from isoexec.models.glm5_3_flash import config as gcfg  # noqa: E402
from isoexec.models.glm5_3_flash import graphs, seams  # noqa: E402
from isoexec.models.glm5_3_flash.model import GlmModel, ModelWeights  # noqa: E402
from isoexec.models.glm5_3_flash.seams import Fp8CheckpointProjections  # noqa: E402

VOCAB = 154880
#: (first step, prompt tokens, total tokens) per request: joins at steps 0, 0, 3, 9, 14, 22, different lengths
PLAN = [(0, 21, 44), (0, 9, 30), (3, 30, 58), (9, 17, 41), (14, 5, 52), (22, 33, 47), (23, 12, 40)]
CHUNK = 16
SIZES = (1, 2, 4, 8)


@pytest.fixture(scope="module")
def world():
    geom = gcfg.geometry(json.loads((SLICE / "config.json").read_text()))
    weights = ModelWeights.from_checkpoint(SLICE, geom)
    models = {}

    def model(latent_cache):
        if latent_cache not in models:
            models[latent_cache] = GlmModel(geom, weights, Fp8CheckpointProjections(), latent_cache=latent_cache)
        return models[latent_cache]
    yield geom, weights, model
    # the weights, their derived operands and the captured graphs' pools leave the card with this module (the
    # modules collected after it load their own copies in the same process)
    before = torch.cuda.memory_allocated()
    models.clear()
    seams.EP_DECODE["captured"].clear()
    # pytest keeps the yielded tuple until this teardown returns: empty the weights themselves
    weights.blocks.clear()
    weights.embed = weights.norm = weights.lm_head = None
    del weights, model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[GRAPHS] module teardown: {before / 2**30:.1f} GiB allocated -> {torch.cuda.memory_allocated() / 2**30:.1f} "
          f"GiB ({torch.cuda.memory_reserved() / 2**30:.1f} GiB reserved)", flush=True)


def _bits(t):
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _differ(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    return int((_bits(a) != _bits(b)).sum())


def _ids(seed=5):
    g = torch.Generator().manual_seed(seed)
    t = max(total for _, _, total in PLAN)
    ids = torch.randint(0, VOCAB, (len(PLAN), t), generator=g).cuda()
    targets = torch.randint(0, VOCAB, (len(PLAN), t), generator=g).cuda()
    mask = (torch.arange(t)[None, :] < torch.tensor([total for _, _, total in PLAN])[:, None]).cuda()
    return ids, mask, targets


def schedule(plan=PLAN, chunk=CHUNK):
    """Per step ``{request: (from, to)}``: a request joins at its first step, prefills its prompt in chunks of
    ``chunk`` and then advances one token per step until its total."""
    done = [0] * len(plan)
    steps, step = [], 0
    while any(done[r] < plan[r][2] for r in range(len(plan))):
        feeds = {}
        for r, (first, prompt, total) in enumerate(plan):
            if step < first or done[r] >= total:
                continue
            n = min(chunk, prompt - done[r]) if done[r] < prompt else 1
            feeds[r] = (done[r], done[r] + n)
            done[r] += n
        if feeds:
            steps.append(feeds)
        step += 1
    return steps


def run(engine, ids, steps, *, hidden=False, each=None):
    """Drive ``engine`` through ``steps``; returns the rows of every request in position order (row-major over the
    valid tokens: the trainer's order). ``each(step, feeds, rows)``: called with every step's output rows."""
    out = [[] for _ in range(ids.shape[0])]
    for i, feeds in enumerate(steps):
        got = engine.step({r: ids[r, a:b] for r, (a, b) in feeds.items()}, hidden=hidden).logits
        if each is not None:
            each(i, feeds, got)
        off = 0
        for r in sorted(feeds):
            n = feeds[r][1] - feeds[r][0]
            out[r].append(got[off:off + n])
            off += n
    return torch.cat([x for rows in out for x in rows])


def test_the_schedule_mixes_prefill_and_decode_steps_and_changes_the_batch():
    steps = schedule()
    decode = [f for f in steps if all(b - a == 1 and a > 0 for a, b in f.values())]
    sizes = {len(f) for f in decode}
    buckets = {next(b for b in SIZES if b >= n) for n in sizes}
    assert len(decode) > 40 and len(steps) - len(decode) >= 8 and buckets == set(SIZES)
    # the set of requests in a decode step changes between consecutive replays (joins and finishes)
    assert sum(1 for a, b in zip(decode, decode[1:]) if set(a) != set(b)) >= 8


@pytest.mark.parametrize("latent_cache", ["bf16", "fp8"])
def test_the_decode_step_has_no_host_synchronisation(world, latent_cache):
    _, _, model = world
    m = model(latent_cache)
    eng = m.engine(4, 128)
    dev = "cuda"
    with torch.no_grad():
        eng.step({r: torch.randint(0, VOCAB, (5 + r,)) for r in range(3)})          # context for three requests
        bufs = (torch.randint(0, VOCAB, (4,), device=dev), torch.tensor([0, 1, 2, eng.null], dtype=torch.int32, device=dev),
                torch.tensor([5, 6, 7, 0], device=dev))
        eng._decode_rows(*bufs, False)                                                # derives the held operands
        bufs[2].add_(torch.tensor([1, 1, 1, 0], device=dev))
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            out = eng._decode_rows(*bufs, False)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    assert out.shape == (4, VOCAB) and torch.isfinite(out[:3].float()).all()


@pytest.mark.parametrize("latent_cache", ["bf16", "fp8"])
def test_graph_replay_equals_eager_equals_the_trainer(world, latent_cache):
    _, _, model = world
    m = model(latent_cache)
    ids, mask, targets = _ids()
    steps = schedule()
    with torch.no_grad():
        tr = m.forward_train(ids, mask)
        want, tgt = tr.logits, tr.seq.gather(targets)
        want_lp = m.logprobs(want, tgt)
    assert torch.isfinite(want_lp).all()
    before = dict(graphs.STATS, rung_replays=dict(graphs.STATS["rung_replays"]))
    eager_rows = []
    eager = run(m.engine(len(PLAN), ids.shape[1], shuffle_blocks=3), ids, steps,
                each=lambda i, f, rows: eager_rows.append(rows))
    eng = m.engine(len(PLAN), ids.shape[1], shuffle_blocks=3, decode_graphs=SIZES)
    per_step = {"steps": 0, "values": 0, "differ": 0}

    def compare(i, feeds, rows):
        per_step["steps"] += 1
        per_step["values"] += rows.numel()
        per_step["differ"] += _differ(rows, eager_rows[i])
    got = run(eng, ids, steps, each=compare)
    got_lp = m.logprobs(got, tgt)
    stats = eng.graph_stats
    bad = {"graph vs eager, per step": per_step["differ"], "graph vs trainer logits": _differ(got, want),
           "graph vs trainer log-probs": _differ(got_lp, want_lp), "eager vs trainer logits": _differ(eager, want)}
    print(f"[GRAPHS] slice TP 1 / EP 1 latent {latent_cache}: {len(steps)} steps ({stats['eager']} eager with prefill "
          f"chunks of {CHUNK}, {sum(stats['replayed'].values())} decode replays at sizes {stats['replayed']}; captured "
          f"(segments, breaks) per size {stats['captured']}); {want.numel()} logits, {want_lp.numel()} log-probs, "
          f"{per_step['values']} per-step values; differing {bad}; chains captured "
          f"{graphs.STATS['chains'] - before['chains']}, replays {graphs.STATS['replays'] - before['replays']}", flush=True)
    assert not any(bad.values()), bad
    assert set(stats["replayed"]) == set(SIZES) and stats["eager"] >= 8
    assert all(v == (1, 0) for v in stats["captured"].values())                      # one graph, no host break


def test_graphs_captured_before_a_weight_update_read_the_new_weights(world):
    """Masters written in place (as an optimizer step / a weight update does), then ``refresh``: the decode graphs
    captured BEFORE keep their operand addresses, so their replays are the new weights' bits (== the eager engine and
    the trainer on the new weights); restored afterwards."""
    _, _, model = world
    m = model("bf16")
    ids, mask, targets = _ids(seed=9)
    steps = schedule()
    cut = next(i for i, f in enumerate(steps) if i > 30 and len(f) >= 3 and all(b - a == 1 for a, b in f.values()))
    eng = m.engine(len(PLAN), ids.shape[1], shuffle_blocks=3, decode_graphs=SIZES)
    with torch.no_grad():
        old = m.forward_train(ids, mask).logits
    run(eng, ids, steps[:cut])
    captured = dict(eng._captured)
    assert captured and eng.graph_stats["replayed"]
    names = [n for n in m.trainable() if n != "embed_tokens"]
    touched = [n for n in names if any(k in n for k in ("q_proj", "o_proj", "gate_proj", "down_proj", "o_norm", "hc_ffn.fn",
                                                        "gate.weight", "kv_b_proj", "input_layernorm", "k_conv"))
               and (".experts." not in n or n.split(".experts.")[1].split(".")[0] in ("0", "17", "200"))]
    g = torch.Generator().manual_seed(77)
    saved = {n: m.trainable()[n].clone() for n in touched}
    operands = {k: v.clone() for k, v in m.operands().items()}       # masters and operands are restored together
    try:
        with torch.no_grad():
            for n in touched:
                t = m.trainable()[n]
                t.mul_(1.0 + 0.02 * torch.randn(t.shape[0], *([1] * (t.dim() - 1)), generator=g).to(t.device, t.dtype))
        refreshed = m.refresh()
        fresh = m.engine(len(PLAN), ids.shape[1], shuffle_blocks=3)
        with torch.no_grad():
            new = m.forward_train(ids, mask).logits
            want = run(fresh, ids, steps)                      # an eager engine on the new weights (prefix included)
        # the graph engine's caches hold the OLD weights' prefix: rebuild its state on the new weights without
        # recapturing (the same engine object keeps its captured graphs)
        for r in range(len(PLAN)):
            eng.reset(r)
        eng.graph_stats["replayed"].clear()
        with torch.no_grad():
            got = run(eng, ids, steps)
        assert all(eng._captured[k][0] is captured[k][0] for k in captured)           # no recapture
        moved = _differ(new, old)
        bad = {"graphs (captured before) vs eager on the new weights": _differ(got, want),
               "vs the trainer on the new weights": _differ(got, new)}
        print(f"[GRAPHS] weight update in place ({len(touched)} tensors scaled, {refreshed} derived operands "
              f"refreshed): {moved} of {new.numel()} trainer logits moved; decode replays after the update at sizes "
              f"{eng.graph_stats['replayed']}; differing {bad}", flush=True)
        assert moved > new.numel() // 2 and not any(bad.values()), bad
        assert set(eng.graph_stats["replayed"]) == set(SIZES)
    finally:
        # an updated tensor stays on requantize_master of its master, so putting the checkpoint state
        # back means the masters AND the operands (in place: the captured graphs keep reading these addresses),
        # then the baseline of "this master was updated" again
        with torch.no_grad():
            for n, t in saved.items():
                m.trainable()[n].copy_(t)
            mine = m.operands()
            for k, v in operands.items():
                mine[k].copy_(v)
        m.refresh(derive=False)
        for block in m.blocks:
            block.adopt(renew=True)
    with torch.no_grad():
        assert _differ(m.forward_train(ids, mask).logits, old) == 0


def test_the_size_class_path_on_one_rank_is_a_chain_with_one_graph_per_capacity(world, monkeypatch):
    """``ISOEXEC_GLM53_EP1_CAPACITY=1``: the decode steps' MoE is the router, the capacity choice (a host break of the
    chain) and ``ep_moe_forward_capacity`` (a captured graph per capacity; one rank: the full capacity alone)."""
    geom, _, model = world
    m = model("bf16")
    ids, mask, targets = _ids(seed=21)
    steps = schedule()
    with torch.no_grad():
        want = m.forward_train(ids, mask).logits
    monkeypatch.setenv(seams.EP1_CAPACITY_ENV, "1")
    seams.EP_DECODE["captured"].clear()
    eng = m.engine(len(PLAN), ids.shape[1], shuffle_blocks=3, decode_graphs=SIZES)
    got = run(eng, ids, steps)
    rungs = seams.ep_rungs()
    chosen = {}
    for r in rungs:
        for capacity, count in r.chosen.items():
            chosen[capacity] = chosen.get(capacity, 0) + count
    print(f"[GRAPHS] size-class path at EP 1: captured (segments, breaks) per size {eng.graph_stats['captured']}; "
          f"{len(rungs)} rung sets, ladders {sorted({r.ladder for r in rungs})}, replays per capacity {chosen}; "
          f"{want.numel()} logits, {_differ(got, want)} differ from the trainer", flush=True)
    assert _differ(got, want) == 0
    assert all(v == (2, 1) for v in eng.graph_stats["captured"].values())            # one MoE layer: one break
    assert len(rungs) == len(SIZES) and sum(chosen.values()) == sum(eng.graph_stats["replayed"].values())
    assert all(r.ladder == (r.ladder[-1],) and set(r.chains) == set(r.ladder) for r in rungs)
    # every exchange graph of the rank is captured into ONE pool, which is not a step chain's; on one
    # rank an exchange graph is one segment, so no tensor of a capture may outlive it (I2, measured)
    pools = {id(r.pool): r.pool for r in rungs}
    (pool,) = pools.values()
    assert pool.graphs() >= len(SIZES) and all(c.pool() == pool.handle() for r in rungs for c in r.chains.values())
    assert all(chain.pool() != pool.handle() for chain, _, _ in eng._captured.values())
    assert all(rec["segments"] == 1 for r in rungs for rec in r.records.values()) and pool.leaked() == [], pool.leaked()
    print(f"[GRAPHS] exchange pool {pool.name!r}: {pool.graphs()} graphs, {pool.pool_bytes()} reserved bytes, exact "
          f"(per graph, capture order: added {[rec['pool_delta'] for rec in pool.records]}, still allocated after the "
          f"capture {[rec['pool_live'] for rec in pool.records]})", flush=True)
    # the pool, exact, after every capture size against the fitted model + its residual (one rank:
    # EP degree 1, the full capacity alone, every expert and the shared one local)
    from isoexec.models.glm5_3_flash.preflight import pool_growth_report

    report = pool_growth_report({pool.name: pool.records}, ep=1, local_experts=geom.n_routed_experts + 1, moe_layers=1,
                                size_of={size: size for size in SIZES})
    print("\n".join(report["lines"]), flush=True)
    assert report["ok"], report["failures"]
