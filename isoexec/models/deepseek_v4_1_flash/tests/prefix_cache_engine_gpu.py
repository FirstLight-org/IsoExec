"""DeepSeek V4.1 prefix caching under the vLLM engine loop: a request served from cached blocks equals the same
request recomputed, bit for bit, at every generated position.

Every case builds the real engine twice, each in its own process (vLLM 0.33 Model Runner V2 through
``register_native``; chunked prefill, CUDA graphs): once with prefix caching on, once with it off (the miss
reference). Both run the same waves of requests, each request sampled at temperature 1 with its own seed and
``logprobs=1``; every request's sampled token ids and raw FP32 logprob bits must be equal. The waves
(``waves``) cover:

* the same prompt again (two samples of one prompt), in a later wave and in the same batch;
* a shared prefix ending exactly on a 32-token window block, on a 128-token cache block and inside a block, at even
  and odd lengths (on / off a ratio-2 compression-group boundary), followed by different continuations, in a later
  wave and in the same batch;
* prompts shorter than a block and prompts of the recorded SkyRL slice's shape (101..186 tokens, two samples);
* multi-turn: a later request whose prompt is an earlier prompt + its generated response + new tokens, three turns;
* generation across cache-block boundaries and past the sliding window (up to 140 generated tokens);
* an explicit ``reset_prefix_cache`` (eviction of everything) followed by re-prefill and new hits; the ``evict``
  case runs a small block pool so that vLLM evicts cached blocks under memory pressure before prompts return.

The cases: ``recorded`` (FULL_AND_PIECEWISE graphs, 256-token step budget: the recorded SkyRL launch's engine
settings: prompts prefill in chunks and hits resume mid-prompt), ``whole`` (2048-token budget: requests of one batch
share blocks written in the same step), ``eager`` (no graphs), ``evict``.

Each case also checks the hits themselves (``expected_hit``): a request that arrives after the wave that cached its
prefix is served exactly the tokens the block hashes allow (token prefix AND decoder segment start equal,
``engine_ced.segment_block_key``), and at least one request per kind really hit. ``negative`` shows the check has
power: with the segment key switched off (vLLM's plain token hashes) the same waves differ from the miss reference.

Trainer equality (hit == miss == the trainer's full-sequence forward) is the trainer scoring gate's: with
``ISOEXEC_TEST_V41_ROLLOUT_DIR`` set, each run's rows (final prompt, sampled ids, logprob bits per request) are
kept there for the Megatron trainer to score (each request a single turn: ``Turn(len(prompt), len(prompt) +
len(ids))``).

Point ``ISOEXEC_TEST_V41_MODEL_PATH`` at a DeepSeek V4.1 checkpoint that fits one GPU (a reduced-depth debug
checkpoint). Run under pytest (the whole file is one process and nine engine starts, each in a child process, about
half an hour on one B200; ``-k recorded`` is the two-start core), or
``python -m isoexec.models.deepseek_v4_1_flash.tests.prefix_cache_engine_gpu [case ...]``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import pytest
import torch

MODEL = os.environ.get("ISOEXEC_TEST_V41_MODEL_PATH", "")
PACKAGE = "isoexec.models.deepseek_v4_1_flash"
BLOCK, HASH_BLOCK, WINDOW = 128, 32, 128

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU"),
    pytest.mark.skipif(not (Path(MODEL) / "config.json").is_file(),
                       reason="set ISOEXEC_TEST_V41_MODEL_PATH to a DeepSeek V4.1 checkpoint"),
]

CASES = {
    "recorded": {"mode": "FULL_AND_PIECEWISE", "chunk": 256},
    "whole": {"mode": "FULL_AND_PIECEWISE", "chunk": 2048},
    "eager": {"mode": "NONE", "chunk": 256},
    # a block pool of ~6,000 tokens: the sixteen 900-token fillers push the first prompt's blocks out
    "evict": {"mode": "FULL_AND_PIECEWISE", "chunk": 256, "waves": "evict", "kv_bytes": 18 << 20},
}


def _material(vocab: int) -> dict:
    g = torch.Generator().manual_seed(11)
    return {k: torch.randint(10, vocab - 10, (1600,), generator=g).tolist() for k in "XYZUVQRF"}


def _req(rid, prompt, max_tokens=40):
    return {"request_id": rid, "prompt": list(prompt), "max_tokens": max_tokens}


def waves(vocab: int, name: str = "main") -> list:
    """The request waves (one ``generate`` call each). ``{"after": id, "extra": tokens}`` builds a next turn from
    request ``id``'s prompt and generated tokens; a leading ``"reset"`` resets the prefix cache first."""
    X, Y, Z, U, V, Q, R, F = (_material(vocab)[k] for k in "XYZUVQRF")
    if name == "evict":
        fill = [[_req(f"fill{w}-{i}", (F + Q + R + V)[400 * (4 * w + i):400 * (4 * w + i) + 900], 16) for i in range(4)]
                for w in range(4)]
        return [[_req("l1000", Y[:1000])], [_req("l1000-hit", Y[:1000])], *fill,
                [_req("l1000-after", Y[:1000]), _req("l1037-after", Y[:1000] + U[400:437])],
                [_req("l1000-again", Y[:1000])]]
    w1 = [_req("a300", X[:300]), _req("l1000", Y[:1000], 140), _req("e384", Z[:384])]
    w2 = [_req("a300-same", X[:300], 140), _req("a320", X[:300] + U[:20]), _req("a256x", X[:256] + U[100:150]),
          _req("a250x", X[:250] + U[200:260]), _req("a288x", X[:288] + U[300:351]), _req("a200", X[:200]),
          _req("l1000-same", Y[:1000]), _req("l1037", Y[:1000] + U[400:437], 140), _req("l900x", Y[:900] + U[500:563]),
          _req("l961", Y[:961]), _req("l961x", Y[:961] + U[540:573]), _req("e384-same", Z[:384], 140),
          _req("e385", Z[:384] + U[600:601]), _req("e512", Z[:384] + U[600:728])]
    w3 = [_req("m1", V[:700] + U[700:740]), _req("m2", V[:700] + U[800:877]), _req("m1-same", V[:700] + U[700:740], 140),
          _req("m4", V[:700])]
    for n, a in ((150, 0), (186, 200), (120, 400), (129, 600), (257, 800)):      # two samples of one prompt
        w3 += [_req(f"p{n}-s0", Q[a:a + n], 64), _req(f"p{n}-s1", Q[a:a + n], 64)]
    w4 = [_req("t1", R[:400], 48), _req("s1", R[600:750], 40), _req("k1", R[800:1500], 100)]
    w5 = [{"request_id": "t2", "after": "t1", "extra": U[900:960], "max_tokens": 48},
          {"request_id": "s2", "after": "s1", "extra": U[1000:1030], "max_tokens": 40},
          {"request_id": "k2", "after": "k1", "extra": U[1040:1100], "max_tokens": 100}]
    w6 = [{"request_id": "t3", "after": "t2", "extra": U[1100:1140], "max_tokens": 140},
          {"request_id": "k3", "after": "k2", "extra": U[1150:1151], "max_tokens": 40}]
    w7 = ["reset", _req("a300-cold", X[:300]), _req("l1000-cold", Y[:1000])]
    w8 = [_req("a300-rehit", X[:300]), _req("l1000-rehit", Y[:1000], 140), _req("l1037-rehit", Y[:1000] + U[400:437])]
    return [w1, w2, w3, w4, w5, w6, w7, w8]


def _bits(x: float) -> int:
    return int(torch.tensor(x, dtype=torch.float32).view(torch.int32))


def run_waves(llm, all_waves: list, *, prefix: bool) -> list[dict]:
    """Run the waves on ``llm``; one row per request: final prompt, sampled ids, logprob bits, cached tokens."""
    from vllm import SamplingParams

    done, rows = {}, []
    for w, wave in enumerate(all_waves):
        if wave and wave[0] == "reset":
            if prefix:
                llm.reset_prefix_cache()
            wave = wave[1:]
        sel = []
        for r in wave:
            if "after" in r:
                prev = done[r["after"]]
                r = _req(r["request_id"], prev["prompt"] + prev["ids"] + r["extra"], r["max_tokens"])
            sel.append(r)
        params = [SamplingParams(temperature=1.0, top_p=1.0, seed=zlib.crc32(r["request_id"].encode()) % 1000003,
                                 max_tokens=r["max_tokens"], ignore_eos=True, logprobs=1) for r in sel]
        outs = llm.generate([{"prompt_token_ids": r["prompt"]} for r in sel], params, use_tqdm=False)
        for r, o in zip(sel, outs, strict=True):
            c = o.outputs[0]
            ids = list(c.token_ids)
            assert len(ids) == r["max_tokens"] and c.logprobs is not None, f"{r['request_id']}: incomplete"
            row = {"request_id": r["request_id"], "wave": w, "reset": bool(all_waves[w] and all_waves[w][0] == "reset"),
                   "prompt": r["prompt"], "ids": ids, "lp": [_bits(d[t].logprob) for t, d in zip(ids, c.logprobs)],
                   "cached": int(o.num_cached_tokens or 0)}
            done[r["request_id"]] = row
            rows.append(row)
    return rows


def _build(case: dict):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="1", VLLM_WORKER_MULTIPROC_METHOD="spawn")
    os.environ.setdefault("ISOEXEC_V41_PIECEWISE_BREAKS", "core")
    if case.get("nokey"):
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"       # the engine core in this process (see _generate)
    from isoexec.compiler.source import ModelSource
    from isoexec.runtimes.trainer_installs import apply_trainer_env
    from isoexec.runtimes.vllm.registration import register_native

    apply_trainer_env(MODEL)
    from vllm import LLM

    raw = json.loads(Path(MODEL, "config.json").read_text())
    subset = Path(MODEL, "isoexec_subset.json")
    if "isoexec_subset" not in raw and subset.exists():
        raw["isoexec_subset"] = {"layer_sources": json.loads(subset.read_text())["layer_sources"]}
    kw = dict(tensor_parallel_size=1, enable_expert_parallel=False, enable_chunked_prefill=True, max_model_len=2048,
              max_num_seqs=128, max_num_batched_tokens=case["chunk"], gpu_memory_utilization=0.05,
              kv_cache_memory_bytes=case.get("kv_bytes", 2 << 30), seed=0, enable_prefix_caching=bool(case["prefix"]))
    kw = register_native(ModelSource(PACKAGE), raw, checkpoint=MODEL, cudagraph_mode=case["mode"], engine_kwargs=kw)
    assert kw["enable_prefix_caching"] is bool(case["prefix"]), "register_native changed the prefix-caching choice"
    llm = LLM(**kw)
    assert bool(llm.llm_engine.vllm_config.cache_config.enable_prefix_caching) == bool(case["prefix"])
    return llm


def _generate(case: dict) -> dict:
    llm = _build(case)
    if case.get("nokey"):
        from isoexec.runtimes.vllm import prefix_keys
        assert prefix_keys.PROVIDER["key"] is not None, "the engine core is not in this process"
        prefix_keys.PROVIDER["key"] = None                       # vLLM's plain token-keyed hits (negative control)
    vocab = llm.get_tokenizer().vocab_size
    rows = run_waves(llm, waves(vocab, case.get("waves", "main")), prefix=bool(case["prefix"]))
    return {"rows": rows}


def _child(case: dict, out: Path) -> None:
    out.write_text(json.dumps(_generate(case)))


_RESULTS: dict = {}


def _run(case: dict) -> dict:
    """One engine per process: a case's engine never shares a process with another's. A run is made once per
    pytest process (the negative control reuses the ``recorded`` miss reference)."""
    key = (case.get("waves", "main"), case["mode"], case["chunk"], case.get("kv_bytes"), bool(case["prefix"]),
           bool(case.get("nokey")))
    if key not in _RESULTS:
        _RESULTS[key] = _run_engine(case)
    return _RESULTS[key]


def _run_engine(case: dict) -> dict:
    keep = os.environ.get("ISOEXEC_TEST_V41_ROLLOUT_DIR")
    with tempfile.TemporaryDirectory() as tmp:
        tag = "nokey" if case.get("nokey") else ("on" if case["prefix"] else "off")
        out = Path(keep or tmp) / f"rollout-{case['name']}-{tag}.json"
        code = ("import json, sys; from pathlib import Path; "
                f"from {__name__ if __name__ != '__main__' else PACKAGE + '.tests.prefix_cache_engine_gpu'} import _child; "
                "_child(json.loads(sys.argv[1]), Path(sys.argv[2]))")
        subprocess.run([sys.executable, "-c", code, json.dumps(case), str(out)], check=True)
        return json.loads(out.read_text())


# ------------------------------------------------------------------------------------------ what a hit may be
def _chain(tokens: list[int], prompt_len: int) -> list:
    """The block-hash chain of a request as the engine core builds it: 32-token blocks, the decoder segment start
    in every block that ends above it (``engine_ced.segment_block_key``)."""
    from isoexec.models.deepseek_v4_1_flash.config import BOUNDED_REPLAY
    from isoexec.models.deepseek_v4_1_flash.engine_ced import segment_block_key
    out, parent = [], None
    for end in range(HASH_BLOCK, len(tokens) + 1, HASH_BLOCK):
        key = segment_block_key(prompt_len, end, window=WINDOW, mode=BOUNDED_REPLAY)
        parent = hash((parent, tuple(tokens[end - HASH_BLOCK:end]), key))
        out.append(parent)
    return out


def expected_hit(row: dict, earlier: list[dict]) -> int:
    """Tokens a request is served from the blocks ``earlier`` requests (prompt + generated tokens) left: the longest
    chain match over them, floored to a cache block, leaving at least one token to compute."""
    mine = _chain(row["prompt"], len(row["prompt"]))
    best = 0
    for other in earlier:
        theirs = _chain(other["prompt"] + other["ids"], len(other["prompt"]))
        n = 0
        while n < min(len(mine), len(theirs)) and mine[n] == theirs[n]:
            n += 1
        best = max(best, n * HASH_BLOCK)
    return min(best, len(row["prompt"]) - 1) // BLOCK * BLOCK


def check_hits(rows: list[dict]) -> dict:
    """Every request's cached tokens against the block-hash rule; returns ``{request id: cached}``."""
    resets = sorted({r["wave"] for r in rows if r["reset"]})

    def epoch(wave):                       # a reset drops every block cached before it
        return sum(wave >= x for x in resets)

    for row in rows:
        earlier = [r for r in rows if epoch(r["wave"]) == epoch(row["wave"]) and r["wave"] < row["wave"]]
        same = [r for r in rows if r["wave"] == row["wave"] and r is not row]
        want = expected_hit(row, earlier)
        most = expected_hit(row, earlier + same)        # blocks a request of the same batch cached first
        assert want <= row["cached"] <= most, (row["request_id"], row["cached"], want, most)
        assert row["cached"] % BLOCK == 0
    return {r["request_id"]: r["cached"] for r in rows}


def compare(on: list[dict], off: list[dict]) -> tuple[int, int]:
    """``(positions compared, positions differing)`` over the generated tokens of every request."""
    total = differing = 0
    for a, b in zip(on, off, strict=True):
        assert a["request_id"] == b["request_id"]
        if a["prompt"] != b["prompt"]:                   # a later turn of a request that already differed
            total, differing = total + len(a["ids"]), differing + len(a["ids"])
            continue
        total += len(a["ids"])
        differing += sum(x != y or p != q for x, y, p, q in zip(a["ids"], b["ids"], a["lp"], b["lp"]))
    return total, differing


@pytest.mark.parametrize("name", ["recorded", "whole", "eager"])
def test_a_prefix_cache_hit_equals_a_miss(name):
    case = dict(CASES[name], name=name)
    on = _run(dict(case, prefix=True))["rows"]
    off = _run(dict(case, prefix=False))["rows"]
    assert all(r["cached"] == 0 for r in off)
    total, differing = compare(on, off)
    assert differing == 0 and total > 0, f"{differing} of {total} generated positions differ"
    cached = check_hits(on)
    # the hits the waves are built for
    assert cached["a300-same"] == 256 and cached["l1000-same"] == 896 and cached["e384-same"] == 256
    assert cached["a320"] == 128           # same 300 tokens, another segment start (192 vs 172): a partial hit
    assert cached["l1037"] == 768 and cached["l900x"] == 768 and cached["a200"] == 0
    assert cached["a300-cold"] == 0 and cached["l1000-cold"] == 0 and cached["a300-rehit"] == 256
    assert cached["p150-s1"] == 128 and cached["p186-s1"] == 128 and cached["p257-s1"] == 256      # same batch
    assert cached["p120-s1"] == 0 and cached["p129-s1"] == 128
    assert cached["t2"] > 0 and cached["k2"] > 0 and cached["k3"] > 0                                 # later turns
    assert sum(v > 0 for v in cached.values()) >= 20


def test_a_hit_after_eviction_equals_a_miss():
    case = dict(CASES["evict"], name="evict")
    on = _run(dict(case, prefix=True))["rows"]
    off = _run(dict(case, prefix=False))["rows"]
    total, differing = compare(on, off)
    assert differing == 0 and total > 0
    cached = {r["request_id"]: r["cached"] for r in on}
    assert cached["l1000-hit"] == 896              # cached before the pool filled
    assert cached["l1000-after"] < 896             # the fillers evicted (some of) its blocks: recomputed
    assert cached["l1000-again"] == 896            # and cached again by the re-prefill


def test_token_keyed_hits_differ_from_a_miss():
    """Negative control: without the segment key the same waves are served blocks of other decoder segments."""
    off = _run(dict(CASES["recorded"], name="recorded", prefix=False))["rows"]
    plain = _run(dict(CASES["recorded"], name="recorded", prefix=True, nokey=True))["rows"]
    total, differing = compare(plain, off)
    assert differing > 0


if __name__ == "__main__":
    for name in sys.argv[1:] or ["recorded"]:
        case = dict(CASES[name], name=name)
        on, off = _run(dict(case, prefix=True))["rows"], _run(dict(case, prefix=False))["rows"]
        total, differing = compare(on, off)
        print(name, "positions", total, "differing", differing, "cached", sum(r["cached"] for r in on))
