"""Prefix caching of the CED program (CPU reference engine): which state a hit may reuse, and that a hit under
the segment key equals a miss and the trainer at every generated position.

The store below is vLLM's prefix cache in miniature: blocks of ``HASH`` tokens keyed by the hash chain of their
token prefix plus the model's declared key (``engine_ced.segment_block_key``, what
``DeepseekV41ForCausalLM.engine_prefix_cache_key`` gives ``runtimes/vllm/prefix_keys``), first writer wins, a hit
is the longest matching chain floored to ``ALIGN`` tokens and leaves at least one token to compute. A request that
hits starts from the blocks' records: every token-keyed state class of the hit prefix (encoder and boundary window
keys, compressed KV, index keys, AND the decoder layers' window records lying in those blocks, whatever request
wrote them), an empty compressor group and its own segment start.
"""
import json
import random

import pytest
import torch

from isoexec.models.deepseek_v4_1_flash import reference as R
from isoexec.models.deepseek_v4_1_flash.config import BOUNDED_REPLAY, FULL_DECODER
from isoexec.models.deepseek_v4_1_flash.engine_ced import SEGMENT_KEY, segment_block_key
from isoexec.models.deepseek_v4_1_flash.program import Turn

W, HASH, ALIGN = 8, 2, 8          # the released geometry in miniature: window 128, hash block 32, hit alignment 128


def test_segment_key_marks_exactly_the_blocks_that_hold_decoder_segment_rows():
    for prompt in (1, 127, 128, 129, 300, 1000):
        s = max(0, prompt - 128)
        for end in range(32, prompt + 257, 32):
            key = segment_block_key(prompt, end, window=128, mode=BOUNDED_REPLAY)
            assert key == ((SEGMENT_KEY, s) if end > s else None)
            assert segment_block_key(prompt, end, window=128, mode=FULL_DECODER) is None
    with pytest.raises(ValueError):
        segment_block_key(300, 32, window=128, mode="other")


def test_the_model_declares_the_segment_key():
    from isoexec.compiler.source import ModelSource
    from isoexec.models.deepseek_v4_1_flash.tests.test_deepseek_v4_1_flash_cpu import raw
    model = ModelSource("isoexec.models.deepseek_v4_1_flash").build_meta(raw("debug_config.json"))
    key = model.engine_prefix_cache_key()
    w = model.cfg.replay_window
    assert key(300, 128, 160) is None and key(300, 160, 192) == (SEGMENT_KEY, 300 - w)
    assert key(100, 0, 32) == (SEGMENT_KEY, 0)


# ------------------------------------------------------------------------------------------ the miniature cache
def _chain(tokens, prompt_len, keyed, mode):
    """Chained hashes of the full ``HASH``-token blocks of ``tokens`` (vLLM's request block hasher)."""
    out, parent = [], None
    for end in range(HASH, len(tokens) + 1, HASH):
        extra = segment_block_key(prompt_len, end, window=W, mode=mode) if keyed else None
        parent = hash((parent, tuple(tokens[end - HASH:end]), extra))
        out.append(parent)
    return out


class Store:
    """Blocks by hash: ``(state that wrote it, block index)``; first writer wins, as in vLLM."""

    def __init__(self, ref, mode, keyed=True):
        self.ref, self.mode, self.keyed, self.blocks = ref, mode, keyed, {}

    def put(self, st, prompt_len):
        for k, h in enumerate(_chain(st.ids, prompt_len, self.keyed, self.mode)):
            self.blocks.setdefault(h, (st, k))

    def hit(self, prompt):
        """``(hit length, request state resumed from the cached blocks)`` for a new request with ``prompt``."""
        ref, cfg = self.ref, self.ref.cfg
        engine = R.ReferenceEngine(ref, self.mode)
        st = engine.new_request(len(prompt))
        chain = _chain(prompt, len(prompt), self.keyed, self.mode)
        n = 0
        while n < len(chain) and chain[n] in self.blocks:
            n += 1
        h = min(n * HASH, len(prompt) - 1) // ALIGN * ALIGN
        st.ids = list(prompt[:h])
        for k in range(h // HASH):
            src, _ = self.blocks[chain[k]]
            a, z = k * HASH, (k + 1) * HASH
            for store, mine in ((src.window, st.window), (src.decoder_window, st.decoder_window)):
                for L, rows in store.items():
                    mine.setdefault(L, torch.zeros_like(rows))[a:z] = rows[a:z]
            for store, mine in ((src.main_kv, st.main_kv), (src.index_k, st.index_k)):
                for L, entries in store.items():
                    r = cfg.kind(L).ratio
                    mine.setdefault(L, []).extend(entries[a // r:z // r])
        return h, st, engine


def _run(engine, st, tokens, prompt_len, start, chunk):
    """Prefill ``tokens[start:prompt_len]`` in chunks, then teacher-forced decode: logits of every generated token."""
    out, a = None, start
    while a < prompt_len:
        n = min(chunk, prompt_len - a)
        out = engine.step(st, torch.tensor(tokens[a:a + n]))
        a += n
    logits = [out]
    for t in tokens[prompt_len:-1]:
        logits.append(engine.decode(st, t))
    return torch.stack(logits)


def _cold(ref, mode, tokens, prompt_len, chunk=5):
    engine = R.ReferenceEngine(ref, mode)
    st = engine.new_request(prompt_len)
    return _run(engine, st, tokens, prompt_len, 0, chunk), st


def _trainer(ref, mode, tokens, prompt_len):
    logits, *_ = R.trainer_logits(ref, [torch.tensor(tokens)], [[Turn(prompt_len, len(tokens))]], mode)
    return logits


def _tokens(rng, n):
    return [rng.randrange(64) for _ in range(n)]


def _conversation(rng):
    """Requests ``(tokens, prompt length)`` in arrival order: a base prompt, the same prompt again, prompts that share
    a prefix of it ending on / inside a block and on / off a compression-group boundary, and two more turns whose
    prompts are the earlier turn's prompt + its response + new tokens."""
    base = _tokens(rng, rng.choice([19, 24, 33, 40]))
    reqs = [(base + _tokens(rng, 6), len(base)), (base + _tokens(rng, 5), len(base))]
    for cut in (len(base), 16, 17, len(base) - 3, 8):
        prompt = base[:cut] + _tokens(rng, rng.choice([1, 2, 5, 9]))
        reqs.append((prompt + _tokens(rng, 4), len(prompt)))
    turn = reqs[0][0]
    for _ in range(2):
        prompt = turn + _tokens(rng, rng.choice([2, 7]))
        turn = prompt + _tokens(rng, 5)
        reqs.append((turn, len(prompt)))
    return reqs


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("mode", [BOUNDED_REPLAY, FULL_DECODER])
def test_a_hit_under_the_segment_key_equals_a_miss_and_the_trainer(seed, mode):
    ref = R.tiny(seed=seed, window=W)
    rng = random.Random(seed)
    store = Store(ref, mode)
    hits = 0
    for tokens, prompt_len in _conversation(rng):
        cold, _ = _cold(ref, mode, tokens, prompt_len)
        h, st, engine = store.hit(tokens[:prompt_len])
        got = _run(engine, st, tokens, prompt_len, h, chunk=rng.choice([3, 4, 64]))
        assert torch.equal(got, cold), (seed, prompt_len, h)
        assert torch.equal(got, _trainer(ref, mode, tokens, prompt_len))
        store.put(st, prompt_len)
        hits += h > 0
    assert hits >= 3            # the repeated prompt and the later turns really resume from cached blocks


def test_token_keyed_hits_reuse_decoder_windows_of_another_segment():
    """The hazard the key removes: with vLLM's plain token hashes a request whose prompt extends a cached one by a
    few tokens resumes above its own segment start and reads decoder window records another request wrote under
    another segment start (or never wrote)."""
    ref = R.tiny(seed=0, window=W)
    rng = random.Random(1)
    base = _tokens(rng, 20)
    first = base + _tokens(rng, 6)
    tokens = base + _tokens(rng, 2) + _tokens(rng, 6)          # prompt 22: segment start 14, the cached one's is 12
    differs = {}
    for keyed in (False, True):
        store = Store(ref, BOUNDED_REPLAY, keyed=keyed)
        _, st0 = _cold(ref, BOUNDED_REPLAY, first, 20)
        store.put(st0, 20)
        h, st, engine = store.hit(tokens[:22])
        cold, _ = _cold(ref, BOUNDED_REPLAY, tokens, 22)
        differs[keyed] = (h, not torch.equal(_run(engine, st, tokens, 22, h, 64), cold))
    assert differs[False] == (16, True)       # resumes at 16 > 14 on records clamped at 12: other bits
    assert differs[True] == (8, False)        # the key ends the chain at the first block above 12: an exact partial hit


def test_only_the_decoder_windows_depend_on_the_prompt_length():
    """Every other token-keyed state class is a function of the token prefix: two requests with the same first 20
    tokens and different prompt lengths write the same encoder / boundary window keys, compressed KV and index
    keys for them, in any chunking; their decoder window records differ from the later segment start on."""
    ref = R.tiny(seed=2, window=W)
    rng = random.Random(3)
    base = _tokens(rng, 30)
    _, a = _cold(ref, BOUNDED_REPLAY, base[:20] + _tokens(rng, 3), 20, chunk=64)
    _, b = _cold(ref, BOUNDED_REPLAY, base + _tokens(rng, 3), 30, chunk=7)
    for L in a.window:
        assert torch.equal(a.window[L][:20], b.window[L][:20])
    for store_a, store_b in ((a.main_kv, b.main_kv), (a.index_k, b.index_k)):
        for L in store_a:
            n = 20 // ref.cfg.kind(L).ratio
            assert torch.equal(torch.stack(store_a[L][:n]), torch.stack(store_b[L][:n]))
    assert a.segment_start == 12 and b.segment_start == 22
    for L in a.decoder_window:               # b never wrote [12, 20): its decoder starts at 22
        assert a.decoder_window[L][12:20].abs().sum() > 0 and b.decoder_window[L][:22].abs().sum() == 0
    # the same prefix under two segment starts that both cover a position: the layer right after the boundary
    # still writes the same keys there (its input is the boundary layer's output, whose window is not clamped);
    # every later decoder layer's keys differ (their inputs passed a window clamped at another start)
    _, c = _cold(ref, BOUNDED_REPLAY, base[:24] + _tokens(rng, 3), 24)
    assert c.segment_start == 16
    first = min(a.decoder_window)
    assert first == ref.cfg.boundary + 1 and len(a.decoder_window) > 1
    for L in a.decoder_window:
        same = torch.equal(a.decoder_window[L][16:20], c.decoder_window[L][16:20])
        assert same == (L == first), L
    # and are equal under the same one (same prompt length, another continuation and chunking)
    _, d = _cold(ref, BOUNDED_REPLAY, base[:20] + _tokens(rng, 3), 20, chunk=3)
    for L in a.decoder_window:
        assert torch.equal(a.decoder_window[L][12:20], d.decoder_window[L][12:20])


# ------------------------------------------------------------------- vLLM's own KV cache manager (no device)
def _vllm_manager(tmp_path, monkeypatch, *, keyed=True, retention="model"):
    """vLLM 0.33's ``KVCacheManager`` over the rows' real cache groups (planned as the engine plans them), with the
    engine core's block hasher under the model's declared key; ``run(prompt, generated)`` plays one request's
    life (hit lookup, chunked prefill, decode, free) and returns the tokens served from cached blocks."""
    pytest.importorskip("vllm")
    from vllm.engine.arg_utils import EngineArgs
    from vllm.models.deepseek_v41 import attention
    from vllm.platforms import current_platform
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import (
        generate_scheduler_kv_cache_config,
        get_request_block_hasher,
        init_none_hash,
        resolve_kv_cache_block_sizes,
    )
    from vllm.v1.request import Request

    from isoexec.compiler.source import ModelSource
    from isoexec.models.deepseek_v4_1_flash.tests import test_engine_cache_cpu as cache_cpu
    from isoexec.runtimes.vllm import prefix_keys

    monkeypatch.setattr(attention, "_use_v41_mxfp8_kv_record", lambda: True)
    monkeypatch.setattr(type(current_platform), "is_device_capability_family", lambda self, *a, **k: True,
                        raising=False)
    raw = cache_cpu.raw("debug_config.json")
    (tmp_path / "config.json").write_text(json.dumps(raw))
    model = ModelSource("isoexec.models.deepseek_v4_1_flash").build_meta(raw)
    settings = model.engine_settings()
    if retention == "model":
        retention = settings["prefix_cache_retention_interval"]
    args = EngineArgs(model=str(tmp_path), dtype="bfloat16", kv_cache_dtype=settings["kv_cache_dtype"],
                      block_size=settings["block_size"], enable_chunked_prefill=True, max_model_len=8192,
                      max_num_seqs=64, max_num_batched_tokens=2048, enable_prefix_caching=True, enforce_eager=True,
                      skip_tokenizer_init=True, prefix_cache_retention_interval=retention)
    vllm_config = args.create_engine_config()
    config = generate_scheduler_kv_cache_config([cache_cpu.build(vllm_config, "debug_config.json", 400).config])
    assert config.prefix_cache_retention_interval == retention
    scheduler_block, hash_block = resolve_kv_cache_block_sizes(config, vllm_config)
    prefix_keys.install_block_hash_keys()
    init_none_hash(sha256)
    monkeypatch.setitem(prefix_keys.PROVIDER, "key", model.engine_prefix_cache_key() if keyed else None)
    monkeypatch.setitem(prefix_keys.PROVIDER, "epoch", 0)
    manager = KVCacheManager(config, 8192, scheduler_block, hash_block, enable_caching=True)
    hasher = get_request_block_hasher(hash_block, sha256)
    count = [0]

    def run(prompt, generated, chunk=256):
        count[0] += 1
        request = Request(f"r{count[0]}", list(prompt), SamplingParams(max_tokens=len(generated)), None,
                          block_hasher=hasher)
        blocks, hit, _ = manager.get_computed_blocks(request)
        first = True
        while first or request.num_computed_tokens < len(prompt):
            start = request.num_computed_tokens + (hit if first else 0)
            new = min(chunk, len(prompt) - start)
            assert manager.allocate_slots(request, new, num_new_computed_tokens=hit if first else 0,
                                          new_computed_blocks=blocks if first else None) is not None
            request.num_computed_tokens, first = start + new, False
        for i, token in enumerate(generated):
            request.append_output_token_ids(token)
            if i < len(generated) - 1:
                assert manager.allocate_slots(request, 1) is not None
                request.num_computed_tokens += 1
        manager.free(request)
        return hit

    return run, scheduler_block, hash_block


def _material(n=2000):
    g = torch.Generator().manual_seed(1)
    return (torch.randint(10, 1000, (n,), generator=g).tolist(), torch.randint(1000, 2000, (n,), generator=g).tolist(),
            torch.randint(2000, 3000, (n,), generator=g).tolist())


def test_vllm_serves_exactly_the_hits_the_segment_key_allows(tmp_path, monkeypatch):
    run, scheduler_block, hash_block = _vllm_manager(tmp_path, monkeypatch)
    # hits end on the scheduler block: a multiple of every compression ratio (no open group to resume)
    assert (scheduler_block, hash_block) == (128, 32)
    X, U, G = _material()
    assert run(X[:300], G[:40]) == 0
    assert run(X[:300], G[40:80]) == 256              # the same prompt again (segment start 172 for both)
    assert run(X[:300] + U[:20], G[:40]) == 128       # 300 shared tokens, segment start 192: below 172 only
    assert run(X[:256] + U[100:150], G[:40]) == 128   # shared prefix ends on a block boundary (start 178)
    assert run(X[:250] + U[200:260], G[:40]) == 128   # ... inside a block
    assert run(X[:200], G[:40]) == 0                  # a shorter prompt (start 72): nothing below it is a whole block
    assert run(X[:129], G[:40]) == 0 and run(X[:129], G[40:80]) == 128    # start 1: every block keyed, equal keys
    assert run(X[:120], G[:40]) == 0 and run(X[:120], G[40:80]) == 0      # shorter than a block
    assert run(X[400:1400], G[:40]) == 0
    assert run(X[400:1400], G[40:80]) == 896
    assert run(X[400:1400] + U[400:437], G[:40]) == 768       # starts 872 / 909
    # three turns: each prompt is the previous prompt + its response + new tokens
    t1, g1 = X[1400:1800], G[100:148]
    assert run(t1, g1) == 0
    t2, g2 = t1 + g1 + U[900:960], G[200:248]
    assert run(t2, g2) == 256                         # the first turn's blocks below its segment start 272
    assert run(t2 + g2 + U[1100:1140], G[300:340]) == 256      # below the second turn's start 380: 352 -> 256


def test_vllm_default_retention_keeps_no_window_below_a_segment_start(tmp_path, monkeypatch):
    """Why the model declares ``prefix_cache_retention_interval``: with vLLM's default (0) the sliding-window group
    keeps only the tail a resend of the same prompt resumes at, so the partial hits below a segment start find
    no window blocks. Never wrong, only fewer hits."""
    run, _, _ = _vllm_manager(tmp_path, monkeypatch, retention=0)
    X, U, G = _material()
    assert run(X[:300], G[:40]) == 0 and run(X[:300], G[40:80]) == 256
    assert run(X[:300] + U[:20], G[:40]) == 0


def test_vllm_token_keyed_hits_resume_above_the_segment_start(tmp_path, monkeypatch):
    """Without the key vLLM serves the extended prompt 256 tokens: above its segment start 192, from blocks whose
    decoder window records were written under segment start 172."""
    run, _, _ = _vllm_manager(tmp_path, monkeypatch, keyed=False)
    X, U, G = _material()
    assert run(X[:300], G[:40]) == 0
    assert run(X[:300] + U[:20], G[:40]) == 256


def test_a_request_resumed_inside_a_cache_block_is_refused():
    """The worker's own check of every request's first step: resuming from cached blocks is admitted only on a
    whole cache block (no open compression group to restore); a request that starts at 0 is not a resume."""
    pytest.importorskip("vllm")
    import numpy as np

    from isoexec.models.deepseek_v4_1_flash.engine_state import model_state_class
    cls = model_state_class()
    state = cls.__new__(cls)
    state._fresh = np.zeros(8, dtype=bool)
    state.resumed = {"requests": 0, "tokens": 0}

    def step(indices, computed):
        from types import SimpleNamespace
        state._check_resumed(SimpleNamespace(num_reqs=len(indices), idx_mapping_np=np.array(indices),
                                             num_computed_tokens_np=np.array(computed)))

    state._fresh[[1, 3, 5]] = True
    step([3, 1, 0], [256, 0, 77])                 # 3 resumes at 256, 1 starts cold, 0 is an older request mid-prefill
    assert state.resumed == {"requests": 1, "tokens": 256} and not state._fresh[[1, 3]].any()
    step([3, 1], [300, 44])                       # later chunks of the same requests: not first steps
    with pytest.raises(RuntimeError, match="not on a 128-token block"):
        step([5], [160])
