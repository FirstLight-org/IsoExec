"""Model-declared prefix-cache keys (``runtimes/vllm/prefix_keys``): the declared key is part of vLLM's block hash
chain and a model that owns its cache layers without declaring one is refused by name (``register_native``'s side:
``test_native_cpu``)."""
from types import SimpleNamespace

import pytest

from isoexec.checks import Refusal
from isoexec.compiler.source import ModelSource
from isoexec.runtimes.vllm import prefix_keys

DECLARED = {"enable_chunked_prefill": True, "attention_backend": None, "kv_cache_dtype": "fp8_ds_mla",
            "block_size": 128}


class Owning:
    """A model that owns its cache layers and declares no block key (GLM-5.3 today)."""

    def engine_settings(self):
        return dict(DECLARED)


class Keyed(Owning):
    def engine_prefix_cache_key(self):
        return lambda prompt_len, start, end: ("segment", max(prompt_len - 128, 0)) if end > prompt_len - 128 else None


def test_a_model_that_owns_its_caches_without_a_key_is_refused_by_name():
    assert prefix_keys.prefix_caching_refusal(object(), {}) is None          # no cache layers of its own
    assert prefix_keys.prefix_caching_refusal(Keyed(), DECLARED) is None
    refusal = prefix_keys.prefix_caching_refusal(Owning(), DECLARED)
    assert refusal.startswith(prefix_keys.PREFIX_CACHING_NOT_DECLARED) and "Owning" in refusal

    class Wrong(Owning):
        def engine_prefix_cache_key(self):
            return "segment"

    with pytest.raises(ValueError, match="must return a function"):
        prefix_keys.prefix_caching_refusal(Wrong(), DECLARED)


# ------------------------------------------------------------------------------ vLLM's own request block hasher
def _hashes(prompt, key, *, outputs=(), block=32, resumable=False, request_id="r", epoch=0):
    pytest.importorskip("vllm")
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    prefix_keys.install_block_hash_keys()
    init_none_hash(sha256)
    prefix_keys.PROVIDER.update(key=key, blocks=0, keyed=0, epoch=epoch)
    try:
        request = Request(request_id, list(prompt), SamplingParams(max_tokens=8), None,
                          block_hasher=get_request_block_hasher(block, sha256), resumable=resumable)
        for token in outputs:
            request.append_output_token_ids(token)
        stats = {k: prefix_keys.PROVIDER[k] for k in ("key", "blocks", "keyed")}
        return list(request.block_hashes), stats
    finally:
        prefix_keys.PROVIDER.update(key=None, epoch=0)


def _segment(prompt_len, start, end):
    s = max(prompt_len - 128, 0)
    return ("segment", s) if end > s else None


def test_the_declared_key_is_part_of_the_block_hash_chain():
    tokens = list(range(1000, 1400))
    plain, _ = _hashes(tokens[:300], None)
    assert len(plain) == 9
    # no declared key: vLLM's own hashes (a miss and every other model are untouched)
    import vllm.v1.core.kv_cache_utils as utils
    assert utils.generate_block_hash_extra_keys._isoexec_orig is not None
    again, stats = _hashes(tokens[:300], None)
    assert again == plain and stats["blocks"] == 0
    # the same prompt twice: every block matches (segment start 172 for both)
    a, stats = _hashes(tokens[:300], _segment)
    b, _ = _hashes(tokens[:300], _segment)
    assert a == b and stats == {"key": _segment, "blocks": 9, "keyed": 4}        # blocks ending above 172: 192..288
    assert a[:5] == plain[:5] and all(x != y for x, y in zip(a[5:], plain[5:]))
    # a longer prompt over the same 300 tokens (segment start 192): the chains agree exactly through the last block
    # ending at or below BOTH segment starts (160), so a hit ends there; nothing above it is shared
    c, _ = _hashes(tokens[:320], _segment)
    assert c[:5] == a[:5] and all(x != y for x, y in zip(c[5:], a[5:]))
    # generated tokens extend the chain under the request's own segment start
    d, _ = _hashes(tokens[:300], _segment, outputs=tokens[300:364])
    assert d[:9] == a and len(d) == 11
    # a next turn (prompt = that prompt + its response + more): shares the first turn's blocks below ITS segment
    # start only (172 -> 5 blocks), although the token prefix agrees for 11
    e, _ = _hashes(tokens[:400], _segment)
    assert e[:5] == d[:5] and all(x != y for x, y in zip(e[5:], d[5:]))


def test_a_streaming_session_shares_no_block():
    tokens = list(range(1000, 1300))
    a, _ = _hashes(tokens, _segment)
    s1, stats = _hashes(tokens, _segment, resumable=True, request_id="session-1")
    s2, _ = _hashes(tokens, _segment, resumable=True, request_id="session-2")
    assert stats["keyed"] == stats["blocks"] == 9
    assert all(x != y for x, y in zip(s1, a)) and all(x != y for x, y in zip(s1, s2))


def test_a_weight_update_starts_a_new_epoch_of_block_hashes(monkeypatch):
    tokens = list(range(1000, 1300))
    before, _ = _hashes(tokens, _segment)
    monkeypatch.setitem(prefix_keys.PROVIDER, "key", _segment)
    monkeypatch.setitem(prefix_keys.PROVIDER, "epoch", 0)
    for method in ("pc_info", lambda worker: None, "update_weights", "finish_weight_update"):
        prefix_keys.note_engine_rpc(method)
    assert prefix_keys.PROVIDER["epoch"] == 0
    prefix_keys.note_engine_rpc("start_weight_update")
    assert prefix_keys.PROVIDER["epoch"] == 1
    after, _ = _hashes(tokens, _segment, epoch=1)
    again, _ = _hashes(tokens, _segment, epoch=1)
    assert after == again and all(x != y for x, y in zip(after, before))      # no block of the old weights matches
    monkeypatch.setitem(prefix_keys.PROVIDER, "key", None)                    # a model without a key: nothing counted
    prefix_keys.note_engine_rpc("start_weight_update")
    assert prefix_keys.PROVIDER["epoch"] == 0


def test_the_scheduler_refuses_prefix_caching_for_an_undeclared_owner(monkeypatch):
    config = SimpleNamespace(additional_config={"isoexec": {"model_source": {"package": "p"}, "raw_model_config": {}}})
    monkeypatch.setattr(ModelSource, "build_meta", lambda self, raw: Owning())
    with pytest.raises(Refusal, match=prefix_keys.PREFIX_CACHING_NOT_DECLARED):
        prefix_keys.provider_for(config)
    monkeypatch.setattr(ModelSource, "build_meta", lambda self, raw: Keyed())
    assert prefix_keys.provider_for(config)(300, 160, 192) == ("segment", 172)
    monkeypatch.setattr(ModelSource, "build_meta", lambda self, raw: object())
    assert prefix_keys.provider_for(config) is None
    assert prefix_keys.provider_for(SimpleNamespace(additional_config=None)) is None
