"""Model-declared prefix-cache keys: everything a cached block's bytes depend on is in its hash.

vLLM keys a cached block by the hash chain of its token prefix, so a request reuses a block exactly when its
tokens up to the block's end are the ones the block was computed from. That is sound when every record in the
block is a function of those tokens alone. A model package that owns its cache layers (``engine_settings()``)
and wants prefix caching declares what else its records depend on:

    ``engine_prefix_cache_key()`` on the model class -> ``key(prompt_len, block_start, block_end)``, returning a
    hashable tuple for the blocks whose records depend on more than the token prefix, else ``None``.

The key joins vLLM's own per-block extra keys (``kv_cache_utils.generate_block_hash_extra_keys``: LoRA, images,
cache salt), so it is part of the block's hash and of every later block's (the hashes chain). Two requests then
share a block only when their tokens AND the declared key agree up to that block: a hit is served only from
records that are a pure function of what the hash covers, and where the keys differ the chain ends there and
vLLM recomputes the rest (a partial hit). Nothing changes for a miss: the key only decides which blocks match.

A model that owns its cache layers and declares no key gets no prefix caching: ``register_native`` turns it off
(``prefix_caching_refusal``) and a scheduler started with it on anyway refuses to start.

Weights. A cached block is also a function of the weights it was computed with. A driver resets the prefix cache
at every weight update (SkyRL and verl do); independently of that, every weight-update RPC that passes the engine
core (``WEIGHT_UPDATE_RPCS``) advances an epoch that joins the hash of each request's first block from then on, so
no request hashed after an update can match a block computed before it.

Installed in every vLLM process by ``registration.register_plugin``; it acts in the engine core, where the
scheduler hashes requests.
"""
from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping
from typing import Any

#: Named refusal: the model owns its cache layers and has not declared what a cached block depends on.
PREFIX_CACHING_NOT_DECLARED = "ENGINE_PREFIX_CACHING_NOT_DECLARED"

#: The engine core's provider (set when its scheduler starts): ``key`` is the model's declared function or None;
#: ``blocks`` / ``keyed`` count the block hashes computed and those that carried a declared key.
PROVIDER: dict[str, Any] = {"key": None, "blocks": 0, "keyed": 0, "epoch": 0}

#: Worker RPCs that begin a weight update (vLLM's weight-transfer lifecycle; ``VllmModel.start_weight_update``).
WEIGHT_UPDATE_RPCS = frozenset({"start_weight_update", "start_draft_weight_update"})

#: Receipt of the engine core's prefix cache under a declared key (cumulative since the scheduler started):
#: prefills started (a request's first allocation; a preempted request's recompute counts again), how many of
#: them resumed from cached blocks, the tokens those hits served and the prompt tokens of all of them. Printed at
#: every ``Scheduler.reset_prefix_cache`` (a driver resets the cache at each weight update).
RECEIPT: dict[str, int] = {"prefills": 0, "hit_prefills": 0, "cached_tokens": 0, "prompt_tokens": 0, "resets": 0}

_installed = False


def model_prefix_cache_key(model: object) -> Callable[[int, int, int], tuple | None] | None:
    """The model's declared block key function, or None when it declares none."""
    declare = getattr(model, "engine_prefix_cache_key", None)
    if not callable(declare):
        return None
    key = declare()
    if key is not None and not callable(key):
        raise ValueError("engine_prefix_cache_key() must return a function (prompt_len, block_start, block_end) "
                         "-> tuple | None, or None")
    return key


def prefix_caching_refusal(model: object, declared: Mapping[str, Any]) -> str | None:
    """Why ``model`` cannot run with prefix caching (None: it can). A model without its own cache layers
    (``declared`` empty) is not this module's concern: its attention and state paths have their own gates."""
    if not declared or model_prefix_cache_key(model) is not None:
        return None
    return (f"{PREFIX_CACHING_NOT_DECLARED}: {type(model).__name__} owns its cache layers (engine_settings) and "
            "does not declare engine_prefix_cache_key(); a prefix-cache hit could reuse records that are not a "
            "function of the token prefix")


def block_key(request, start_token_idx: int, end_token_idx: int) -> tuple | None:
    """The declared key of one block of ``request`` (None: token-keyed as vLLM hashes it)."""
    key = PROVIDER["key"]
    if key is None:
        return None
    PROVIDER["blocks"] += 1
    if request.__dict__.get("_isoexec_session", False):
        # a streaming session's prompt grows after its blocks were hashed: its blocks are its own
        out = ("isoexec_session", str(request.request_id))
    else:
        out = key(int(request.num_prompt_tokens), int(start_token_idx), int(end_token_idx))
    if out is not None:
        PROVIDER["keyed"] += 1
    if start_token_idx == 0 and PROVIDER["epoch"]:
        # the weights the request's blocks are computed with (chained into every later block's hash)
        out = (*(out or ()), "isoexec_weights", PROVIDER["epoch"])
    return out


def note_engine_rpc(method) -> None:
    """Called for every ``EngineCore.collective_rpc``: a weight update begins a new epoch of block hashes."""
    if PROVIDER["key"] is not None and isinstance(method, str) and method in WEIGHT_UPDATE_RPCS:
        PROVIDER["epoch"] += 1


def receipt_line() -> str:
    return (" ".join(f"{k}={v}" for k, v in RECEIPT.items())
            + f" keyed_blocks={PROVIDER['keyed']} hashed_blocks={PROVIDER['blocks']} weight_epoch={PROVIDER['epoch']}")


def provider_for(vllm_config) -> Callable[[int, int, int], tuple | None] | None:
    """The key function of the model ``vllm_config`` serves; raises the named refusal for a model that owns its
    cache layers without declaring one. None for every other model (and for engines of other packages)."""
    from isoexec.checks import Refusal
    from isoexec.compiler.source import ModelSource

    from .registration import model_engine_settings

    settings = (getattr(vllm_config, "additional_config", None) or {}).get("isoexec") or {}
    source, raw = settings.get("model_source"), settings.get("raw_model_config")
    if source is None or not isinstance(raw, Mapping):
        return None
    model = ModelSource.from_dict(source).build_meta(raw)
    refusal = prefix_caching_refusal(model, model_engine_settings(model))
    if refusal is not None:
        raise Refusal(refusal)
    return model_prefix_cache_key(model)


def install_block_hash_keys() -> bool:
    """Wrap vLLM's block-hash extra keys and the scheduler's start (idempotent; inert for models that declare no
    key and for engines without prefix caching)."""
    global _installed
    if _installed:
        return True
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.sched.scheduler import Scheduler

    orig_keys = kv_cache_utils.generate_block_hash_extra_keys

    def generate_block_hash_extra_keys(request, start_token_idx, end_token_idx, start_mm_idx):
        keys, next_mm_idx = orig_keys(request, start_token_idx, end_token_idx, start_mm_idx)
        extra = block_key(request, start_token_idx, end_token_idx)
        if extra is not None:
            keys = (*(keys or ()), extra)
        return keys, next_mm_idx

    from vllm.v1.request import Request

    orig_request_init = Request.__init__
    resumable_at = list(inspect.signature(orig_request_init).parameters).index("resumable")

    def request_init(self, *args, **kw):
        # ``Request.__init__`` hashes the prompt's blocks before it stores ``resumable``: note it first
        self.__dict__["_isoexec_session"] = bool(kw["resumable"] if "resumable" in kw else
                                                 len(args) >= resumable_at and args[resumable_at - 1])
        orig_request_init(self, *args, **kw)

    from vllm.v1.core.kv_cache_manager import KVCacheManager

    orig_allocate = KVCacheManager.allocate_slots

    def allocate_slots(self, request, num_new_tokens, num_new_computed_tokens=0, *args, **kw):
        started = PROVIDER["key"] is not None and request.num_computed_tokens == 0
        blocks = orig_allocate(self, request, num_new_tokens, num_new_computed_tokens, *args, **kw)
        if started and blocks is not None:
            RECEIPT["prefills"] += 1
            RECEIPT["prompt_tokens"] += int(request.num_prompt_tokens)
            if num_new_computed_tokens > 0:
                RECEIPT["hit_prefills"] += 1
                RECEIPT["cached_tokens"] += int(num_new_computed_tokens)
        return blocks

    orig_reset = Scheduler.reset_prefix_cache

    def reset_prefix_cache(self, *args, **kw):
        ok = orig_reset(self, *args, **kw)
        if PROVIDER["key"] is not None:
            RECEIPT["resets"] += 1
            print(f"[ISOEXEC-VLLM] prefix cache receipt (reset ok={bool(ok)}): " + receipt_line(), flush=True)
        return ok

    orig_init = Scheduler.__init__

    def sched_init(self, *args, **kw):
        orig_init(self, *args, **kw)
        PROVIDER.update(key=None, blocks=0, keyed=0, epoch=0)
        RECEIPT.update(dict.fromkeys(RECEIPT, 0))
        if not self.cache_config.enable_prefix_caching:
            return
        key = provider_for(self.vllm_config)
        if key is not None and getattr(self, "connector", None) is not None:
            from isoexec.checks import Refusal
            raise Refusal("ENGINE_PREFIX_CACHING_KV_CONNECTOR: a KV connector loads prefixes by vLLM's token "
                          "hashes of another engine; the model's declared block keys cover this engine's "
                          "prefix cache only")
        PROVIDER["key"] = key
        if key is not None:
            print("[ISOEXEC-VLLM] prefix caching: the model's declared block key is part of every block hash",
                  flush=True)

    from vllm.v1.engine.core import EngineCore

    orig_rpc = EngineCore.collective_rpc

    @functools.wraps(orig_rpc)        # the engine core converts a utility call's arguments by the signature
    def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        note_engine_rpc(method)
        return orig_rpc(self, method, timeout, args, kwargs)

    EngineCore.collective_rpc = collective_rpc
    generate_block_hash_extra_keys._isoexec_orig = orig_keys
    kv_cache_utils.generate_block_hash_extra_keys = generate_block_hash_extra_keys
    Request.__init__ = request_init
    KVCacheManager.allocate_slots = allocate_slots
    Scheduler.reset_prefix_cache = reset_prefix_cache
    Scheduler.__init__ = sched_init
    _installed = True
    return True


__all__ = ["PREFIX_CACHING_NOT_DECLARED", "PROVIDER", "RECEIPT", "WEIGHT_UPDATE_RPCS", "block_key", "install_block_hash_keys",
           "model_prefix_cache_key", "note_engine_rpc", "prefix_caching_refusal", "provider_for", "receipt_line"]
