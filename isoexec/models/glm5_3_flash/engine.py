"""vLLM engine binding of the GLM-5.3-Flash layers: cache layers registered with vLLM, the per-step call and the private pools.

With automatic prefix caching, each layer registers a 64-token MLAAttentionSpec sized for its
local payload. vLLM groups their logical pages under one block table. A KDA layer aliases its
assigned vLLM storage directly. Sparse kernels alias the four cache tensors in a layer-compact layout.
Completed pages are immutable. A continuation transfers its preceding page's KDA state before the
next page's first token. Under PIECEWISE, embedding and final normalization are captured, while
decoder layers read the current request composition in eager breaks.

Without automatic prefix caching, vLLM owns the blocks. Every layer registers cache layers in vLLM's forward context, so vLLM sizes the pool,
allocates and frees block ids per request, builds block tables and per-step metadata, and preempts:

* ``{layer}.sparse.cache`` (sparse layers): ``MLAAttentionSpec`` of ``BLOCK_SIZE = 64`` tokens per block (the page of
  ``ops/attention/glm_kpool_sm100/engine``), one record per token of the bytes the layer keeps for it (latent record,
  indexer key, gate, a quarter of a pooled key). Every sparse layer has the same spec, so they share one block table.
* ``{layer}.kda.state`` (KDA layers): ``CircularBufferSpec``, one block per request for its lifetime, sized for the
  layer's engine records and convolution windows.

What this package owns: the bytes. The kernels address dense tensors (``block * 64 + offset`` rows; the pooled-key
tensor shares the key tensor's block table at a quarter of its rows per block), which vLLM's uniformly strided pool
cannot alias, so each layer keeps dense pools indexed by vLLM's block ids: ``PagedCache`` of ``num_blocks`` pages per
sparse layer and a ``KdaStatePool`` of ``num_blocks`` slots per KDA layer, allocated at the first step. vLLM's own
bytes for these layers are accounting only (``seams.STAND_INS["engine.private_pools"]``).

A step (``layer_step``): rows of any mix of prefill chunks and decode tokens; a request's rows are contiguous with
ascending positions (vLLM's packing). From the step's metadata: request of each row, tokens cached before the step
(``seq_lens - new``), block tables. A request at position 0 starts its state over.

CUDA graphs (``cudagraph_mode = FULL_DECODE_ONLY``, the recipe's mode): the metadata builders declare
``AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE`` under ``fp8_checkpoint``, which is all vLLM asks of a backend
before it captures FULL decode graphs (``vllm/config/compilation.py:resolve_cudagraph_mode_and_sizes`` reads the
minimum support over the attention groups, ``vllm/v1/worker/gpu/attn_utils.py``; where a layer's cache bytes live
is not part of the decision, so the private pools stay). vLLM then captures one graph per capture size for uniform
one-token batches and replays it with the batch padded to that size; prefill and mixed steps run eagerly. A captured
step (``Step.graph``) reads nothing on the host: its rows are one token of request ``row`` each, vLLM's persistent
buffers (``query_start_loc``, positions, block tables) are read by captured kernels, rows beyond the scheduled
requests are padding (their block-table rows are vLLM's null block 0: position 0 of the null page, KDA lane skipped,
attention output zero). At EP > 1 the step has one host break per MoE layer (the size class of the exchange), so the
graphs are ``graphs.Chain``s (``graphs.chains_for_vllm``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

BLOCK_SIZE = 64
#: ``ISOEXEC_GLM53_ENGINE_TRACE=1``: print the first steps' metadata (types, shapes) once per process.
TRACE = os.environ.get("ISOEXEC_GLM53_ENGINE_TRACE", "0") == "1"


def engine_settings() -> dict:
    """vLLM settings of this binding: 64-token blocks, chunked prefill, vLLM's own choice of attention backend."""
    return {"block_size": BLOCK_SIZE, "enable_chunked_prefill": True, "attention_backend": None}


def run(module, impl, args, kwargs=None):
    """``impl(*args, **kwargs)``; one eager break while a breakable PIECEWISE segment is recorded (every component
    reads the step's composition from the forward context)."""
    from isoexec.models.deepseek_v4_1_flash import piecewise

    return piecewise.run(module, impl, args, kwargs or {})


# ------------------------------------------------------------------------------------------ cache layers
_CLASSES: dict = {}


@dataclass
class StepMetadata:
    """What a step's layers read: vLLM's request boundaries, lengths and this cache group's block table."""
    query_start_loc: torch.Tensor      # int32 [requests + 1]
    seq_lens: torch.Tensor             # int32 [requests] tokens of each request after this step
    block_table: torch.Tensor          # int32 [requests, blocks per request]
    num_reqs: int
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    positions: torch.Tensor | None = None     # vLLM's positions of the step's tokens (None: not published)
    for_capture: bool = False                 # built for the warm-up or the capture of a FULL graph


def backends():
    """``(sparse, ring)`` metadata backends: no kernel of a backend runs (the layers' own batch-invariant kernels read
    the pools); the builder hands the step's boundaries and block table through."""
    if "backends" in _CLASSES:
        return _CLASSES["backends"]
    from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport, AttentionMetadataBuilder, MultipleOf

    class Builder(AttentionMetadataBuilder):
        # FULL graphs of uniform one-token decode batches under ``fp8_checkpoint`` (a captured step reads nothing on
        # the host). A mixed batch is not capturable (the KDA chunk program and the EP exchange of a prefill are
        # sized on the host): vLLM resolves FULL / FULL_AND_PIECEWISE down from this level. ``bf16_master`` groups
        # the MoE's rows per routed expert on the host: no graphs.
        _cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)

        @classmethod
        def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
            from . import config as gcfg

            settings = (getattr(vllm_config, "additional_config", None) or {}).get("isoexec", {})
            raw = settings.get("raw_model_config")
            geom = gcfg.geometry(raw) if raw else None
            if gcfg.deployment_from_env(geom).projection != "fp8_checkpoint" and (geom is None or geom.checkpoint_fp8):
                return AttentionCGSupport.NEVER
            return cls._cudagraph_support

        def build(self, common_prefix_len, common_attn_metadata, fast_build: bool = False):
            c = common_attn_metadata
            return StepMetadata(c.query_start_loc, c.seq_lens, c.block_table_tensor, c.num_reqs, c.num_actual_tokens,
                                c.max_query_len, c.max_seq_len, getattr(c, "positions", None))

        def build_for_cudagraph_capture(self, common_attn_metadata):
            md = self.build(0, common_attn_metadata)
            md.for_capture = True
            return md

    class _Backend(AttentionBackend):
        supported_dtypes = [torch.uint8, torch.float32, torch.bfloat16]
        supported_kv_cache_dtypes = []

        @staticmethod
        def get_impl_cls():
            raise RuntimeError("GLM-5.3-Flash cache layers run no attention kernel of a vLLM backend")

        @staticmethod
        def get_builder_cls():
            return Builder

        @classmethod
        def supports_batch_invariance(cls) -> bool:
            return True

    class GlmSparseCacheBackend(_Backend):
        @staticmethod
        def get_name() -> str:
            return "GLM53_SPARSE_CACHE"

        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return [BLOCK_SIZE]

    class GlmKdaStateBackend(_Backend):
        @staticmethod
        def get_name() -> str:
            return "GLM53_KDA_STATE"

        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return [MultipleOf(1)]

    _CLASSES["backends"] = (GlmSparseCacheBackend, GlmKdaStateBackend)
    return _CLASSES["backends"]


def cache_layer_classes():
    """``(SparseCacheLayer, KdaStateLayer)``: the vLLM cache-holding layers of this binding."""
    if "sparse" in _CLASSES:
        return _CLASSES["sparse"], _CLASSES["kda"]
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

    class _Layer(nn.Module, AttentionLayerBase):
        def __init__(self, prefix: str, cache_config, compilation_config) -> None:
            super().__init__()
            self.prefix = self.layer_name = prefix
            self.cache_config = cache_config
            self.kv_cache = torch.tensor([])
            context = compilation_config.static_forward_context
            if prefix in context:
                raise ValueError(f"Duplicate layer name: {prefix}")
            context[prefix] = self

        def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
            self.kv_cache = kv_cache

        def forward(self):
            raise RuntimeError("a GLM-5.3-Flash cache layer holds block accounting only")

    class SparseCacheLayer(_Layer):
        """Token-paged blocks of one sparse layer."""

        def __init__(self, prefix, record_bytes: int, cache_config, compilation_config) -> None:
            super().__init__(prefix, cache_config, compilation_config)
            self.record_bytes = record_bytes

        def get_kv_cache_spec(self, vllm_config):
            from vllm.v1.kv_cache_interface import MLAAttentionSpec

            return MLAAttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1,
                                    head_size=self.record_bytes, dtype=torch.uint8)

        def get_attn_backend(self):
            return backends()[0]

    class KdaStateLayer(_Layer):
        """One block per request: a KDA layer's records and convolution windows."""

        def __init__(self, prefix, state_bytes: int, record_bytes: int, cache_config, compilation_config) -> None:
            super().__init__(prefix, cache_config, compilation_config)
            # a whole number of the sparse layers' pages (vLLM's pool has one page size; the token-paged group is
            # served in whole pages of the largest group)
            page = cache_config.block_size * record_bytes
            self.record_bytes = record_bytes
            self.block_size = -(-state_bytes // page) * cache_config.block_size

        def get_kv_cache_spec(self, vllm_config):
            from vllm.v1.kv_cache_interface import CircularBufferSpec

            return CircularBufferSpec(block_size=self.block_size, num_kv_heads=1, head_size=self.record_bytes,
                                      head_size_v=0, dtype=torch.uint8)

        def get_attn_backend(self):
            return backends()[1]

    _CLASSES.update(sparse=SparseCacheLayer, kda=KdaStateLayer)
    return SparseCacheLayer, KdaStateLayer


@dataclass
class LayerState:
    layer: Any                      # the registered vLLM cache layer
    kda: bool
    max_len: int
    block_size: int
    pool: Any = None                # PagedCache | KdaStatePool, allocated at the first step
    extra: dict = field(default_factory=dict)


def record_bytes(geom, latent_cache: str) -> int:
    """Bytes a sparse layer keeps per token: the latent record, the indexer key and gate, a pooled key per pool."""
    from isoexec.ops.attention.glm_kpool_sm100 import absorbed as ab
    from isoexec.ops.attention.glm_kpool_sm100.spec import D_IDX, D_LAT, POOL

    latent = ab.FP8_BYTES if latent_cache == "fp8" else 2 * D_LAT
    return latent + 2 * 2 * D_IDX + 2 * D_IDX // POOL


def kda_state_bytes(geom, tp: int = 1) -> int:
    """Bytes of one request's KDA state on a rank that holds ``heads / tp`` heads."""
    from isoexec.ops.kda.glm_sm100 import engine as E

    (cd, ck), (hl, rec) = E.KdaStatePool.state_shapes(tp, geom.linear_num_heads, geom.linear_conv_kernel)
    return hl * rec + cd * ck * 2


def prefix_record_bytes(geom, latent_cache: str, tp: int, *, kda: bool) -> int:
    """Token stride of a sparse record or a 64-token KDA checkpoint on this rank."""
    if kda:
        return -(-kda_state_bytes(geom, tp) // BLOCK_SIZE)
    return record_bytes(geom, latent_cache)


def bind_layer_state(layer, vllm_config, layer_prefix: str) -> LayerState:
    """Register ``layer``'s cache layer under ``layer_prefix`` in vLLM's forward context."""
    from isoexec.ops.attention.glm_kpool_sm100.engine import PAGE

    cc = vllm_config.cache_config
    from . import config as gcfg

    native_mamba = gcfg.kda_state_cache(layer.geom, layer.deployment) == "mamba_align"
    if (not native_mamba and cc.block_size != BLOCK_SIZE) or BLOCK_SIZE != PAGE:
        raise ValueError(f"GLM-5.3-Flash engine caches need block_size {BLOCK_SIZE} (engine_settings), got {cc.block_size}")
    pc = vllm_config.parallel_config
    if any(getattr(pc, key, 1) != 1 for key in ("prefill_context_parallel_size", "decode_context_parallel_size")):
        raise ValueError("GLM-5.3-Flash layers read the whole request context: engine context parallelism is refused")
    if vllm_config.speculative_config is not None:
        raise ValueError("speculative decoding is not served by the GLM-5.3-Flash layers")
    sparse_cls, kda_cls = cache_layer_classes()
    comp = vllm_config.compilation_config
    paged = bool(getattr(cc, "enable_prefix_caching", False))
    planes = None
    if paged and not layer.is_kda:
        from isoexec.ops.attention.glm_kpool_sm100.engine import block_shapes

        shapes = block_shapes(layer.deployment.latent_cache == "fp8")
        planes = {name: sparse_cls(f"{layer_prefix}.sparse.{name}", rows * width * dtype.itemsize // BLOCK_SIZE, cc, comp)
                  for name, (rows, width, dtype) in shapes.items()}
        cache = planes["latent"]
    elif native_mamba:
        from isoexec.ops.kda.glm_sm100.vllm_cache import ScheduledKdaStateLayer

        tp = vllm_config.parallel_config.tensor_parallel_size
        cache = ScheduledKdaStateLayer(f"{layer_prefix}.kda.state", layer.geom.linear_num_heads // tp, comp)
    elif paged:
        tp = vllm_config.parallel_config.tensor_parallel_size
        width = prefix_record_bytes(layer.geom, layer.deployment.latent_cache, tp, kda=layer.is_kda)
        cache = sparse_cls(f"{layer_prefix}.{'kda.state' if layer.is_kda else 'sparse.cache'}", width, cc, comp)
    elif layer.is_kda:
        tp = 1 if layer.placement is None else layer.placement.tp.size
        cache = kda_cls(f"{layer_prefix}.kda.state", kda_state_bytes(layer.geom, tp),
                        record_bytes(layer.geom, layer.deployment.latent_cache), cc, comp)
    else:
        cache = sparse_cls(f"{layer_prefix}.sparse.cache", record_bytes(layer.geom, layer.deployment.latent_cache), cc, comp)
    if graphs_enabled(vllm_config):
        from . import graphs
        from .seams import ep1_capacity_path

        if layer.deployment.projection != "fp8_checkpoint" and layer.geom.checkpoint_fp8:
            raise ValueError(f"{layer_prefix}: projection {layer.deployment.projection!r} has host-side control flow "
                             f"in the MoE; serve it with cudagraph_mode NONE")
        graphs.guard_vllm_capture()            # no capture in a worker that has seen an out-of-memory
        placement = layer.placement
        if not layer.geom.checkpoint_fp8 or (placement is not None and placement.ep.size > 1) or ep1_capacity_path():
            # the size-class choice of the EP exchange is a host break of the captured step
            if not graphs.chains_for_vllm():
                raise ValueError(f"{layer_prefix}: decode graphs at EP > 1 need vLLM's Model Runner V2")
    return LayerState(cache, layer.is_kda, vllm_config.model_config.max_model_len, cc.block_size,
                      extra={"context": comp.static_forward_context, "paged": paged, "planes": planes, "native_mamba": native_mamba})


def graphs_enabled(vllm_config) -> bool:
    from vllm.config.compilation import CUDAGraphMode

    mode = getattr(vllm_config.compilation_config, "cudagraph_mode", None)
    return mode is not None and mode != CUDAGraphMode.NONE


def zero_layer_state(state) -> int:
    """Nothing to zero: a request's state is rebuilt from its position 0 (no page is read before it is written)."""
    return 0


# ------------------------------------------------------------------------------------------------ steps
class Step:
    """One forward's request structure, shared by every layer: built by the first layer from vLLM's metadata."""

    def __init__(self, metadata: dict, states: dict, positions: torch.Tensor) -> None:
        self.key = metadata
        #: per-step derived index tensors shared by the layers (``EngineCall.memo``)
        self.memo = {}
        sparse = next((s for s in states.values() if not s.kda), None)
        ring = next((s for s in states.values() if s.kda), None)
        dev = positions.device
        tokens = positions.shape[-1]
        if TRACE and not _TRACED:
            _TRACED.append(1)
            for name, md in metadata.items():
                fields = {k: (tuple(v.shape), str(v.dtype)) if isinstance(v, torch.Tensor) else v
                          for k, v in vars(md).items() if not k.startswith("_")}
                print(f"[GLM53-ENGINE] metadata {name}: {type(md).__name__} {fields}", flush=True)
            for name, s in states.items():
                kv = s.layer.kv_cache
                print(f"[GLM53-ENGINE] cache {s.layer.prefix}: {tuple(kv.shape)} {kv.dtype} strides {tuple(kv.stride())}",
                      flush=True)
        # During initial binding a KDA layer may precede registration of the
        # sparse LayerState; the native mixed-group metadata is already complete.
        md = next((entry for entry in metadata.values() if isinstance(entry, StepMetadata)),
                  metadata[(sparse or ring).layer.prefix])
        cu = md.query_start_loc.to(dev, torch.int32)
        self.requests = r = cu.numel() - 1
        self.cu = cu
        # inside an eager break the ``seq`` argument is the capture-time object: the live positions are the metadata's
        live = md.positions if md.positions is not None else positions
        capturing = positions.is_cuda and torch.cuda.is_current_stream_capturing()
        #: a decode step of a capture size (vLLM's warm-up, capture and replays of a FULL graph): no host read
        self.graph = bool(md.for_capture) or capturing
        self.valid = None
        if self.graph:
            if md.max_query_len != 1 or r != tokens:
                raise RuntimeError(f"GLM-5.3-Flash layers capture uniform one-token decode batches only (got {r} requests, "
                                   f"{tokens} rows, max query length {md.max_query_len})")
            # vLLM pads a replay to the capture size: query_start_loc[requests:] = the scheduled row count, the
            # padding rows' block-table rows are zero (its null block), their positions are stale
            self.rows = self.padded = tokens
            self.valid = torch.arange(tokens, dtype=torch.int32, device=dev) < cu[-1]
            self.pos = torch.where(self.valid, live.reshape(-1)[:tokens].to(dev, torch.int64), 0)
            self.req = torch.arange(r, device=dev)
            self.before = self.pos.to(torch.int32)
            self.has_prev = None
        else:
            n_new = cu[1:] - cu[:-1]
            rows = int(cu[-1])                   # the tokens vLLM scheduled (the rest of the row axis is padding)
            self.rows, self.padded = rows, tokens
            self.pos = live.reshape(-1)[:rows].to(dev, torch.int64)
            self.req = torch.repeat_interleave(torch.arange(r, device=dev), n_new.long())
            first = cu[:-1].long()
            # tokens of each request cached before this step: its first row's position
            self.before = self.pos.index_select(0, first).to(torch.int32)
            self.has_prev = self.before > 0
        self.slots_index = torch.arange(r, dtype=torch.int32, device=dev)
        self.block_table = None
        if sparse is not None:
            self.block_table = metadata[sparse.layer.prefix].block_table[:r].to(torch.int32).contiguous()
        self.kda_table = None
        self.page_rounds = None
        self.ring_block = None
        if ring is not None and not ring.extra.get("native_mamba"):
            self.kda_table = metadata[ring.layer.prefix].block_table[:r].to(torch.int32)
            self.ring_block = self.kda_table[:, 0].contiguous()


_TRACED: list = []
_CURRENT: dict = {"step": None}
_STATES: dict = {}       # id(static forward context) -> {prefix: LayerState}


def _step(state: LayerState, seq) -> Step | None:
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    metadata = get_forward_context().attn_metadata
    if metadata is None:
        return None
    if not isinstance(metadata, dict) or seq is None:
        raise RuntimeError("GLM-5.3-Flash layers need vLLM's per-layer attention metadata and the step positions")
    # Runner V2 removes every Mamba group from its profile-only dummy call
    # while keeping attention groups for tuning. Reuse the stateless warmup
    # for this layer, just as for a metadata-free profile before allocation.
    if state.kda and state.extra.get("native_mamba") and state.layer.prefix not in metadata:
        return None
    step = _CURRENT["step"]
    if step is None or step.key is not metadata:
        states = _STATES[id(state.extra["context"])]
        step = _CURRENT["step"] = Step(metadata, states, seq.positions)
    return step


#: vLLM's null block (``vllm.v1.attention.backends.utils.NULL_BLOCK_ID``): the block-table rows of padding requests.
NULL_BLOCK = 0
#: Evidence, per process: steps whose Python ran, by kind (a replay runs no Python: vLLM's census counts those,
#: ``[ISOEXEC-V2-CUDAGRAPH]``) and the capture sizes seen while capturing.
STEPS: dict = {"eager": 0, "graph_warmup": 0, "graph_capture": 0, "capture_sizes": set()}


def _pool(layer, state: LayerState, device):
    if state.kda and state.extra.get("native_mamba"):
        return state.layer.pool
    blocks = state.layer.kv_cache.shape[0]
    planes = state.extra.get("planes")
    cache_id = (blocks, *(page.kv_cache.data_ptr() for page in planes.values())) if planes else (blocks, state.layer.kv_cache.data_ptr())
    if state.pool is not None and state.extra.get("pool_id") != cache_id:
        state.pool = None                    # vLLM bound another cache (its profiling pool, then the real one)
    if state.pool is None:
        if not blocks:
            raise RuntimeError(f"{state.layer.prefix}: vLLM bound no cache blocks")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"{state.layer.prefix}: the pools are allocated by the eager warm-up, not in a capture")
        body = layer.body()
        if state.kda and state.extra.get("paged"):
            from .prefix import bind_pages
            state.pool = bind_pages(state.layer.kv_cache, body.attn.heads)
        elif planes:
            from isoexec.ops.attention.glm_kpool_sm100 import engine as sparse
            state.pool = sparse.bind(planes, fp8=body.attn.fp8, interleaved=state.extra.get("native_mamba", False))
            if state.pool is None:
                state.pool = body.attn.allocate(blocks, device)
        else:
            state.pool = body.attn.allocate(blocks, device)
        state.extra["pool_id"] = cache_id
    return state.pool


def layer_step(layer, x, seq):
    """The engine forward of one layer on the step's rows ``x [T, 4, hidden]``."""
    from .model import EngineCall

    state = layer.engine_state
    if state is None:
        raise RuntimeError(f"{layer.site}: engine state is not bound")
    _STATES.setdefault(id(state.extra["context"]), {})[state.layer.prefix] = state
    step = _step(state, seq)
    body = layer.body()
    if step is None:
        # vLLM's metadata-free profiling run: one sequence from position 0, no state kept
        from .runtime import packed_rows

        return body.forward_train(x, packed_rows(None, x.shape[0], x.device))
    pool = _pool(layer, state, x.device)
    rows = step.rows
    if layer.index == 0:
        kind = "eager" if not step.graph else "graph_capture" if torch.cuda.is_current_stream_capturing() else "graph_warmup"
        STEPS[kind] += 1
        if kind == "graph_capture":
            STEPS["capture_sizes"].add(rows)
            print(f"[GLM53-ENGINE] capturing the decode step of {rows} rows (FULL graph; "
                  f"{len(STEPS['capture_sizes'])} sizes so far)", flush=True)
    if layer.is_kda:
        call = EngineCall(req=step.req, pos=step.pos, cu=step.cu, slots=step.ring_block, has_prev=step.has_prev,
                          pool_from=None, block_tables=None,
                          native_mamba=step.key[state.layer.prefix] if state.extra.get("native_mamba") else None,
                          paged_step=step if state.extra.get("paged") and not state.extra.get("native_mamba") else None,
                          decode=step.graph,
                          null_slot=NULL_BLOCK if step.graph else -1, valid=step.valid)
    else:
        pool_from = step.memo.get(("pool_from", layer.geom.index_kpool))
        if pool_from is None:
            pool_from = step.memo[("pool_from", layer.geom.index_kpool)] = step.before // layer.geom.index_kpool
        call = EngineCall(req=step.req, pos=step.pos, cu=step.cu, slots=step.slots_index, has_prev=step.has_prev,
                          pool_from=pool_from, block_tables=step.block_table,
                          decode=step.graph, valid=step.valid, memo=step.memo)
    out = body.engine_step(x[:rows].contiguous() if rows != x.shape[0] else x, pool, call)
    if rows == x.shape[0]:
        return out
    padded = out.new_zeros(x.shape)
    padded[:rows] = out
    return padded


__all__ = ["BLOCK_SIZE", "LayerState", "NULL_BLOCK", "STEPS", "Step", "StepMetadata", "backends", "bind_layer_state",
           "cache_layer_classes", "engine_settings", "graphs_enabled", "kda_state_bytes", "layer_step", "record_bytes", "run",
           "zero_layer_state"]
