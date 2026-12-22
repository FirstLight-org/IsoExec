"""The op-table face of gqa_sm90: implementation identities and the two host cores.

``trainer_core`` is what ``attention.core.gqa`` resolves to on the trainer (packed THD rows, FA3
forward and backward). ``paged_core`` is the engine's call over its paged KV cache; the vLLM
adapter (runtimes/vllm/bindings.py) supplies the cache views and metadata. ``install`` builds and
loads the library once per process and returns the receipt the trainer records.

Both cores run the schedule policy's segmentation (schedule.py: the S of rule 3 for their head dim, from H100's
specifications and the declared target batch; G = 1 without one). The engine core never allocates inside a call: it
passes a per-device fp32 workspace (``reserve_paged_workspace``, sized from the engine's limits when the
CUSTOM backend's metadata builder is created), so CUDA-graph capture (FULL_DECODE_ONLY, FULL, piecewise)
records fixed addresses. The kernel plans a paged call by the block table's capacity (columns x page size, the
engine's ``max_model_len``), not by the call's lengths; the reservation and each call's workspace check use
that same bound (``paged_segments``), and a capacity past the kernel's 255 segments per row is refused when the
workspace is reserved. A workspace is never freed once handed out, because a captured graph may still
read it; growing (eagerly, outside capture) retires the old one. One forward stream per device is assumed
(vLLM's dual-batch overlap would race on the shared workspace).
"""

from __future__ import annotations

from typing import Any

import torch

from isoexec.ops.attention.gqa_sm90 import schedule, spec
from isoexec.ops.attention.gqa_sm90.spec import PAGED_IMPL, TRAINER_IMPL

__all__ = ["PAGED_IMPL", "TRAINER_IMPL", "core_seg_tokens", "install", "paged_core", "paged_segments",
           "paged_workspace", "reserve_paged_workspace", "trainer_core", "trainer_core_qk"]

_WORKSPACE: dict[int, torch.Tensor] = {}
_RETIRED: list[torch.Tensor] = []  # never freed: a captured graph may hold their addresses


def _num_sm(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _workspace(device: torch.device, floats: int) -> torch.Tensor:
    index = device.index if device.index is not None else torch.cuda.current_device()
    ws = _WORKSPACE.get(index)
    if ws is not None and ws.numel() >= floats:
        return ws
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"gqa_sm90.paged_core: the engine workspace ({0 if ws is None else ws.numel()} floats) is smaller than "
            f"this captured call needs ({floats}); reserve it before capture (reserve_paged_workspace, called by "
            f"the CUSTOM backend's metadata builder from max_num_batched_tokens / max_num_seqs / max_model_len)")
    if ws is not None:
        _RETIRED.append(ws)
    ws = torch.empty(floats, dtype=torch.float32, device=torch.device("cuda", index))
    _WORKSPACE[index] = ws
    return ws


def paged_segments(capacity_keys: int, seg_tokens: int, *, where: str = "gqa_sm90.paged_core") -> int:
    """Segments the paged kernel plans a call for: ``ceil(capacity_keys / seg_tokens)``, where ``capacity_keys``
    is the block table's capacity (its columns times the page size), the bound the kernel itself uses
    (fa3/flash_api_stable.cpp: ``seqlen_k = max_num_pages_per_seq * page_size``). It is the one bound that holds
    for every replay of a captured graph, so the workspace is sized by it too, never by one call's
    ``max_seqlen_k``. More than ``spec.MAX_ROW_SEGMENTS`` is refused here, by name, before any kernel runs."""
    capacity_keys, seg_tokens = int(capacity_keys), int(seg_tokens)
    if capacity_keys < 0 or seg_tokens <= 0:
        raise ValueError(f"{where}: needs a non-negative KV capacity and a positive segment span "
                         f"(got {capacity_keys}, {seg_tokens})")
    segments = max(1, -(-capacity_keys // seg_tokens))
    if segments > spec.MAX_ROW_SEGMENTS:
        raise ValueError(
            f"{where}: a KV capacity of {capacity_keys} keys per sequence (the block table's columns x page size, "
            f"i.e. the engine's max_model_len) needs {segments} segments of {seg_tokens} keys, and the kernel "
            f"serves at most {spec.MAX_ROW_SEGMENTS} per row. The segment span is the schedule policy's S for the "
            f"declared target batch (ISOEXEC_TARGET_BATCH={spec.TARGET_BATCH}): serve at most "
            f"{spec.MAX_ROW_SEGMENTS * seg_tokens} keys per sequence, or declare a target batch with a longer span")
    return segments


def reserve_paged_workspace(*, device, max_tokens: int, max_seqs: int, num_heads: int, head_dim_v: int,
                            max_context: int | None = None, page_size: int | None = None) -> int:
    """Allocate (or keep) the engine core's workspace for calls of up to ``max_tokens`` query rows and
    ``max_seqs`` sequences, plus ``spec.PAGED_PARTIAL_FLOATS`` for split partials; return its size.

    ``max_context`` (the engine's ``max_model_len``) and ``page_size`` (its KV block size) give the block table's
    capacity, ``ceil(max_context / page_size) * page_size`` keys per sequence: the bound the kernel plans every
    call by (:func:`paged_segments`). The reservation is sized for it and refuses a capacity the kernel cannot
    serve, here, before the engine captures or serves anything. Without them the reservation covers the
    policy's G segments (rows of up to the declared longest context); a wider table then grows the workspace
    on its first call (refused inside a capture)."""
    device = torch.device(device)
    segments = None
    if max_context is not None:
        page = 1 if page_size is None else int(page_size)
        if int(max_context) <= 0 or page <= 0:
            raise ValueError(f"gqa_sm90.reserve_paged_workspace: max_context and page_size must be positive "
                             f"(got {max_context}, {page_size})")
        capacity = -(-int(max_context) // page) * page
        segments = max(paged_segments(capacity, schedule.seg_for(d), where="gqa_sm90.reserve_paged_workspace")
                       for d in spec.SEG_HEAD_DIMS)
    floats = paged_workspace_floats(max_tokens, num_heads, max_seqs, head_dim_v, _num_sm(device), segments=segments)
    return _workspace(device, floats).numel()


def paged_workspace_floats(total_q: int, num_heads: int, num_seqs: int, head_dim_v: int, num_sm: int, *,
                           segments: int | None = None) -> int:
    from isoexec.ops.attention.gqa_sm90.ops import workspace_floats

    # The fold scratch holds tree_slots(n) states per CTA (seg_merge.h) for the n segments the kernel plans the
    # call for (paged_segments: the block table's capacity). Never fewer than the policy's G (rows of up to the
    # declared longest context), which is also the size without a stated capacity.
    planned = max(schedule.schedule_for(d).G for d in spec.SEG_HEAD_DIMS)
    return workspace_floats(total_q, num_heads, num_seqs, head_dim_v, num_sm, partial_floats=spec.PAGED_PARTIAL_FLOATS,
                            segments=planned if segments is None else max(planned, int(segments)))


def paged_workspace(device) -> torch.Tensor | None:
    """The engine core's current workspace on ``device`` (None before the first reservation)."""
    device = torch.device(device)
    return _WORKSPACE.get(device.index if device.index is not None else torch.cuda.current_device())


def core_seg_tokens(head_dim: int = 256) -> int:
    """The KV segment span both cores hand the kernel: the schedule policy's S for this head dim (schedule.py).
    Without a target batch it is one segment of the declared longest context (every legal row is one FA3 pass)."""
    return schedule.seg_for(int(head_dim))


def trainer_core(q, k, v, cu_seqlens, max_seqlen: int, scale: float) -> torch.Tensor:
    """Packed causal self-attention over ``cu_seqlens``: ``q`` [T, Hq, D], ``k``/``v`` [T, Hk, D] -> [T, Hq, Dv]."""
    from isoexec.ops.attention.gqa_sm90.ops import varlen_attention

    cu = cu_seqlens.to(device=q.device, dtype=torch.int32)
    return varlen_attention(q.contiguous(), k.contiguous(), v.contiguous(), cu, cu, max_seqlen, max_seqlen, scale,
                            seg_tokens=core_seg_tokens(q.shape[-1]))


def trainer_core_qk(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q: int, max_seqlen_k: int,
                    scale: float) -> torch.Tensor:
    """:func:`trainer_core` with separate query/key boundaries (queries right-aligned to their keys):
    the context-parallel form, where a rank's first sequence carries a key prefix from lower ranks.
    Same kernel and segment split, so every query row has the bits it has in :func:`trainer_core`."""
    from isoexec.ops.attention.gqa_sm90.ops import varlen_attention

    cu_q = cu_seqlens_q.to(device=q.device, dtype=torch.int32)
    cu_k = cu_q if cu_seqlens_k is cu_seqlens_q else cu_seqlens_k.to(device=q.device, dtype=torch.int32)
    return varlen_attention(q.contiguous(), k.contiguous(), v.contiguous(), cu_q, cu_k, max_seqlen_q, max_seqlen_k,
                            scale, seg_tokens=core_seg_tokens(q.shape[-1]))


def paged_core(q, k_cache, v_cache, *, cu_seqlens_q, seqused_k, block_table, max_seqlen_q: int, max_seqlen_k: int,
               scale: float, out: torch.Tensor) -> None:
    """Write causal attention of ``q`` [T, Hq, D] over the paged cache into ``out`` [T, Hq, Dv]."""
    from isoexec.ops.attention.gqa_sm90.ops import paged_fwd, workspace_floats

    num_seqs, num_sm = cu_seqlens_q.shape[0] - 1, _num_sm(q.device)
    ws = paged_workspace(q.device)
    seg = core_seg_tokens(q.shape[-1])
    # The kernel plans the call by the block table's capacity, whatever this call's lengths are (paged_segments):
    # the workspace check uses the same bound, so the two can never disagree.
    capacity = int(block_table.shape[1]) * int(k_cache.shape[1])
    segments = paged_segments(capacity, seg)
    if ws is None or ws.numel() < workspace_floats(q.shape[0], q.shape[1], num_seqs, v_cache.shape[-1], num_sm,
                                                   segments=segments):
        # Grow to this call plus the partial budget (refused inside a capture: reserve first).
        ws = _workspace(q.device, paged_workspace_floats(q.shape[0], q.shape[1], num_seqs, v_cache.shape[-1], num_sm,
                                                         segments=segments))
    paged_fwd(q, k_cache, v_cache, cu_seqlens_q, seqused_k, block_table, max_seqlen_q, max_seqlen_k, scale, out=out,
              seg_tokens=seg, workspace=ws)


def install(*, deterministic_backward: bool = False) -> dict[str, Any]:
    """Build/load the library on this SM90 worker and set the backward policy; return the receipt."""
    from isoexec.ops.attention.gqa_sm90 import _extension, ops

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("gqa_sm90 attention requires an SM90 CUDA device")
    _extension.extension()
    ops.require_deterministic_backward(deterministic_backward)
    return {
        "package": "attention.gqa_sm90",
        "impl": TRAINER_IMPL,
        "recipe": spec.CORE_RECIPE,
        "version": spec.RECIPE_VERSION,
        "forward": "FA3",
        "backward": {h: ("FA3-deterministic" if h <= spec.DETERMINISTIC_BWD_MAX_HEAD_DIM
                         else "IsoExec-deterministic" if deterministic_backward and h == spec.ISO_BWD["head_dim"]
                         else "FA2-deterministic" if deterministic_backward else "FA3-atomic")
                     for h in spec.HEAD_DIMS},
        "iso_backward": spec.ISO_BWD if deterministic_backward else None,
        # Which sequences the head-dim-256 IsoExec backward serves, and the one fallback (ops.varlen_bwd; every
        # path is counted in ops.BACKWARD_PATHS and the fallback logged): per sequence, by boundary values.
        "iso_backward_serves": ("sequences with equal query and key lengths (all of CP=1; under CP every sequence "
                                "no cut crosses)" if deterministic_backward else None),
        "iso_backward_fallback": ("FA2-deterministic for a sequence with a key prefix (a sequence crossing a CP "
                                  "cut), that sequence alone" if deterministic_backward else None),
        "fa3_commit": spec.FA3_COMMIT,
        "num_splits": spec.NUM_SPLITS,
        "schedule": schedule.record(),
        "deterministic_backward_required": deterministic_backward,
    }
