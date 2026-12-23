"""Read one SGLang ForwardBatch into the step state the bound cores and the graph consume."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import torch

from isoexec.runtimes.engine_ops import BindingError
from isoexec.schema import SequenceContext, make_sequence_context

#: Forward modes the native model serves: no mixed prefill and no speculative decoding. An extend may resume a
#: prefix (a radix-cache hit or an earlier chunk of the same prompt).
SERVED_MODES = ("EXTEND", "DECODE")


@dataclass(frozen=True)
class DcpPlan:
    """How one decode-CP rank rebuilds this step's KV in global token order.

    SGLang stores token ``t`` of a request at widened slot ``s = req_to_token[row, t]`` on rank
    ``s % dcp`` and physical row ``s // dcp``. ``dest`` indexes the step's dense KV buffer (requests at
    ``page``-aligned offsets); ``owned`` selects the slots this rank stores; ``owner`` names each
    destination's rank. ``block_table`` pages the dense buffer, so the bound kernel sees the same
    keys in the same order as a single rank holding all of them.
    """

    size: int
    rank: int
    group: Any
    rows: torch.Tensor
    dest_owned: torch.Tensor
    owner: torch.Tensor
    total: int
    block_table: torch.Tensor
    write_mask: torch.Tensor


@dataclass(frozen=True)
class PrefillPlan:
    """How one extend step runs GDN layers when SGLang snapshots state inside prompts (its mamba extra buffer).

    SGLang names, per tracked request, a row that must hold the state after ``aligned`` tokens of this
    extend. Each tracked request with tokens past that point becomes two segments. The first launch
    runs every request's first segment over the whole pack and routes a tracked request's state to its
    track row; the remainders ride along with no state (their outputs are replaced). The second launch
    runs the remainders alone, from the track row into the request's own row. A request tracked at its
    last token keeps one segment and its row is copied to the track row.
    """

    cu: torch.Tensor            # int32 [S + 1]: segment boundaries over the pack
    cu_host: tuple[int, ...]
    conv_rows: torch.Tensor     # int32 [S]: own row, or -1 for a remainder
    has: torch.Tensor           # bool [S]: the first segment resumes a prefix
    slot_in: torch.Tensor       # int32 [S]
    slot_out: torch.Tensor      # int32 [S]
    tracked_own: torch.Tensor   # int64: rows whose convolution window is copied to ``tracked_track``
    tracked_track: torch.Tensor
    final_own: torch.Tensor     # int64: rows whose record is copied to ``final_track`` (tracked at the last token)
    final_track: torch.Tensor
    tail_tokens: torch.Tensor | None   # int64: pack rows of the remainders, or None without remainders
    tail_cu: torch.Tensor | None
    tail_cu_host: tuple[int, ...]
    tail_own: torch.Tensor | None      # int32
    tail_track: torch.Tensor | None    # int32


@dataclass(frozen=True)
class StepState:
    """Host facts and device geometry of one forward, built once before the graph runs.

    ``block_table`` maps each request's KV pages, read from ``req_to_token`` at page granularity.
    ``gdn_rows`` are the GDN state rows: SGLang's mamba slot of each request, so its radix cache,
    chunked prefill and slot lifecycle address the same rows the bound kernels read.
    """

    mode: str
    batch_size: int
    query_lens: tuple[int, ...]
    seq_lens_cpu: tuple[int, ...]
    req_pool_indices: torch.Tensor
    cu_q: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    max_q: int
    max_k: int
    kv_pool: Any
    write_loc: Any
    forward_batch: Any
    dcp: DcpPlan | None = None
    #: Prefill CP: the graph runs this rank's zigzag rows; sequence-mixing cores gather the global stream.
    cp_prefill: bool = False
    #: int32 per request: SGLang's physical mamba slot (a padded lane is <= 0). None without GDN layers.
    gdn_rows: torch.Tensor | None = None
    #: Decode recurrence input slots: positive gdn_rows retained, padding normalized to -1 once per step.
    gdn_slot_in: torch.Tensor | None = None
    #: Decode: the step's GDN grid order, filled by the first GDN layer (its records hold the positions).
    gdn_order: list = dataclasses.field(default_factory=list)
    #: Extend: bool per request on the device, whether it resumes a prefix.
    has_prefix: torch.Tensor | None = None
    #: Decode with SGLang's mamba extra buffer: the requests whose state SGLang snapshots after this
    #: step (bool) and the rows that receive it (int64).
    track_mask: torch.Tensor | None = None
    track_rows: torch.Tensor | None = None
    #: Extend with tracked requests; None when no request is tracked this step.
    prefill_plan: PrefillPlan | None = None

    @property
    def tokens(self) -> int:
        """Tokens that belong to requests; attention-DP padding past them is not run."""
        return sum(self.query_lens)

    @property
    def cu_q_list(self) -> list[int]:
        out = [0]
        for length in self.query_lens:
            out.append(out[-1] + length)
        return out


def _first_tokens(write_loc, count: int):
    """``write_loc`` restricted to the first ``count`` tokens."""
    return dataclasses.replace(write_loc, **{
        name: getattr(write_loc, name)[:count] for name in ("loc", "swa_loc", "full_loc")
        if getattr(write_loc, name) is not None})


def _ints(value, count: int, field: str) -> tuple[int, ...]:
    if value is None:
        raise BindingError(f"ForwardBatch.{field} is missing")
    if isinstance(value, torch.Tensor):
        value = value.tolist()
    out = tuple(int(item) for item in value)
    if len(out) != count:
        raise BindingError(f"ForwardBatch.{field} has {len(out)} entries for {count} requests")
    return out


def _device(values, dtype, device) -> torch.Tensor:
    """Host values on the device without waiting for the stream (pinned, non-blocking on CUDA)."""
    return torch.tensor(values, dtype=dtype, pin_memory=device.type == "cuda").to(device, non_blocking=True)


def _block_table(req_to_token: torch.Tensor, rows: torch.Tensor, pages: int, page_size: int) -> torch.Tensor:
    """Gather each page's first token without materializing the intervening token columns."""
    table = req_to_token[:, : pages * page_size : page_size][rows]
    return (table if page_size == 1 else table // page_size).to(torch.int32).contiguous()


def _gdn_rows(backend) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """(state rows int32, track rows) of this forward from SGLang's linear-attention metadata.

    SGLang fills that metadata before every model call; under a captured decode graph both are its
    static buffers, refreshed in place before each replay.
    """
    linear = getattr(backend, "linear_attn_backend", None)
    if linear is None:
        return None, None
    metadata = linear.forward_metadata
    if metadata is None or metadata.mamba_cache_indices is None:
        raise BindingError("SGLang built no linear-attention metadata for this forward")
    return metadata.mamba_cache_indices.to(torch.int32), getattr(metadata, "mamba_track_indices", None)


def _gdn_decode_slots(rows: torch.Tensor | None) -> torch.Tensor | None:
    """Normalize recurrence padding once; convolution and snapshot keep the original mamba rows."""
    return None if rows is None else torch.where(rows > 0, rows, -1)


def _tracked_lens(forward_batch, query_lens: tuple[int, ...], prefixes: tuple[int, ...]) -> tuple[int, ...] | None:
    """Per request, the tokens of this extend the state SGLang snapshots covers (0: not tracked).

    Equal to ``ForwardBatch.mamba_track_aligned_lens``: the length past the prefix, floored to SGLang's
    cache chunk.
    """
    mask = getattr(forward_batch, "mamba_prefill_track_mask_cpu", None)
    seqlens = getattr(forward_batch, "mamba_track_seqlens_cpu", None)
    if mask is None or seqlens is None:
        if getattr(forward_batch, "mamba_track_mask", None) is not None:
            raise BindingError("an extend step tracks mamba state without SGLang's host track plan")
        return None
    count = len(query_lens)
    if len(mask) < count or len(seqlens) < count:
        raise BindingError(f"SGLang's track plan covers {len(mask)} of {count} requests")
    if not any(mask[:count]):
        return None
    from sglang.srt.runtime_context import mamba_cache_chunk_size

    chunk = mamba_cache_chunk_size()
    out = []
    for index in range(count):
        length = int(seqlens[index]) - prefixes[index]
        aligned = length // chunk * chunk if mask[index] else 0
        if mask[index] and not 0 < aligned <= query_lens[index]:
            raise BindingError(f"request {index}: tracked length {aligned} outside its extend of "
                               f"{query_lens[index]} tokens (track seqlen {seqlens[index]}, prefix {prefixes[index]})")
        out.append(aligned)
    return tuple(out)


def prefill_plan(query_lens: tuple[int, ...], prefixes: tuple[int, ...], tracked: tuple[int, ...],
                 rows: torch.Tensor, track_rows: torch.Tensor) -> PrefillPlan:
    """Segments, state routing and copies of one tracked extend step (see :class:`PrefillPlan`)."""
    device = rows.device
    cu, segment_request, first, routed = [0], [], [], []
    tracked_requests, final_requests, tail_requests, tail_cu, tail_spans = [], [], [], [0], []
    start = 0
    for request, (length, aligned) in enumerate(zip(query_lens, tracked)):
        remainder = length - aligned if aligned else 0
        head = aligned if aligned else length
        cu.append(cu[-1] + head)
        segment_request.append(request)
        first.append(True)
        routed.append(remainder > 0)
        if aligned:
            tracked_requests.append(request)
        if aligned and not remainder:
            final_requests.append(request)
        if remainder:
            cu.append(cu[-1] + remainder)
            segment_request.append(request)
            first.append(False)
            routed.append(False)
            tail_requests.append(request)
            tail_cu.append(tail_cu[-1] + remainder)
            tail_spans.append((start + aligned, start + length))
        start += length
    own = rows.index_select(0, _device(segment_request, torch.int64, device))
    track = track_rows.to(torch.int32).index_select(0, _device(segment_request, torch.int64, device))
    is_first = _device(first, torch.bool, device)
    has = is_first & _device([prefixes[request] > 0 for request in segment_request], torch.bool, device)
    null = torch.full_like(own, -1)

    def pick(requests):
        index = _device(requests, torch.int64, device)
        return rows.index_select(0, index), track_rows.index_select(0, index)

    tracked_own, tracked_track = pick(tracked_requests)
    final_own, final_track = pick(final_requests)
    tail_own, tail_track = pick(tail_requests)
    return PrefillPlan(
        cu=_device(cu, torch.int32, device), cu_host=tuple(cu),
        conv_rows=torch.where(is_first, own, null), has=has,
        slot_in=torch.where(has, own, null),
        slot_out=torch.where(is_first, torch.where(_device(routed, torch.bool, device), track, own), null),
        tracked_own=tracked_own.to(torch.int64), tracked_track=tracked_track.to(torch.int64),
        final_own=final_own.to(torch.int64), final_track=final_track.to(torch.int64),
        tail_tokens=(torch.cat([torch.arange(a, b, device=device) for a, b in tail_spans]) if tail_spans else None),
        tail_cu=_device(tail_cu, torch.int32, device) if tail_spans else None, tail_cu_host=tuple(tail_cu),
        tail_own=tail_own.to(torch.int32) if tail_spans else None,
        tail_track=tail_track.to(torch.int32) if tail_spans else None,
    )


def _dcp_plan(forward_batch, rows: torch.Tensor, seq_lens_cpu: tuple[int, ...], req_to_token, page_size: int,
              device) -> tuple[DcpPlan, Any]:
    from sglang.srt.distributed.parallel_state import get_dcp_group
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc

    group = get_dcp_group()
    size, rank = group.world_size, group.rank_in_group
    starts, offset = [], 0
    for length in seq_lens_cpu:
        starts.append(offset)
        offset += -(-length // page_size) * page_size
    slots = torch.cat([req_to_token[row, :length] for row, length in zip(rows.tolist(), seq_lens_cpu)]).long()
    dest = torch.cat([torch.arange(start, start + length, device=device)
                      for start, length in zip(starts, seq_lens_cpu)])
    owner = torch.remainder(slots, size)
    owned = owner == rank
    pages = max((-(-length // page_size) for length in seq_lens_cpu), default=0)
    table = torch.stack([torch.arange(start // page_size, start // page_size + pages, device=device)
                         for start in starts]).to(torch.int32)
    owner_dense = torch.full((max(offset, 1),), -1, dtype=torch.long, device=device)
    owner_dense[dest] = owner
    # Writes follow SGLang's own decode-CP backends: the owner keeps the token, at row slot // dcp.
    mask = torch.remainder(forward_batch.positions, size) == rank
    loc = KVWriteLoc(forward_batch.out_cache_loc // size, physical=forward_batch.out_cache_loc_is_physical)
    plan = DcpPlan(size=size, rank=rank, group=group, rows=torch.div(slots[owned], size, rounding_mode="floor"),
                   dest_owned=dest[owned], owner=owner_dense, total=max(offset, 1), block_table=table.contiguous(),
                   write_mask=mask)
    return plan, loc


def step_state(forward_batch, *, page_size: int, cp_prefill: bool = False) -> StepState:
    """Validate the batch and build its step state; refuses modes this host does not serve.

    Decode builds only device ops on SGLang's persistent batch buffers and host values fixed for the
    engine's life (batch size, the request table's width), so the same code runs eagerly and inside a
    captured decode graph: the page table spans the whole request table and ``max_k`` is that width,
    while ``seqused_k`` (the live ``seq_lens``) bounds what the single-split kernel reads.
    """
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_parallel

    mode = getattr(forward_batch.forward_mode, "name", str(forward_batch.forward_mode))
    if mode not in SERVED_MODES:
        raise BindingError(f"forward mode {mode} is not served by SglangModel (served: {SERVED_MODES})")
    count = int(forward_batch.batch_size)
    device = forward_batch.positions.device
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    dcp_size = get_parallel().attn_dcp_size
    backend = get_attn_backend()
    req_to_token = backend.req_to_token_pool.req_to_token
    rows = forward_batch.req_pool_indices.to(torch.long)
    write_loc = KVWriteLoc.for_batch(forward_batch)
    gdn_rows, track_rows = _gdn_rows(backend)
    gdn_slot_in = _gdn_decode_slots(gdn_rows) if mode == "DECODE" else None
    if mode == "DECODE" and dcp_size == 1:
        width = int(req_to_token.shape[1])
        pages = (width + page_size - 1) // page_size
        table = _block_table(req_to_token, rows, pages, page_size)
        track_mask = getattr(forward_batch, "mamba_track_mask", None)
        return StepState(
            mode="decode", batch_size=count, query_lens=(1,) * count, seq_lens_cpu=(),
            req_pool_indices=rows,
            cu_q=torch.arange(count + 1, dtype=torch.int32, device=device),
            seq_lens=forward_batch.seq_lens.to(torch.int32), block_table=table.contiguous(),
            max_q=1, max_k=pages * page_size, kv_pool=backend.token_to_kv_pool, write_loc=write_loc,
            forward_batch=forward_batch, cp_prefill=cp_prefill, gdn_rows=gdn_rows,
            gdn_slot_in=gdn_slot_in,
            track_mask=track_mask if track_rows is not None else None,
            track_rows=track_rows if track_mask is not None else None,
        )
    if capturing:
        raise BindingError(f"{mode} under decode CP or prefill is not captured; it must run eagerly")
    tokens = int(forward_batch.input_ids.shape[0]) if forward_batch.input_ids is not None \
        else int(forward_batch.positions.shape[-1])
    seq_lens_cpu = _ints(forward_batch.seq_lens_cpu, count, "seq_lens_cpu")
    prefixes: tuple[int, ...] = ()
    tracked = None
    if mode == "EXTEND":
        query_lens = _ints(forward_batch.extend_seq_lens_cpu, count, "extend_seq_lens_cpu")
        prefixes = _ints(forward_batch.extend_prefix_lens_cpu, count, "extend_prefix_lens_cpu")
        if any(p < 0 or p + q != s for p, q, s in zip(prefixes, query_lens, seq_lens_cpu)):
            raise BindingError(f"prefixes {prefixes} plus extend lengths {query_lens} disagree with sequence "
                               f"lengths {seq_lens_cpu}")
        tracked = _tracked_lens(forward_batch, query_lens, prefixes)
        if (cp_prefill or dcp_size > 1) and (any(prefixes) or tracked is not None):
            # The CP gathers rebuild whole prompts; a resumed prefix or a mid-prompt snapshot is not among them.
            raise BindingError(f"prefixes {prefixes} or tracked state under context parallelism: SglangModel "
                               "serves radix cache and chunked prefill without CP")
    else:
        query_lens = (1,) * count
    if sum(query_lens) != tokens:
        # Attention-DP MLP sync pads extend inputs past the requests' tokens (to the attention-TP multiple
        # or the DP maximum). The trailing rows belong to no request: they are neither run nor written.
        padded = (mode == "EXTEND" and sum(query_lens) < tokens and dcp_size == 1 and not cp_prefill
                  and getattr(forward_batch, "global_num_tokens_cpu", None) is not None)
        if not padded:
            raise BindingError(f"query lengths {query_lens} do not cover the {tokens} batch tokens")
        write_loc = _first_tokens(write_loc, sum(query_lens))
    max_k = max(seq_lens_cpu) if seq_lens_cpu else 0
    pages = (max_k + page_size - 1) // page_size
    cu = [0]
    for length in query_lens:
        cu.append(cu[-1] + length)
    dcp = None
    if dcp_size > 1:
        dcp, write_loc = _dcp_plan(forward_batch, rows, seq_lens_cpu, req_to_token, page_size, device)
        table = dcp.block_table
    else:
        table = _block_table(req_to_token, rows, pages, page_size)
    plan = has_prefix = None
    if gdn_rows is not None and mode == "EXTEND":
        has_prefix = _device([prefix > 0 for prefix in prefixes], torch.bool, device)
        if tracked is not None:
            if track_rows is None:
                raise BindingError("SGLang tracks mamba state this step but names no rows to hold it")
            plan = prefill_plan(query_lens, prefixes, tracked, gdn_rows, track_rows)
    return StepState(
        mode=mode.lower(),
        batch_size=count,
        query_lens=query_lens,
        seq_lens_cpu=seq_lens_cpu,
        req_pool_indices=rows,
        cu_q=_device(cu, torch.int32, device),
        seq_lens=forward_batch.seq_lens.to(torch.int32).contiguous(),
        block_table=table,
        max_q=max(query_lens) if query_lens else 0,
        max_k=max_k,
        kv_pool=backend.token_to_kv_pool,
        write_loc=write_loc,
        forward_batch=forward_batch,
        dcp=dcp,
        cp_prefill=cp_prefill,
        gdn_rows=gdn_rows,
        gdn_slot_in=gdn_slot_in,
        has_prefix=has_prefix,
        prefill_plan=plan,
    )


def sequence_context(step: StepState, input_ids: torch.Tensor | None, positions: torch.Tensor,
                     *, mrope: bool) -> SequenceContext:
    """Graph sequence context from SGLang positions and the step's request boundaries.

    Under prefill CP the graph holds this rank's zigzag rows: positions are theirs, and the bound
    cores take request boundaries from the step state, so the context carries one local segment.
    """
    if positions.dtype not in (torch.int32, torch.int64) or positions.ndim != 1:
        raise BindingError("SglangModel positions must be one-dimensional integer positions")
    pos = positions.to(torch.int64)
    if mrope:
        pos = pos.expand(3, -1)
    ids = None if input_ids is None else input_ids.to(torch.int64)
    if step.cp_prefill:
        count = int(pos.shape[-1])
        cu = torch.tensor([0, count], dtype=torch.int32, device=pos.device)
        # The captured graph guards every scalar's Python type: max_kv stays a host int here too, an upper
        # bound over the step's global KV lengths.
        return make_sequence_context(pos.contiguous(), cu, max_q=max(count, 1), max_kv=max(step.max_k, count, 1),
                                     input_ids=ids)
    return make_sequence_context(pos.contiguous(), step.cu_q, max_q=step.max_q, max_kv=max(step.max_k, step.max_q),
                                 input_ids=ids)
