"""Engine state of the heterogeneous class's GDN core: the vLLM-facing state machine over a ``CprState`` pool,
for both sides (derived from ``gdn_cpr_sm100/engine_state.py``; the slot map and the lifecycle are the shared
ones).

A pool belongs to ONE execution of the recipe, because the two keep different records: :class:`HeteroGDN` is
the portable execution (``ops.py``, ``kernels/core`` built for the live device -- the Blackwell side's pool),
:class:`HopperGDN` the Hopper execution (``ops_hopper.py``, ``kernels/core_sm90`` -- the Hopper side's pool, the
sm90 family's kernels, so a decode step costs what it costs there). Both state machines are this one class body;
the bits a request sees do not depend on which (``tests/test_engine_trainer_gpu.py``).

Like ``gdn_cpr_sm100`` it rides the engine's ``cpr`` branch (``ISOEXEC_GDN_KERNEL=cpr``) and owns a private record
pool; chunked prefill, decode and slot moves continue a record bit-exactly.

Unlike ``gdn_cpr_sm100`` it publishes boundary checkpoints (``capture_boundaries`` / ``install_boundaries``, the
contract ``runtimes/vllm/cpr_apc.py`` drives and ``gdn_cpr_sm90`` defined), so ``ISOEXEC_GDN_CPR_APC`` is
accepted: at a positive multiple of the chunk a request's whole state is the fp32 boundary matrix ``S`` of every
value head, the conv window and the position; ``S^`` is ``rn(S)`` by the recipe and every other record byte is
past the open chunk. A row that adopts a checkpoint is, to every kernel, the row that scanned the prefix. The
checkpoint is the fp32 ``S`` for both pools (not record bytes), so it does not depend on the execution."""

from __future__ import annotations

import os

import torch

from isoexec.ops.gdn.conv_sm90.vendored import causal_conv1d as conv
from isoexec.ops.gdn import hetero_recipe as recipe
from isoexec.ops.gdn.hetero_gdn import ops, ops_hopper
from isoexec.ops.gdn.shared.gdn_cpr_sleep import alloc_cpr_arena, register_layer
from isoexec.ops.gdn.shared.gdn_cpr_state import CPR_LAYERS, _dev_idx, cpr_apc_enabled
from isoexec.ops.gdn.shared.gdn_ops import gdn_kernel_mode, gdn_native_kernels_enabled
from isoexec.ops.gdn.shared.gdn_decode_group import DecodeGroup
from isoexec.ops.gdn.shared.gdn_recurrent_state import RecurrentGDN, chunked_prefill_enabled, native_state_enabled

_NOTED = False
_SPLITS_STATED: set = set()


def _say(msg: str) -> None:
    """fd 1, not ``logger.info``: vLLM filters INFO out of engine subprocesses."""
    try:
        os.write(1, f"[ISOEXEC-GDN-HETERO] pid={os.getpid()} {msg}\n".encode())
    except Exception:  # pragma: no cover - fd 1 closed
        pass


def refuse_incompatible_flags() -> None:
    """Require the CPR branch, in-kernel preparation and a private pool (a boundary store needs resume)."""
    global _NOTED
    bad: list[str] = []
    mode = gdn_kernel_mode()
    if mode != "cpr":
        bad.append(f"ISOEXEC_GDN_KERNEL={mode!r}: the engine binding rides the cpr branch; set "
                   "ISOEXEC_GDN_KERNEL=cpr on the engine and the trainer of a heterogeneous deployment")
    if not gdn_native_kernels_enabled():
        bad.append("ISOEXEC_GDN_NATIVE_KERNELS=0: this family's core takes the RAW post-conv q/k (l2norm "
                   "and gating are in-kernel); there is no eager-prep variant")
    if native_state_enabled():
        bad.append("ISOEXEC_GDN_NATIVE_STATE=1: the pool is private (vLLM's mamba pages are a slot-id "
                   "source only); state in vLLM's pages is the recurrent core's, selected by "
                   "ISOEXEC_GDN_KERNEL=recurrent")
    if cpr_apc_enabled() and not chunked_prefill_enabled():
        bad.append("ISOEXEC_GDN_CPR_APC needs chunked-prefill resume (ISOEXEC_GDN_CHUNKED_PREFILL=1): an adopted "
                   "boundary checkpoint is continued exactly like a chunked prefill")
    if bad:
        raise RuntimeError("[isoexec-gdn] the selected GDN core is the heterogeneous class's (ops/gdn/hetero_gdn), and:\n  - "
                           + "\n  - ".join(bad))
    if not _NOTED:
        _NOTED = True
        _say(f"engine core = gdn.core:{recipe.IMPL_ID} (ops/gdn/hetero_gdn, digest {recipe.digest()}), in-kernel boundary resync; "
             f"chunked-prefill resume {'ON' if chunked_prefill_enabled() else 'OFF (ISOEXEC_GDN_CHUNKED_PREFILL=0)'}, "
             f"boundary store {'ON' if cpr_apc_enabled() else 'OFF'}")


def build_hetero_gdn(*, max_num_seqs: int, chunk_size: int, **kw) -> HeteroGDN:
    """Build the portable execution's pool sized by the scheduler's concurrency cap (``chunk_size`` is carried
    for the shared lifecycle driver; this family's chunk is fixed at 64 by its recipe)."""
    return HeteroGDN(capacity=max_num_seqs, chunk_size=chunk_size, **kw)


def build_hopper_gdn(*, max_num_seqs: int, chunk_size: int, **kw) -> HopperGDN:
    """Build the Hopper execution's pool (``gdn_sm90_100``'s engine state)."""
    return HopperGDN(capacity=max_num_seqs, chunk_size=chunk_size, **kw)


class HeteroGDN(RecurrentGDN):
    """RecurrentGDN whose core is ``ops/gdn/hetero_gdn`` and whose ``ssm_state`` is a record pool."""

    #: The execution this pool's records belong to (``CprState``, ``prefill``, ``decode``, ``extension``).
    OPS = ops

    #: Read by ``gdn_cpr_state.layer_batched_resync``: the resync is inside the decode launch.
    needs_boundary_resync = False
    #: Read by ``runtimes/vllm/_gdn.py``: a pure-decode step hands over the q|k|v column window of the
    #: in_proj output (no cat); the conv update reads it row-strided and writes a fresh output.
    reads_strided_decode_qkv = True
    #: Read by ``gdn_fused_split.defer_ab``: alpha/beta may arrive as strided column views. The decode
    #: kernel reads them strided; the prefill split compacts them in its own launch.
    defers_ab = True
    #: Read by ``gdn_recurrent_state.assign_prefill_rows``: prefill takes the step's PrefillPlan.
    consumes_prefill_plan = True
    #: Set by :meth:`DecodeGroup.add` (runtimes/vllm/_gdn.py groups one model's pools).
    decode_group: DecodeGroup | None = None

    def __init__(self, *, capacity: int, chunk_size: int, ssm_state=None, conv_state=None, **kw):
        ops = self.OPS
        if chunk_size != ops.C:
            raise ValueError(f"[isoexec-gdn] hetero_gdn requires chunk_size={ops.C}, got {chunk_size}")
        if ssm_state is not None or conv_state is not None:
            raise ValueError("[isoexec-gdn] the hetero_gdn state machine owns its state pool; native "
                             "vLLM state is not supported. Unset ISOEXEC_GDN_NATIVE_STATE.")
        refuse_incompatible_flags()
        super().__init__(capacity=capacity, **kw)
        self.chunk_size = int(chunk_size)
        rows = capacity + 1   # row 0 = null, as in the parent pool
        dev = self.ssm_state.device
        HV, K, V = self.num_v_heads, self.head_k_dim, self.head_v_dim
        if (K, V) != (128, 128):
            raise ValueError(f"[isoexec-gdn] hetero_gdn is a head_k_dim = head_v_dim = 128 family, got "
                             f"({K}, {V})")
        for name, t in (("A_log", self.A_log), ("dt_bias", self.dt_bias)):
            if t.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(f"[isoexec-gdn] hetero_gdn reads {name} natively in fp32 or bf16, got "
                                 f"{t.dtype}; a per-call cast would allocate inside the captured decode graph")
        nbytes = ops.record_layout()["bytes"]
        specs = [("ssm_state", (rows, HV, nbytes), torch.uint8),
                 ("conv_state", tuple(self.conv_state.shape), self.conv_state.dtype)]
        arena = alloc_cpr_arena(specs, dev)
        if arena is None:
            self._flat_arena = None
            self._publish("ssm_state", torch.zeros(rows, HV, nbytes, dtype=torch.uint8, device=dev))
        else:
            self._publish("_flat_arena", arena.pop("_flat"))
            for name, t in arena.items():
                self._publish(name, t)
            register_layer(self, self._flat_arena, capacity)
        self.records = ops.CprState(self.ssm_state)
        self._publish("_null32", torch.full((), -1, dtype=torch.int32, device=dev))
        self.lazy_resync = True
        self._driver_managed = False
        self._row_pos: dict[int, int] = {}
        ops.extension()   # compile at bind, never under CUDA-graph capture
        self._bind_execution(dev)
        CPR_LAYERS.append(self)

    def _bind_execution(self, dev) -> None:
        """What an execution measures or checks once when a pool binds (outside any graph capture)."""
        del dev

    @staticmethod
    def _host_lengths(qsl, n: int) -> dict:
        """The host copy of the pack's boundaries, where an execution's plan rule reads it (as its family's
        engine state does): none here, as in ``gdn_cpr_sm100``."""
        del qsl, n
        return {}

    # -- shared-driver surface ------------------------------------------
    def note_slot_positions(self, slot_pos) -> None:
        """Latch scheduler lifecycle ownership; positions live in the records, so none are mirrored."""
        self._driver_managed = True
        if slot_pos is None:
            self._row_pos.clear()
            return
        for slot, pos in slot_pos:
            row = self._slot2row.get(int(slot))
            if row is not None:
                self._row_pos[row] = int(pos)

    def host_resync(self, slot_pos) -> int:
        """Nothing to resynchronise on the host (the launch replaces boundary states itself)."""
        del slot_pos
        return 0

    def _on_row_released(self, row: int) -> None:
        self._row_pos.pop(int(row), None)

    @staticmethod
    def _require_class_conv() -> None:
        """The conv this pool calls is a module attribute the class's install rebinds
        (``conv_integration.install``, applied by ``_dispatch.install_arch_impls``). Without the install the
        attribute is the vendored Triton conv, which is not ``hetero_conv_v1``: refuse instead of serving it."""
        from isoexec.ops.gdn.hetero_gdn import conv_integration

        if (conv.causal_conv1d_fn is not conv_integration.causal_conv1d_fn
                or conv.causal_conv1d_update is not conv_integration.causal_conv1d_update):
            raise RuntimeError("[isoexec-gdn] the heterogeneous GDN engine state would run a short convolution "
                               "that is not the class's (hetero_conv_v1): ops/gdn/hetero_gdn/conv_integration"
                               ".install() has not been applied in this process (ops/_dispatch."
                               "install_arch_impls under ISOEXEC_OP_CLASS)")

    # -- public API ----------------------------------------------------
    @torch.no_grad()
    def prefill(self, slots, slots_cpu, x, a, b, qsl, has_initial_state=None, conv_metadata=None,
                prefill_query_start_loc=None):
        """Packed varlen prefill for N prompts; returns ``o [T, HV, DV]``."""
        self._require_class_conv()
        N = len(slots_cpu)
        plan, is_cont = self._claim_prefill(slots_cpu, has_initial_state)
        rows = plan.rows
        # Built once per step and shared by every layer (the pools are lockstepped).
        rows32 = plan.device("rows32", lambda: _dev_idx(rows, torch.int32, x.device))
        cu = prefill_query_start_loc if prefill_query_start_loc is not None else _dev_idx(qsl, torch.int32,
                                                                                         x.device)
        has = plan.device(("has", tuple(is_cont)), lambda: _dev_idx(is_cont, torch.bool, x.device))
        y = conv.causal_conv1d_fn(x.transpose(0, 1), self.conv_weight, self.conv_bias,
                                  activation=self.activation, conv_states=self.conv_state,
                                  has_initial_state=has, cache_indices=rows32, query_start_loc=cu,
                                  metadata=conv_metadata).transpose(0, 1)
        q, k, v, a, b = self._split_qkv_raw(y, a, b)
        # A padding lane (``null_slot``, row 0: capture and warmup dummies) reads and writes no record.
        slot_out = rows32 if all(rows) else plan.device(
            "slot_out", lambda: torch.where(rows32 > 0, rows32, self._null32))
        slot_in = plan.device(("slot_in", tuple(is_cont)), lambda: torch.where(has, rows32, self._null32))
        return self.OPS.prefill(q, k, v, a, b, self.A_log, self.dt_bias, cu[: N + 1], state=self.records,
                                slot_in=slot_in, slot_out=slot_out, **self._host_lengths(qsl, N))

    @torch.no_grad()
    def decode(self, slots, x, a, b):
        """One decode step for N requests; returns ``o [N, HV, DV]``. Host-free and shaped by N alone, so
        it captures into a CUDA graph as-is.

        ``decode_rows`` resolves ``rows32 = slot2row[clamp(slots)]``, the core's lane map
        ``where(rows32 > 0, rows32, -1)`` (the slot map's null row 0 -- unknown slots, padded replay
        lanes -- is this family's NULL lane) and the LRU stamp (``clock += 1; last_used[rows] = clock``),
        for every pool of the group in one launch when it can (:meth:`_group_rows`). ``x`` may be the
        row-strided q|k|v column window of the in_proj output: the conv reads it in place and writes a
        packed output. The core reads q/k/v as row-strided column views of that output and alpha/beta
        as the caller's views; it takes every stride, so nothing is copied.
        """
        self._require_class_conv()
        rows32, lane32 = self._group_rows(slots) or _decode_rows(slots, [self])[0]
        y = conv.causal_conv1d_update(x, self.conv_state, self.conv_weight, self.conv_bias, self.activation,
                                      conv_state_indices=rows32)
        T = y.shape[0]
        kd = self.num_k_heads * self.head_k_dim
        q = y[:, :kd].view(T, self.num_k_heads, self.head_k_dim)
        k = y[:, kd:2 * kd].view(T, self.num_k_heads, self.head_k_dim)
        v = y[:, 2 * kd:].view(T, self.num_v_heads, self.head_v_dim)
        return self.OPS.decode(q, k, v, a, b, self.A_log, self.dt_bias, self.records, lane32)

    def _group_rows(self, slots):
        """This pool's ``(rows32, lane32)`` from its group's one-launch bookkeeping, or ``None``.

        The results live on the slot tensor (one per forward: ``gdn_engine_patch._decode_slots``), so
        they never outlive the step that computed them. A round starts when no member has an entry
        left; a member whose entry is already taken while others still hold theirs (a pool decoded
        twice on one slot tensor) gets ``None`` and stamps itself, so no pool is ever stamped twice.
        """
        group = self.decode_group
        # Only a slot tensor every member decodes on this step (``_decode_slots`` marks the canonical
        # one) may carry a round: pre-stamping a member that then decodes on another tensor would stamp
        # it twice.
        if group is None or len(group.pools) < 2 or not getattr(slots, "_isoexec_step_shared", False):
            return None
        cache = getattr(slots, "_isoexec_cpr_group_rows", None)
        if cache is not None and cache[0] is group:
            entry = cache[1].pop(id(self), None)
            if entry is not None or cache[1]:
                return entry
        entries: dict = {}
        try:
            slots._isoexec_cpr_group_rows = (group, entries)
        except (AttributeError, TypeError):
            return None  # nowhere to keep the round: every pool stamps itself
        entries.update(zip((id(p) for p in group.pools), _decode_rows(slots, group.pools)))
        return entries.pop(id(self))


def _decode_rows(slots, pools):
    """``[(rows32, lane32)]`` for ``pools`` on one step's ``slots``, stamping each pool once, in one launch."""
    n = slots.numel()
    rows = [torch.empty(n, dtype=torch.int32, device=slots.device) for _ in pools]
    lanes = [torch.empty(n, dtype=torch.int32, device=slots.device) for _ in pools]
    pools[0].OPS.extension().decode_rows(slots, [p.slot2row for p in pools], rows, lanes, [p._clock for p in pools],
                                         [p.last_used for p in pools])
    return list(zip(rows, lanes))


class HopperGDN(HeteroGDN):
    """The same state machine over the Hopper execution's records (``ops_hopper.CprState``: the sm90 family's
    137,984-byte record, format 3). What ``gdn_cpr_sm90``'s pool does at bind is done here too."""

    OPS = ops_hopper

    def _bind_execution(self, dev) -> None:
        hop = self.OPS
        layout = hop.record_layout()
        if (layout["format"], layout["bytes"]) != (hop.RECORD_FORMAT, hop.RECORD_BYTES):
            raise RuntimeError(f"[isoexec-gdn] hetero_gdn (hopper) record format {layout['format']} ({layout['bytes']} "
                               f"B) does not match ops_hopper.RECORD_FORMAT {hop.RECORD_FORMAT} ({hop.RECORD_BYTES} B): "
                               "a stale extension build")
        if hop._blackwell_device(dev.index):
            # sm_100a: the decode split is a fixed table of the shard shape, the same on every rank; stated once
            shape = (self.num_v_heads, self.num_k_heads)
            if shape not in _SPLITS_STATED:
                _SPLITS_STATED.add(shape)
                _say(f"decode split (sm_100a, fixed table, hv={shape[0]} hk={shape[1]}): "
                     f"{hop.decode_split_table(*shape)}")
            return
        # Hopper: measure the decode split per batch size once per process, before any graph captures a decode
        hop.tune_decode_split(self.num_v_heads, self.num_k_heads, dev)

    @staticmethod
    def _host_lengths(qsl, n: int) -> dict:
        return {"cu_seqlens_cpu": torch.as_tensor(list(qsl[: n + 1]), dtype=torch.int64)}


# ---------------------------------------------------------------------------------------- prefix-cache checkpoints
def boundary_bytes() -> int:
    """Bytes of one (row, head) record a boundary checkpoint keeps: the fp32 boundary matrix ``S``."""
    return ops.D * ops.D * 4


def _check_boundaries(positions) -> None:
    if any(p <= 0 or p % ops.C for p in positions):
        raise ValueError(f"[isoexec-gdn] boundary checkpoints exist only at positive multiples of {ops.C}: {positions}")


@torch.no_grad()
def capture_boundaries(layers: list[HeteroGDN], rows: list[int], positions: list[int]):
    """Boundary checkpoints of ``rows`` across the whole stack, one per row: ``[(rec, conv)]`` with ``rec`` fp32
    ``[L, HV, 128, 128]`` (the boundary state ``S``) and ``conv`` ``[L, *conv_state.shape[1:]]``, fresh tensors.

    Every position must be a positive multiple of the chunk AND the position the rows are at: a row inside an
    open chunk holds the state of its last boundary, not of ``positions``. Enqueued on the current stream after
    every kernel already issued for these rows, so it reads the state they leave."""
    _check_boundaries(positions)
    if not rows:
        return []
    l0 = layers[0]
    dev = l0.ssm_state.device
    m = len(rows)
    rows_t = _dev_idx(rows, torch.long, dev)
    rec = torch.empty(m, len(layers), l0.num_v_heads, ops.D, ops.D, dtype=torch.float32, device=dev)
    win = torch.empty(m, len(layers), *l0.conv_state.shape[1:], dtype=l0.conv_state.dtype, device=dev)
    for j, ly in enumerate(layers):
        rec[:, j] = ly.records.S.index_select(0, rows_t)
        win[:, j] = ly.conv_state.index_select(0, rows_t)
    return [(rec[i].clone(), win[i].clone()) for i in range(m)] if m > 1 else [(rec[0], win[0])]


@torch.no_grad()
def install_boundaries(layers: list[HeteroGDN], rows: list[int], positions: list[int], checkpoints) -> None:
    """Make each row of ``rows`` the state its checkpoint was captured from: ``S``, ``S^ = rn(S)``, the conv window
    and the position (every copy) in every layer. The rows' other record bytes belong to an open chunk that has
    no rows at ``pos mod 64 == 0`` and are never read."""
    _check_boundaries(positions)
    if not rows:
        return
    l0 = layers[0]
    dev = l0.ssm_state.device
    shape = (len(layers), l0.num_v_heads, ops.D, ops.D)
    for rec, win in checkpoints:
        if tuple(rec.shape) != shape or rec.dtype != torch.float32 or win.shape[0] != len(layers):
            raise RuntimeError(f"[isoexec-gdn] a boundary checkpoint of shape {tuple(rec.shape)} ({rec.dtype}) does "
                               f"not fit this stack ({len(layers)} layers, {l0.num_v_heads} heads of fp32 "
                               f"{ops.D} x {ops.D})")
    rows_t = _dev_idx(rows, torch.long, dev)
    rec = torch.stack([c[0] for c in checkpoints], dim=1)    # [L, M, HV, 128, 128]
    win = torch.stack([c[1] for c in checkpoints], dim=1)    # [L, M, ...]
    pos = _dev_idx(positions, torch.int32, dev).view(-1, 1, 1).expand(len(rows), l0.num_v_heads, l0.OPS.NPOS)
    for j, ly in enumerate(layers):
        ly.records.load_initial(rows_t, rec[j])              # S, S^ = rn(S), position 0
        ly.records.pos[rows_t] = pos
        ly.conv_state[rows_t] = win[j]
        for row, p in zip(rows, positions):
            ly._row_pos[int(row)] = int(p)


# The engine reaches these through the pool's class (runtimes/vllm/cpr_apc.py), never by importing this package.
HeteroGDN.capture_boundaries = staticmethod(capture_boundaries)
HeteroGDN.install_boundaries = staticmethod(install_boundaries)
