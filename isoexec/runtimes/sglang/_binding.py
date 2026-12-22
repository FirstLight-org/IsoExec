"""Bind Attention and GDN cores to SGLang's native KV pool and to GDN state addressed by its mamba slots.

A dense MLP's gate/up pair is one GEMM through the packed ``fc1`` operand (``ops/mm/packed_proj``, attached by
the model), served by the bound ``mm`` provider like every other dense GEMM."""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import partial

import torch
from torch import distributed as dist
from torch import fx, nn

from isoexec.nn import GDN, Attention, LMHead
from isoexec.nn._seams import _identity
from isoexec.nn.head import head_selection
from isoexec.nn.inspect import executed_modules
from isoexec.ops.table import OpTable
from isoexec.runtimes.engine_ops import (
    SLICE_IMPL,
    BindingError,
    engine_resolution,
    gdn_core_resolution,
    lm_head_slice_sampled_rows,
)

from ._inputs import StepState

PROVIDER = "runtimes.sglang"
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def bind_head_ops(head: LMHead, *, tp_group: dist.ProcessGroup) -> None:
    """Bind head operations for rows SGLang's logits processor already selected.

    Registered parameters remain unchanged. Log-softmax is outside this call path.
    """
    table = OpTable()
    tp = tp_group.size()
    head.tp_group = tp_group
    head.site = head.slots.site = "head"
    head.slots.head = table.bind("logprobs.head", site="head.head",
                                 inputs={"tp": tp, "boundary_out_dtype": "fp32"}, **head_selection(head))
    head.slots.lm_head_slice = engine_resolution("logprobs.lm_head_slice", SLICE_IMPL,
                                               lm_head_slice_sampled_rows, provider=PROVIDER)
    head.slots.tp_copy = _identity("collectives.tp_copy", tp=tp, side="engine", sp=False)


def decoder_layer_index(site: str) -> int:
    """The global decoder row of a bound site, which SGLang's KV pool maps to its attention buffers."""
    match = _LAYER.search(site + ".")
    if match is None:
        raise BindingError(f"{site}: cannot read the decoder layer index SGLang's KV pool is keyed by")
    return int(match.group(1))


def _gqa_integration():
    from isoexec.ops._dispatch import backend_module

    return backend_module("gqa", "integration")  # the trainer's arch-selected paged core; no reference fallback


def bind_attention_cores(body: fx.GraphModule, *, step: Callable[[], StepState], page_size: int) -> list[int]:
    """Bind every Attention core to SGLang's paged KV pool; returns the decoder rows bound."""
    from sglang.srt.layers.radix_attention import RadixAttention

    layers = []
    for site, module in executed_modules(body, prefix="body"):
        if not isinstance(module, Attention):
            continue
        index = decoder_layer_index(site)
        # The descriptor names the layer to SGLang's pool; its forward is never called.
        descriptor = RadixAttention(module.heads_local, module.head_dim, float(module.scale), module.kv_heads_local,
                                    layer_id=index, prefix=f"{site}.core")
        module.add_module("core", descriptor)
        module.slots.core = engine_resolution("attention.core.gqa", _gqa_integration().PAGED_IMPL,
                                              _paged_core(descriptor, step, page_size), provider=PROVIDER)
        layers.append(index)
    return layers


def cp_global(x: torch.Tensor, state: StepState) -> torch.Tensor:
    """Prefill CP: this rank's zigzag rows -> the batch's global token order (a byte gather)."""
    from sglang.srt.layers.cp.utils import cp_materialize_global_token_order

    return cp_materialize_global_token_order(x, state.forward_batch)


def cp_local(global_out: torch.Tensor, local_rows: int, state: StepState) -> torch.Tensor:
    """Prefill CP: keep this rank's zigzag rows of a global-order result, zero-padding to its local length."""
    from sglang.srt.layers.cp.base import get_cp_strategy

    index = get_cp_strategy().local_q_indices(global_out.shape[0], state.forward_batch).to(global_out.device)
    out = global_out.new_zeros((local_rows, *global_out.shape[1:]))
    out[: index.numel()] = global_out.index_select(0, index)
    return out


def _dcp_kv(rows: torch.Tensor, head_slice: slice, plan) -> torch.Tensor:
    """Decode CP: every key of the step in global order, for this rank's own kv heads, as dense pages."""
    # Each sender owns different tokens but stores the whole DCP group's heads.
    # Slice only after gathering, so every receiver selects its own heads from
    # every token owner (not that owner's head slice).
    local = rows.index_select(0, plan.rows)
    dense = local.new_zeros((plan.total, *local.shape[1:]))
    dense[plan.dest_owned] = local
    gathered = plan.group.all_gather(dense.unsqueeze(0), dim=0)  # [dcp, total, H, D]
    owner = plan.owner.clamp(min=0)
    return gathered[owner, torch.arange(plan.total, device=owner.device)][:, head_slice].contiguous()


def _paged_core(descriptor, step: Callable[[], StepState], page_size: int):
    hq, hk, dim, scale = descriptor.tp_q_head_num, descriptor.tp_k_head_num, descriptor.qk_head_dim, descriptor.scaling
    dv = descriptor.v_head_dim
    integration = _gqa_integration()

    def core(q, k, v, cu_seqlens, max_seqlen, scale_arg):
        del cu_seqlens, max_seqlen, scale_arg  # The step state carries this forward's request geometry.
        state = step()
        local_rows = q.shape[0]
        if state.cp_prefill:
            # Every CP rank attends over the whole batch exactly as one rank would, and writes all KV.
            q, k, v = cp_global(q, state), cp_global(k, state), cp_global(v, state)
        count = q.shape[0]
        query, key, value = q.reshape(count, hq, dim), k.reshape(count, hk, dim), v.reshape(count, hk, dv)
        if key.dtype != torch.bfloat16:
            raise BindingError(f"SGLang KV writes require bf16 keys, got {key.dtype}")
        pool, plan = state.kv_pool, state.dcp
        if plan is None:
            pool.set_kv_buffer(descriptor, state.write_loc, key, value)
        else:
            # The pool holds the DCP group's union of kv heads; each rank keeps only the tokens it owns.
            pool.set_kv_buffer(descriptor, state.write_loc, plan.group.all_gather(key, dim=1),
                               plan.group.all_gather(value, dim=1), dcp_kv_mask=plan.write_mask)
        k_rows, v_rows = pool.get_key_buffer(descriptor.layer_id), pool.get_value_buffer(descriptor.layer_id)
        if k_rows.ndim != 3 or k_rows.dtype != torch.bfloat16:
            raise BindingError(f"layer {descriptor.layer_id}: expected bf16 NHD KV rows, got "
                               f"{tuple(k_rows.shape)} {k_rows.dtype}")
        if plan is not None:
            own = slice(plan.rank * hk, (plan.rank + 1) * hk)
            k_rows, v_rows = _dcp_kv(k_rows, own, plan), _dcp_kv(v_rows, own, plan)
        out = q.new_empty((count, hq, dv))
        integration.paged_core(
            query, k_rows.reshape(-1, page_size, hk, dim), v_rows.reshape(-1, page_size, hk, dv),
            cu_seqlens_q=state.cu_q, seqused_k=state.seq_lens, block_table=state.block_table,
            max_seqlen_q=state.max_q, max_seqlen_k=state.max_k, scale=float(scale), out=out,
        )
        return cp_local(out, local_rows, state) if state.cp_prefill else out

    return core


def state_bytes_per_row(module: GDN) -> int:
    """Bytes one GDN layer holds per state row with the selected kernel family (0 without one)."""
    from isoexec.ops import gdn
    from isoexec.ops._dispatch import selected

    if selected("gdn") is None:
        return 0
    weight = module.conv_w
    conv_bytes = weight.shape[0] * (weight.shape[-1] - 1) * weight.element_size()
    if recurrent_state_selected():
        return gdn.state_row_bytes(num_v_heads=module.value_heads_local, head_v_dim=module.value_head_dim,
                                   head_k_dim=module.key_head_dim) + conv_bytes
    return module.value_heads_local * int(gdn.ops.record_layout()["bytes"]) + conv_bytes


def recurrent_state_selected() -> bool:
    """Whether the selected GDN family is the native recurrent composition (``gdn_recurrent_sm90``: the fused
    recurrence and convolution kernels, with FP32 state indexed by row)."""
    from isoexec.ops._dispatch import selected

    return selected("gdn") == "gdn.gdn_recurrent_sm90"


class GDNStateLayer(nn.Module):
    """One GDN layer's selected state pool (CPR, or the native recurrent state), addressed by SGLang's mamba slot ids.

    SGLang gives every request a mamba slot and, with its radix cache, keeps slots as cached prefix
    states: it copies a slot into a new request on a cache hit, clears a slot for a fresh request and
    names the slot that must receive a state snapshot. The pool has one row per slot (row 0 is
    SGLang's padding slot), so those operations address the rows the bound kernels read. The pool is
    allocated by ``attach`` once SGLang has sized its mamba pool. Pool tensors are non-persistent
    buffers; boundary resync runs inside the decode kernel.
    """

    def __init__(self, module: GDN, *, step: Callable[[], StepState]) -> None:
        super().__init__()
        from isoexec.ops import gdn

        gdn.refuse_incompatible_flags()
        self._defer_ab = gdn.defer_ab
        self._step = step
        self.row_bytes = state_bytes_per_row(module)
        self.capacity = 0
        self._pool = None
        self._track_state: tuple[torch.Tensor, ...] = ()

        # The recurrent family is row-addressed by construction (build_row_pool); CPR's pool is its state pool.
        builder = gdn.build_row_pool if recurrent_state_selected() else gdn.build_state_pool

        def build(capacity: int):
            return builder(
                max_num_seqs=capacity, slot_map_hint=capacity + 1, chunk_size=int(gdn.fla_chunk_size()),
                on_alloc=self._register_pool_tensor,
                conv_weight=module.conv_w.squeeze(1), conv_bias=None, A_log=module.A_log, dt_bias=module.dt_bias,
                num_k_heads=module.key_heads_local, head_k_dim=module.key_head_dim,
                num_v_heads=module.value_heads_local, head_v_dim=module.value_head_dim,
                activation="silu", dtype=module.conv_w.dtype, device=module.conv_w.device,
            )

        self._build = build  # a closure: the GDN module owns this layer and must not become its child

    def attach(self, capacity: int) -> None:
        """Allocate the pool with one row per SGLang mamba slot (``capacity`` slots plus its padding slot)."""
        if self._pool is not None:
            raise BindingError("the GDN state pool is already attached")
        pool = self._build(capacity)
        if not hasattr(pool, "prefill_rows"):
            raise BindingError(f"{type(pool).__name__} has no row-addressed state API; SglangModel needs a GDN "
                               "family that provides prefill_rows / decode_rows / row_state")
        self.capacity, self._pool = capacity, pool
        conv_state, records = pool.row_state()
        # The track copy moves whole rows; eight-byte words when the record allows it.
        wide = records.dtype == torch.uint8 and records.shape[-1] % 8 == 0 and records.is_contiguous()
        self._track_state = (conv_state, records.view(torch.int64) if wide else records)

    def rows(self) -> tuple[torch.Tensor, ...]:
        """The pool's per-row tensors ``[capacity + 1, ...]``."""
        if self._pool is None:
            raise BindingError("GDN state pools are attached after SGLang allocates its memory pools; none yet")
        return self._pool.row_state()

    def _register_pool_tensor(self, name: str, tensor: torch.Tensor) -> None:
        self.register_buffer("cpr_" + name.lstrip("_"), tensor, persistent=False)

    def pool_bytes(self) -> int:
        seen, total = set(), 0
        for buffer in self.buffers():
            key = buffer.untyped_storage().data_ptr()
            if key not in seen:
                seen.add(key)
                total += buffer.untyped_storage().nbytes()
        return total

    @torch.no_grad()
    def forward(self, q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, *, conv_weight, cu_seqlens_cpu=None):
        """Run the pool over this step's requests with the module's current weights."""
        del cu_seqlens, cu_seqlens_cpu  # The step state carries request boundaries.
        state = self._step()
        pool = self._pool
        if pool is None:
            raise BindingError("GDN state pools are attached after SGLang allocates its memory pools; none yet")
        if state.gdn_rows is None:
            raise BindingError("SGLang runs no linear-attention backend, so GDN layers have no state rows")
        pool.conv_weight = conv_weight.squeeze(1)
        pool.A_log, pool.dt_bias = A_log, dt_bias
        mixed = torch.cat((q.flatten(1), k.flatten(1), v.flatten(1)), dim=-1)
        local_rows = mixed.shape[0]
        if state.cp_prefill:
            # The recurrence and its convolution read whole sequences: every CP rank scans the global
            # stream and keeps the full state, so later (unsplit) decode continues from it.
            mixed, alpha, beta = cp_global(mixed, state), cp_global(alpha, state), cp_global(beta, state)
        if not self._defer_ab(pool):
            alpha, beta = alpha.contiguous(), beta.contiguous()
        if state.mode == "decode":
            decode_kw = ({"slot_in": state.gdn_slot_in}
                         if getattr(pool, "accepts_decode_slot_in", False) else {})
            out = pool.decode_rows(state.gdn_rows, mixed, alpha, beta, **decode_kw)
            if state.track_mask is not None:
                self._track_decode(state)
            return out
        out = self._prefill(pool, state, mixed, alpha, beta)
        return cp_local(out, local_rows, state) if state.cp_prefill else out

    def _track_decode(self, state: StepState) -> None:
        """Copy the rows SGLang tracks this step to their track rows, after the step updated them.

        SGLang's own masked row copy (one launch, no host read), so it runs inside a captured graph.
        """
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import track_mamba_states_if_needed

        conv_state, records = self._track_state
        track_mamba_states_if_needed(conv_state, records, state.gdn_rows, state.track_mask, state.track_rows,
                                     state.batch_size, check_freed_slots=True)

    @staticmethod
    def _prefill(pool, state: StepState, mixed, alpha, beta):
        rows, plan = state.gdn_rows, state.prefill_plan
        if plan is None:
            # No request is tracked this step: one launch over the pack.
            has = state.has_prefix
            return pool.prefill_rows(mixed, alpha, beta, state.cu_q, state.cu_q_list, conv_rows=rows, has=has,
                                     slot_in=torch.where(has, rows, torch.full_like(rows, -1)), slot_out=rows)
        out = pool.prefill_rows(mixed, alpha, beta, plan.cu, plan.cu_host, conv_rows=plan.conv_rows, has=plan.has,
                                slot_in=plan.slot_in, slot_out=plan.slot_out)
        conv_state, records = pool.row_state()
        conv_state[plan.tracked_track] = conv_state[plan.tracked_own]
        if plan.final_own.numel():
            records[plan.final_track] = records[plan.final_own]
        if plan.tail_tokens is None:
            return out
        tail = plan.tail_tokens
        tail_out = pool.prefill_rows(
            mixed.index_select(0, tail), alpha.index_select(0, tail), beta.index_select(0, tail),
            plan.tail_cu, plan.tail_cu_host, conv_rows=plan.tail_own, has=torch.ones_like(plan.tail_own, dtype=torch.bool),
            slot_in=plan.tail_track, slot_out=plan.tail_own)
        return out.index_copy_(0, tail, tail_out)


class SlotState:
    """The GDN rows as a state SGLang carries through its mamba slot lifecycle.

    Registered with ``MambaPool.register_slot_state``: SGLang calls these wherever it clears a slot,
    copies one (a radix-cache hit, on the forward stream) or moves one to and from the host.
    """

    def __init__(self, layers: list[GDNStateLayer]) -> None:
        self._layers = layers

    def _tensors(self):
        for layer in self._layers:
            yield from layer.rows()

    def reset_slots(self, indices: torch.Tensor) -> None:
        index = indices.to(torch.int64)
        for tensor in self._tensors():
            tensor.index_fill_(0, index, 0)  # an all-zero row is the fresh state

    def copy_slots(self, src_index: torch.Tensor, dst_index: torch.Tensor) -> None:
        src, dst = src_index.to(torch.int64), dst_index.to(torch.int64)
        for tensor in self._tensors():
            tensor[dst] = tensor[src]

    def get_cpu_slots(self, indices: torch.Tensor) -> list[torch.Tensor]:
        return [tensor[indices].to("cpu") for tensor in self._tensors()]

    def load_cpu_slots(self, data: list[torch.Tensor], indices: torch.Tensor) -> None:
        for tensor, saved in zip(self._tensors(), data, strict=True):
            tensor[indices] = saved.to(tensor.device)

    def iter_transfer_state_entries(self):
        raise BindingError("SglangModel's GDN state is not transferred between engines (no PD disaggregation)")


def bind_gdn_cores(body: fx.GraphModule, *, step: Callable[[], StepState]) -> list[GDNStateLayer]:
    """Bind every GDN core and its convolution to the selected family's pool addressed by SGLang's mamba slots."""
    table = OpTable()
    layers = []
    for site, module in executed_modules(body, prefix="body"):
        if not isinstance(module, GDN):
            continue
        layer = GDNStateLayer(module, step=step)
        module.add_module("core", layer)
        module.attach_core(gdn_core_resolution(site, partial(layer, conv_weight=module.conv_w),
                                               table=table, provider=PROVIDER))
        layers.append(layer)
    return layers
