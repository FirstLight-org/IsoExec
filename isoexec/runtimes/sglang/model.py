"""SGLang native runtime model built from an IsoExec stage definition.

``SglangModel`` interface:
- owns an isolated FX GraphModule split into body and head
- binds inference ops, SGLang's paged KV pool and GDN state addressed by SGLang's mamba slots
- materializes states (allocating parameters/buffers, loading weights)
- exposes SGLang's model interface: ``forward(input_ids, positions, forward_batch)`` and ``load_weights``
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn

from isoexec.compiler.partition import StageDefinition
from isoexec.compiler.realization.graph import clone_graph_module
from isoexec.compiler.realization.pp import prepare_pipeline_graph, uses_mrope
from isoexec.compiler.realization.storage import allocate_tensors
from isoexec.compiler.realization.tp import global_shape, set_local_dims, shard_parameter_shapes, slice_weight
from isoexec.compiler.realization.weights import load_weights
from isoexec.nn import Attention, Embedding, MoE
from isoexec.runtimes.engine_ops import BindingError, gather_vocab
from isoexec.storage import attach_packed_experts, attach_packed_proj, prepare_packed_storage, refresh_packed_storage

# The component binding and the body/head split are the engine-side ones the vLLM runtime defines; neither
# module imports vLLM.
from isoexec.runtimes.vllm._binding import bind_body_ops, has_placement_bound, placement_from_groups
from isoexec.runtimes.vllm._definition import _split_body_and_head

from ._binding import bind_attention_cores, bind_gdn_cores, bind_head_ops
from ._inputs import StepState, sequence_context, step_state

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from isoexec.compiler.source import ModelSource

#: ``customized_info`` key carrying one packed float32 full-vocabulary row per generated token.
FULL_LOGPROBS_KEY = "full_logprobs"
#: ``get_weights_by_name`` name that returns the last weight-update round's receipt.
WEIGHT_RECEIPT_NAME = "isoexec.weight_update_receipt"


def _allocate_engine_tensors(model: nn.Module, device: torch.device) -> None:
    """Allocate held experts once inside SGLang's weight pool, before loading checkpoint bytes."""
    from isoexec.ops.mm.packed_proj import engine_proj_banks
    from isoexec.ops.moe import materialize_meta_experts

    body = model.get_submodule("body")
    before = set(body.parameters())
    cast(Callable[[nn.Module, torch.device], int], materialize_meta_experts)(body, device)
    packed = set(body.parameters()) - before
    allocate_tensors(model, device=device, preallocated=packed,
                     parameter_banks=engine_proj_banks(body, claimed=packed))


def _head_stand_in():
    from .logits import HeadStandIn

    return HeadStandIn()


class _ContextParallelBody:
    """``model.model`` for SGLang's prefill-CP runner: the body over this rank's zigzag rows."""

    def __init__(self, owner: SglangModel) -> None:
        self._owner = owner

    def __call__(self, input_ids, positions, forward_batch, input_embeds=None, pp_proxy_tensors=None, **kwargs):
        if kwargs:
            raise BindingError(f"SglangModel's CP body takes no extra inputs, got {sorted(kwargs)}")
        return self._owner.run_body(input_ids, positions, forward_batch, input_embeds=input_embeds,
                                    pp_proxy_tensors=pp_proxy_tensors, cp_prefill=True)


def _dp_token_bound(forward_batch) -> int | None:
    """The largest attention-DP rank's token count in this batch, or None without attention DP."""
    counts = getattr(forward_batch, "global_num_tokens_cpu", None)
    return int(max(counts)) if counts else None


def _registered_name(name: str) -> str:
    """Qualify a stage graph name by ``body`` or ``head`` as ``SglangModel`` registers it."""
    return name if name.startswith("head.") else f"body.{name}"


class SglangModel(nn.Module):
    """An isolated SGLang native runtime stage with allocated TP-local state.

    Construction clones ``definition.module``, splits it into body and head, shards meta shapes to
    this TP rank, allocates on the current CUDA device and binds engine ops. Logical names and the
    native weight-update lifecycle match ``VllmModel``: body names gain ``body.``, the final stage's
    LMHead registers as ``head``.

    Attention cores write SGLang's paged KV pool through its own ``set_kv_buffer`` and run the
    trainer's arch-selected paged kernel over it. GDN cores own one state pool per layer with one row
    per SGLang mamba slot, registered as a slot state of SGLang's mamba pool: its radix cache, chunked
    prefill and slot lifecycle then carry the rows the bound kernels read. SGLang's unused native
    conv/SSM tensors have zero layers and allocate zero state bytes.

    Args:
        definition: Local stage definition containing the source graph.
        source: Author package supplying checkpoint conversions.
        hf_config: Root HF configuration for weight conversion.
        text_config: The config SGLang's logits processor reads (vocabulary size).
        stage_layers: This PP stage's [first, last) decoder rows, published as ``start_layer``/``end_layer``.
        settings: ``page_size``, ``score_temperature``, ``full_logprobs`` and ``verify_weight_updates``.
    """

    def __init__(
        self,
        definition: StageDefinition,
        *,
        source: ModelSource,
        hf_config: PretrainedConfig,
        text_config: Any,
        stage_layers: tuple[int, int],
        settings: dict[str, Any],
    ) -> None:
        if any(not parameter.is_meta for parameter in definition.module.parameters()):
            raise ValueError("SglangModel construction requires meta parameters")
        from sglang.srt.distributed.parallel_state import (
            get_attn_tp_group,
            get_moe_ep_group,
            get_pp_group,
            get_world_group,
        )
        from sglang.srt.runtime_context import get_parallel

        super().__init__()
        self.source = source
        self.hf_config = hf_config
        self.settings = dict(settings)
        # The attention-TP group: equal to the TP group unless prefill CP splits it. Every TP collective
        # of this model must run among ranks holding the same tokens, which prefill CP ranks do not.
        tp, pp = get_attn_tp_group(), get_pp_group()
        self._tp_group, self._tp_cpu_group = tp.device_group, tp.cpu_group
        # Weight-update RPCs reach the whole engine, including every PP and CP rank.
        self._weight_update_cpu_group = get_world_group().cpu_group
        self._pp = pp
        self.start_layer, self.end_layer = stage_layers
        if tp.world_size > 1:
            from isoexec.ops.collectives.pik_tp_invariant import select_engine_transport

            self.pik_transport_intent = select_engine_transport("ENGINE")

        graph_module = clone_graph_module(definition.module)
        self.body, self.head = _split_body_and_head(graph_module)
        if pp.world_size > 1:
            prepare_pipeline_graph(self.body)
        if has_placement_bound(self.body):
            raise ValueError("SglangModel serves model packages built from isoexec.nn components only; this "
                             "package binds its own components by placement")
        has_moe = any(isinstance(module, MoE) for module in self.body.modules())
        parallel = get_parallel()
        ep_group = None
        if parallel.moe_ep_size > 1:
            if not has_moe:
                raise ValueError("SglangModel with ep_size > 1 requires MoE layers")
            if parallel.moe_tp_size != 1:
                raise ValueError(f"SglangModel EP holds whole experts: moe_tp_size must be 1, got {parallel.moe_tp_size}")
            ep = get_moe_ep_group()
            if not set(tp.ranks) <= set(ep.ranks):
                # The dispatch shard: attention-TP ranks hold the same tokens and each dispatches its slice.
                raise ValueError(f"SglangModel EP needs the attention-TP ranks {tp.ranks} inside the EP group {ep.ranks}")
            if pp.world_size > 1:
                raise ValueError("SglangModel EP is served at PP1 only")
            ep_group = ep.device_group
        self._ep_size = 1 if ep_group is None else ep_group.size()
        # Expert tensors are whole on their owner under EP (ETP=1); otherwise they split over TP.
        self._etp_size = 1 if self._ep_size > 1 else None
        placement = (placement_from_groups(tp_group=self._tp_group, pp_group=pp.device_group, ep_group=ep_group)
                     if has_moe else None)
        self._pruned_experts: frozenset[str] = frozenset()
        if placement is not None and placement.ep.size > 1:
            # Keep only this rank's experts before allocation; their global keys stay unchanged.
            before = {name for name, _ in self.body.named_parameters(remove_duplicate=False)}
            for module in self.body.modules():
                if isinstance(module, MoE):
                    module.narrow_held(placement, site="body")
            after = {name for name, _ in self.body.named_parameters(remove_duplicate=False)}
            self._pruned_experts = frozenset(before - after)
        shard_parameter_shapes(self, tp_size=tp.world_size, side="engine", etp_size=self._etp_size)
        set_local_dims(self, tp_size=tp.world_size)
        device = torch.device("cuda", torch.cuda.current_device())
        # SGLang sizes its KV and state pools from the device memory left after loading. The steps before this
        # leave freed blocks in the allocator's cache, and a tensor carved out of one keeps the whole block
        # reserved; members packed after allocation do the same to the segments they shared. So the cache goes
        # back to the device first, and packed projection sites are allocated as their packed buffers.
        torch.cuda.empty_cache()
        _allocate_engine_tensors(self, device)
        bind_body_ops(self.body, tp_group=self._tp_group, placement=placement)
        # Residual join + pre-norm pairs run as one fused kernel: the same pass, on the same captured graph,
        # as the trainer and the vLLM engine (bit-identical), before CUDA graph capture records the launches.
        from isoexec.compiler.realization.fusion import fuse_residual_norms

        self.fused_residual_norms = fuse_residual_norms(self.body)
        # Attention-DP peers that serve no request this step still enter every EP exchange (IDLE batches).
        # They run the MoE calls in the body graph's execution order, which fixes the exchange order.
        self._moe_layers = tuple(
            self.body.get_submodule(str(node.target)) for node in self.body.graph.nodes
            if node.op == "call_module" and isinstance(self.body.get_submodule(str(node.target)), MoE)
        ) if self._ep_size > 1 else ()
        if self._ep_size > 1 and not self._moe_layers:
            raise BindingError("SglangModel EP found no MoE call in the body graph to replay on IDLE batches")
        self._ep_bound: int | None = None
        if self._ep_size > 1:
            from isoexec.ops.moe.expert_parallel import set_engine_token_bound

            set_engine_token_bound(self._ep_token_bound)
        if self.head is not None:
            bind_head_ops(self.head, tp_group=self._tp_group)
        attach_packed_experts(self.body)
        attach_packed_proj(self.body)
        prepare_packed_storage(self.body)
        self._step: StepState | None = None
        self.page_size = int(self.settings["page_size"])
        self.attention_layers = bind_attention_cores(self.body, step=self._require_step, page_size=self.page_size)
        self.gdn_layers = bind_gdn_cores(self.body, step=self._require_step)
        self.training = self.body.training
        self._mrope = uses_mrope(self.body)
        self._embedding_name = next(
            (str(node.target) for node in self.body.graph.nodes
             if node.op == "call_module" and isinstance(self.body.get_submodule(str(node.target)), Embedding)),
            None,
        )
        # Experts other EP ranks own are skipped by name, like other stages' parameters.
        self._remote_parameters = definition.remote_parameters | self._pruned_experts
        self._parameter_aliases = dict(definition.parameter_aliases)
        self._remote_updates = frozenset(_registered_name(name) for name in self._remote_parameters)
        self._update_aliases = {_registered_name(name): _registered_name(local)
                                for name, local in definition.parameter_aliases.items()}
        self._loaded_weights: set[nn.Parameter] | None = None
        self._verified_weights: set[nn.Parameter] = set()
        self._compared_bytes = 0
        self._weight_update_failed = False
        self.weight_receipt: dict[str, Any] | None = None
        self._logits_processor = None
        self._vocab_size = int(text_config.vocab_size)
        if self.head is not None:
            from .logits import logits_processor

            self._logits_processor = logits_processor(text_config, self._head_logits)
        # SGLang's prefill-CP runner calls model.model / logits_processor / lm_head / pp_group directly.
        self.lm_head = _head_stand_in()
        self.pp_group = pp
        object.__setattr__(self, "model", _ContextParallelBody(self))
        from sglang.srt.runtime_context import get_parallel

        if get_parallel().attn_dcp_size > 1:
            dcp = get_parallel().attn_dcp_size
            for module in self.body.modules():
                if isinstance(module, Attention) and module.kv_heads % tp.world_size:
                    raise ValueError(f"decode CP needs kv heads ({module.kv_heads}) divisible by TP={tp.world_size}: "
                                     f"each rank must hold distinct kv heads the DCP group of {dcp} can gather")
        self.score_temperature = float(self.settings.get("score_temperature", 1.0))
        if not self.score_temperature > 0:
            raise ValueError("score_temperature must be positive")

    # -- forward ------------------------------------------------------------------------------------

    def _require_step(self) -> StepState:
        if self._step is None:
            raise BindingError("a bound SglangModel core ran outside SglangModel.forward")
        return self._step

    def get_input_embeddings(self) -> nn.Module:
        if self._embedding_name is None:
            raise ValueError("Only the first PP stage embeds token IDs")
        return self.body.get_submodule(self._embedding_name)

    @property
    def logits_processor(self):
        """SGLang's prefill-CP runner calls the processor directly after gathering the body output."""
        return self._logits_processor

    def prepare_cp_inputs(self, forward_batch, **kwargs):
        """Prefill CP inputs: token IDs only (the body embeds); SGLang shards them and the positions."""
        extra = {} if kwargs.get("pp_proxy_tensors") is None else {"pp_proxy_tensors": kwargs["pp_proxy_tensors"]}
        return None, forward_batch.positions, extra

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch, input_embeds=None,
                pp_proxy_tensors=None, **kwargs):
        """Run the body for one SGLang batch and return logits output, or PP proxy tensors on a nonfinal stage."""
        if kwargs.get("get_embedding"):
            raise BindingError("SglangModel serves token generation only: no embeddings")
        if forward_batch.forward_mode.is_idle():
            return self._idle(forward_batch)
        hidden = self.run_body(input_ids, positions, forward_batch, input_embeds=input_embeds,
                               pp_proxy_tensors=pp_proxy_tensors, cp_prefill=False)
        if self.head is None:
            return hidden
        return self._logits_processor(input_ids, hidden, self.lm_head, forward_batch)

    @torch.no_grad()
    def run_body(self, input_ids, positions, forward_batch, *, input_embeds, pp_proxy_tensors, cp_prefill: bool):
        """Body forward on this rank's tokens; under prefill CP those are its zigzag rows."""
        if self._loaded_weights is not None or self._weight_update_failed:
            raise BindingError("SglangModel cannot forward with an unfinished or failed weight update")
        if input_embeds is not None:
            raise BindingError("SglangModel embeds its own token IDs: no input_embeds")
        first = self._embedding_name is not None
        # SGLang's decode-graph capture hands every PP rank proxy buffers; the first stage embeds its own
        # token IDs and ignores them, as SGLang's models do.
        if not first and pp_proxy_tensors is None:
            raise BindingError("SglangModel: a later PP stage takes pp_proxy_tensors")
        self._step = state = step_state(forward_batch, page_size=self.page_size, cp_prefill=cp_prefill)
        self._ep_bound = _dp_token_bound(forward_batch)
        incoming = None if first or self._pp.world_size == 1 else pp_proxy_tensors["hidden_states"]
        padded = int(positions.shape[-1])
        if not cp_prefill and padded > state.tokens:
            # Attention-DP padding rows past the requests' tokens (step_state): run the requests' tokens and
            # return zero rows for the padding, so the output keeps the batch's padded length.
            positions = positions[..., :state.tokens]
            input_ids = None if input_ids is None else input_ids[:state.tokens]
            incoming = None if incoming is None else incoming[:state.tokens]
        try:
            seq = sequence_context(state, input_ids if first else None, positions, mrope=self._mrope)
            if self._pp.world_size == 1:
                hidden = self.body(input_ids=seq.input_ids, seq=seq)
            else:
                hidden = self.body(input_ids=seq.input_ids, seq=seq, hidden_states=incoming)
        finally:
            self._step = None
            self._ep_bound = None
        if not cp_prefill and hidden.shape[0] < padded:
            hidden = torch.cat([hidden, hidden.new_zeros(padded - hidden.shape[0], *hidden.shape[1:])])
        if self.head is None:
            from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

            return PPProxyTensors({"hidden_states": hidden})
        return hidden

    @torch.no_grad()
    def _idle(self, forward_batch):
        """An attention-DP rank with no request this step: join every EP exchange its peers run, emit no rows.

        Each MoE call takes one zero token, in body execution order, and its output is discarded. The
        peers' token bound sizes the same static dispatch blocks they send.
        """
        if self._loaded_weights is not None or self._weight_update_failed:
            raise BindingError("SglangModel cannot forward with an unfinished or failed weight update")
        if self.head is None:
            raise BindingError("SglangModel serves IDLE batches at PP1 only")
        device = torch.device("cuda", torch.cuda.current_device())
        if self._moe_layers:
            self._ep_bound = _dp_token_bound(forward_batch)
            try:
                for module in self._moe_layers:
                    module(torch.zeros(1, int(module.router.weight.shape[-1]), dtype=torch.bfloat16, device=device),
                           None)
            finally:
                self._ep_bound = None
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        return LogitsProcessorOutput(next_token_logits=torch.empty(0, self._vocab_size, dtype=torch.float32,
                                                                   device=device))

    # -- GDN state rows ------------------------------------------------------------------------------

    def state_bytes_per_slot(self) -> int:
        """Bytes this stage's GDN layers hold per SGLang mamba slot, for SGLang's memory sizing."""
        return sum(layer.row_bytes for layer in self.gdn_layers)

    def attach_state_pools(self, req_to_token_pool) -> None:
        """Allocate the GDN pools at SGLang's mamba pool size and join its slot lifecycle.

        ``patches`` calls it once SGLang has allocated its memory pools, before any forward. SGLang then
        clears, copies and snapshots these rows wherever it does so for its own mamba state.
        """
        if not self.gdn_layers:
            return
        mamba = getattr(req_to_token_pool, "mamba_pool", None)
        if mamba is None:
            raise BindingError(f"GDN layers need SGLang's hybrid request pool with a mamba pool, got "
                               f"{type(req_to_token_pool).__name__}")
        if getattr(req_to_token_pool, "mamba_v2p_table", None) is not None:
            raise BindingError("SglangModel addresses GDN rows by physical mamba slots: the unified memory pool "
                               "(virtual slot ids) is not served")
        if getattr(req_to_token_pool, "mamba_ckpt_pool", None) is not None:
            raise BindingError("SglangModel keeps cached GDN states in its own rows: int8 mamba checkpoints are "
                               "not served")
        for layer in self.gdn_layers:
            layer.attach(int(mamba.size))
        from ._binding import SlotState

        mamba.register_slot_state(SlotState(self.gdn_layers))
        print(f"[ISOEXEC-SGLANG] GDN state attached: {len(self.gdn_layers)} layers x {int(mamba.size) + 1} rows, "
              f"{self.state_bytes_per_slot()} bytes per slot, {sum(layer.pool_bytes() for layer in self.gdn_layers)} "
              "bytes allocated", flush=True)

    def _ep_token_bound(self, tokens: int) -> int:
        """The most tokens any EP peer feeds this MoE call, so every peer sizes the same static blocks.

        Eager attention-DP batches carry each DP rank's count; graph replays pad every DP rank to one
        batch size, so this call's own count is the bound.
        """
        return tokens if self._ep_bound is None else max(tokens, self._ep_bound)

    def _head_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """FP32 logits of the rows SGLang's logits processor selected, gathered across TP and trimmed."""
        hidden_states = self.head.slots.lm_head_slice(hidden_states)
        logits = self.head.head_output(hidden_states)
        if self._tp_group.size() > 1:
            logits = gather_vocab(logits, self._tp_group, out_dtype=torch.float32)
        return self.head.trim_to_vocab(logits.to(torch.float32))

    def observe_logits(self, logits_output) -> None:
        """Attach full rows to SGLang's logits output; ``patches`` calls it before ``ModelRunner.sample``.

        It runs outside any captured graph, after eager forwards and graph replays alike, and before the
        sampler divides the logits in place.
        """
        if self.head is None or not self.settings.get("full_logprobs"):
            return
        logits = logits_output.next_token_logits
        if logits is None or logits.shape[0] == 0:
            return
        logits_output.customized_info = {FULL_LOGPROBS_KEY: self._full_rows(logits)}

    def _full_rows(self, logits: torch.Tensor) -> list[str]:
        """One packed float32 row per request: the engine's full logprob producer at the scoring temperature.

        Computed before SGLang's sampler, which divides the logits in place. Rows are observation only;
        token selection keeps SGLang's own path. The logprobs the sampler reports are bound separately
        (``sampler_logprobs.bind_sampler_logprobs``).
        """
        from isoexec.integrations.full_distribution import pack_full_row
        from isoexec.ops.logprobs import full_logprobs

        temperature = torch.tensor(self.score_temperature, dtype=torch.float32, device=logits.device)
        rows = full_logprobs(logits.contiguous(), src_dtype=logits.dtype,
                             temperature=None if self.score_temperature == 1.0 else temperature)
        if rows is None:
            raise BindingError("the selected logprobs provider declined the full-row request; refusing to fall back")
        host = rows.detach().to("cpu").numpy()
        return [pack_full_row(host[index]) for index in range(host.shape[0])]

    # -- weights ------------------------------------------------------------------------------------

    def start_weight_update(self) -> None:
        """Begin one native update using registered logical names; a failed update may be replaced."""
        if self._loaded_weights is not None and not self._weight_update_failed:
            raise ValueError("A weight update is already active")
        self._loaded_weights = set()
        self._verified_weights = set()
        self._compared_bytes = 0
        self._weight_update_failed = False

    def finish_weight_update(self) -> dict[str, Any]:
        """Finish after every registered Parameter was received (and, when verifying, compared again).

        Refreshes packed storage, then checks that every packed site still aliases its member
        Parameters, so the bytes compared are the bytes forward reads. Failure leaves the update
        active; copied weights are not rolled back. Returns this rank's receipt.
        """
        if self._loaded_weights is None:
            raise ValueError("No weight update is active")
        if self._weight_update_failed:
            raise ValueError("Weight update failed; start a complete replacement update")
        names = dict(self.named_parameters())
        missing = sorted(name for name, parameter in names.items() if parameter not in self._loaded_weights)
        unverified = sorted(name for name, parameter in names.items() if parameter not in self._verified_weights)
        try:
            if missing:
                raise ValueError(f"Weight update is missing parameters: {missing}")
            verify = bool(self.settings.get("verify_weight_updates"))
            if verify and unverified:
                raise ValueError(f"Weight update did not compare applied bytes of parameters: {unverified}")
            refresh_packed_storage(self.body)
            packed = self._packed_sites()
            stale = [site for site, (ok, _) in packed.items() if not ok]
            if stale:
                raise ValueError(f"Packed storage no longer aliases its parameters: "
                                 f"{ {site: packed[site][1] for site in stale} }")
        except BaseException:
            self._weight_update_failed = True
            raise
        self._loaded_weights = None
        tp = self._tp_group
        self.weight_receipt = {
            "rank": torch.distributed.get_rank(self._weight_update_cpu_group),
            "world_size": torch.distributed.get_world_size(self._weight_update_cpu_group),
            "tp_rank": tp.rank(), "tp_size": tp.size(), "pp_rank": self._pp.rank_in_group,
            "ep_size": self._ep_size, "pruned_experts": len(self._pruned_experts),
            "stage_layers": [self.start_layer, self.end_layer],
            "parameters": len(names), "parameter_bytes": sum(p.numel() * p.element_size() for p in names.values()),
            "verified_parameters": len(names) - len(unverified) if verify else 0,
            "compared_bytes": self._compared_bytes, "packed_sites": len(packed),
        }
        return self.weight_receipt

    def _packed_sites(self) -> dict[str, tuple[bool, str]]:
        """Alias verdicts of every packed projection and expert site this stage owns."""
        from isoexec.ops.mm import packed_proj
        from isoexec.ops.moe.shared import packed_experts

        out = {}
        for name, module in self.body.named_modules():
            if packed_proj._state(module) is not None:
                out[f"proj:{name}"] = packed_proj.check_module(module)
            if packed_experts._state(module) is not None:
                out[f"experts:{name}"] = packed_experts.check_layer(module)
        return out

    @torch.no_grad()
    def _load_parameter_updates(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if self._weight_update_failed:
            raise ValueError("Weight update failed; start a complete replacement update")
        names = set()
        try:
            for logical_name, tensor in weights:
                if logical_name in self._remote_updates:
                    continue
                local_name = self._update_aliases.get(logical_name, logical_name)
                try:
                    parameter = self.get_parameter(local_name)
                except AttributeError as error:
                    raise ValueError(f"{logical_name}: logical name is not registered") from error
                self._copy_parameter_update(local_name, parameter, tensor)
                names.add(local_name)
        except BaseException:
            self._weight_update_failed = True
            raise
        return names

    def _copy_parameter_update(self, logical_name: str, parameter: nn.Parameter, tensor: torch.Tensor) -> None:
        """Copy this rank's slice of a full logical tensor; a repeat compares it against the live Parameter."""
        tp = self._tp_group
        expected = global_shape(self, logical_name, parameter, tp_size=tp.size(), side="engine",
                                etp_size=self._etp_size)
        if tensor.is_meta or tuple(tensor.shape) != expected or tensor.dtype != parameter.dtype:
            raise ValueError(f"{logical_name}: update requires the full tensor shape and registered dtype")
        tensor = slice_weight(self, logical_name, tensor, tp_size=tp.size(), tp_rank=tp.rank(), side="engine",
                              etp_size=self._etp_size)
        assert self._loaded_weights is not None
        if parameter in self._loaded_weights:
            # The second appearance in one round reads the destination Parameter itself: the
            # registered storage forward uses, not a transport buffer.
            incoming = tensor.to(device=parameter.device).contiguous().reshape(-1).view(torch.uint8)
            current = parameter.detach().contiguous().reshape(-1).view(torch.uint8)
            if not torch.equal(incoming, current):
                raise ValueError(f"{logical_name}: applied bytes differ from the source tensor")
            self._verified_weights.add(parameter)
            self._compared_bytes += incoming.numel()
        else:
            parameter.copy_(tensor)
            self._loaded_weights.add(parameter)
            if os.environ.get("ISOEXEC_SGLANG_FAULT") == "corrupt_applied_weight" and len(self._loaded_weights) == 1:
                # Negative check: one destination byte changes after its copy; the comparison pass must refuse.
                parameter.detach().reshape(-1).view(torch.uint8)[0] ^= 1

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load HF checkpoint weights at startup, or logical names during a native update.

        The startup load must cover every registered Parameter. Native updates receive full tensors
        with matching dtypes; with PP, names cover every stage and only local Parameters are written.
        """
        if self._loaded_weights is not None:
            return self._load_parameter_updates(weights)
        stage = nn.Module()
        stage._parameters, stage._buffers = self.body._parameters, self.body._buffers
        stage._modules = {**self.body._modules, **({"head": self.head} if self.head is not None else {})}
        tp = self._tp_group
        logical = load_weights(stage, weights, source=self.source, hf_config=self.hf_config,
                               tp_size=tp.size(), tp_rank=tp.rank(), side="engine",
                               remote=self._remote_parameters, aliases=self._parameter_aliases,
                               etp_size=self._etp_size)
        loaded = {self.get_parameter(_registered_name(name)) for name in logical}
        missing = sorted(name for name, parameter in self.named_parameters() if parameter not in loaded)
        if missing:
            raise ValueError(f"Initial checkpoint is missing model parameters: {missing}")
        refresh_packed_storage(self.body)
        return {_registered_name(name) for name in logical}

    def get_weights_by_name(self, name: str, truncate_size: int = 100, tp_size: int = 1):
        """Return the last round's receipts from every engine rank as JSON bytes.

        SGLang's metadata RPC is the host's existing read path to the model; only this name is served.
        """
        import json

        if name != WEIGHT_RECEIPT_NAME:
            raise ValueError(f"SglangModel serves get_weights_by_name only for {WEIGHT_RECEIPT_NAME!r}")
        group = self._weight_update_cpu_group
        receipts = [None] * torch.distributed.get_world_size(group)
        torch.distributed.all_gather_object(receipts, self.weight_receipt, group=group)
        raw = json.dumps({"ranks": receipts}, sort_keys=True).encode()
        if len(raw) > truncate_size:
            raise ValueError(f"truncate_size={truncate_size} is below the receipt length {len(raw)}")
        return list(raw)

    def describe(self) -> dict[str, Any]:
        return {
            "stage_layers": [self.start_layer, self.end_layer],
            "attention_layers": list(self.attention_layers),
            "gdn_layers": len(self.gdn_layers),
            "gdn_state_bytes_per_slot": self.state_bytes_per_slot(),
            "page_size": self.page_size,
            "score_temperature": self.score_temperature,
            "full_logprobs": bool(self.settings.get("full_logprobs")),
            "verify_weight_updates": bool(self.settings.get("verify_weight_updates")),
        }
