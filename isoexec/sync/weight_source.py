"""Stream registered Megatron weights to native vLLM logical names (vLLM's WeightSource contract).

Framework-neutral: the verl and SkyRL integrations both import it from here."""

from __future__ import annotations

from collections.abc import Iterator
from functools import cached_property
from typing import Any

import torch
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

from isoexec.compiler.realization.tp import gather_weight, global_shape, slice_weight
from isoexec.sync.pp_gather import broadcast_stage_stream, stage_schedule
from isoexec.sync import identity
from isoexec.sync.weights import gather_expert_stack, trainer_only
from isoexec.nn import LMHead


class IsoExecWeightSource(WeightSource):
    """A repeatable stream of full tensors from the current registered Parameters.

    ``metadata`` and ``iter_full()`` (vLLM 0.33's WeightSource contract) use the same logical names, order, dtypes and shapes.
    Tied parameters are emitted once. Every model-parallel rank must iterate in
    the same order. A model that states a program identity streams it first (``isoexec.sync.identity``). Each EP-held expert role is streamed as every global expert, in order.
    The caller must finish optimizer writes before transfer begins. Tensors a holder names in ``trainer_only_roles``
    (the BF16 masters of low-bit operands) stay on the trainer.

    Low-bit operands (``weight_operands()``) must hold the export of their current masters before the first tensor
    leaves (``verify``: also re-quantized and compared byte for byte); values derived on use stream as derived.
    """

    def __init__(self, module: Any, dtype: torch.dtype, *, verify: bool = False) -> None:
        from megatron.core.utils import unwrap_model

        from isoexec.runtimes.megatron.model import MegatronModel

        if dtype != torch.bfloat16:
            raise ValueError("IsoExec weight sync requires torch.bfloat16")
        models = unwrap_model(list(module) if isinstance(module, (list, tuple)) else [module])
        if len(models) != 1 or not isinstance(models[0], MegatronModel):
            raise ValueError("IsoExec weight sync requires one native MegatronModel")
        self._module = models[0].graph_module
        self._verify = bool(verify)
        self._groups = models[0].pg_collection
        self._tp_group = self._groups.tp
        self._pp_group = self._groups.pp
        self._head_name = next((str(node.target) for node in self._module.graph.nodes
                                if node.op == "call_module"
                                and isinstance(self._module.get_submodule(str(node.target)), LMHead)), None)
        # The forward program's identity rides first in the stream (from the first PP stage); the engine
        # compares it at every update (isoexec.sync.identity).
        payload = identity.stage_identity(self._module) if self._pp_group.rank() == 0 else None
        self._identity = None if payload is None else identity.encode(payload)

    def _parameters(self) -> Iterator[tuple[str, str, torch.nn.Parameter]]:
        prefix = self._head_name + "." if self._head_name is not None else None
        for logical_name, parameter in self._module.named_parameters():
            # The final stage's PP-tied head replicates the first stage's embedding (Megatron's ``shared`` with
            # ``shared_embedding``). ``shared`` alone does not exclude a tensor: the trainer also sets it on the
            # EP-replicated router and shared expert of every EP rank but the first, only to count them once in the
            # gradient norm, and they stay in every rank's stream (skipping them there would break trainer == engine).
            if getattr(parameter, "shared", False) and getattr(parameter, "shared_embedding", False):
                continue
            # A tensor only the trainer holds is not part of the stream: its holder module names the role in
            # ``trainer_only_roles`` (e.g. the BF16 master of an FP8 tensor whose engines run the streamed
            # operand bytes and register no master).
            if trainer_only(self._module, logical_name):
                continue
            name = ("head." + logical_name.removeprefix(prefix) if prefix and logical_name.startswith(prefix)
                    else "body." + logical_name)
            yield name, logical_name, parameter

    def _local_entries(self) -> list[tuple[str, torch.dtype, tuple[int, ...], str | tuple[str, str, int]]]:
        """Describe this stage's stream with each entry's source: a logical name, or for EP-held experts the
        ``(MoE path, role, global expert)`` row of the stack one gather over the EP group builds."""
        tp_size = self._tp_group.size()
        entries: list = []
        stamp = getattr(self, "_identity", None)
        if stamp is not None:
            entries.append((identity.NAME, stamp.dtype, tuple(stamp.shape), stamp))
        roles = set()
        for name, logical_name, parameter in self._parameters():
            # Megatron marks EP-held experts with allreduce=False; EP-summed replicas (the V4.1 router and shared
            # expert under token-disjoint EP) carry it too but are whole on every rank (``ep_replicated``).
            local = _local_meta(parameter)
            if getattr(parameter, "allreduce", True) or getattr(parameter, "ep_replicated", False):
                entries.append((name, local.dtype,
                                global_shape(self._module, logical_name, local, tp_size=tp_size, side="trainer"),
                                logical_name))
                continue
            moe_path, role = _expert_role(logical_name)
            if (moe_path, role) in roles:
                continue
            roles.add((moe_path, role))
            prefix = name[: len(name) - len(logical_name)]
            # EP>1 holds whole experts (ETP=1), so each global expert has the local shape.
            entries += [(f"{prefix}{moe_path}.experts.{index}.{role}", local.dtype, tuple(local.shape),
                         (moe_path, role, index))
                        for index in range(self._module.get_submodule(moe_path).num_experts)]
        return entries

    def _stage_metadata(self, entries) -> list[list[tuple[str, torch.dtype, tuple[int, ...]]]]:
        local = [(name, dtype, shape) for name, dtype, shape, _ in entries]
        if self._pp_group.size() == 1:
            return [local]
        stages: list = [None] * self._pp_group.size()
        torch.distributed.all_gather_object(stages, local, group=self._pp_group)
        return stages

    @cached_property
    def metadata(self) -> list[ParamMeta]:
        """Describe the complete stream without copying parameter data.

        vLLM 0.33 requires a cached property: engines read it every round, and the stream's names,
        dtypes and shapes are fixed for the model's life. With PP > 1 the first read is a collective
        over the PP group, as before."""
        stages = self._stage_metadata(self._local_entries())
        stage_schedule(stages)  # a name advertised by two stages refuses
        return [ParamMeta(name, dtype, shape) for stage in stages for name, dtype, shape in stage]

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Gather TP shards and EP-held experts, and broadcast each stage's weights from that stage, in metadata
        order on every rank."""
        entries = self._local_entries()
        device = next(self._module.parameters()).device
        self._check_operands()
        verify = self._verify

        def local_stream() -> Iterator[tuple[str, torch.Tensor]]:
            stack, stack_role = None, None
            for name, _, _, source in entries:
                if isinstance(source, torch.Tensor):
                    yield name, source.to(device)
                    continue
                if isinstance(source, str):
                    parameter = _local(self._module.get_parameter(source))
                    full = gather_weight(self._module, source, parameter, tp_group=self._tp_group, side="trainer")
                    if verify:
                        own = slice_weight(self._module, source, full, tp_size=self._tp_group.size(),
                                           tp_rank=self._tp_group.rank(), side="trainer")
                        _same_bytes(name, own, parameter)
                    yield name, full
                    continue
                moe_path, role, index = source
                if stack_role != (moe_path, role):
                    # Each EP rank holds a contiguous ascending expert range, so one gather orders them globally.
                    # A package whose holders are keyed by GLOBAL expert id states the ids: the stack is then
                    # placed by id, and the ranks may hold different numbers of experts (uneven ownership).
                    moe = self._module.get_submodule(moe_path)
                    ids = _held_ids(moe)
                    held = [_local(expert.get_parameter(role)) for expert in _held_experts(moe)]
                    stack = gather_expert_stack(held, self._groups.ep, ids=ids, num_experts=moe.num_experts)
                    stack_role = (moe_path, role)
                    if verify:
                        start = self._groups.ep.rank() * len(held)
                        rows = ids if ids is not None else range(start, start + len(held))
                        for row, local in zip(rows, held):
                            _same_bytes(f"{moe_path}.experts.{row}.{role}", stack[row], local)
                yield name, stack[index]

        if self._pp_group.size() == 1:
            yield from local_stream()
            return
        schedule = stage_schedule(self._stage_metadata(entries))
        for _, name, tensor in broadcast_stage_stream(schedule, local_stream(), group=self._pp_group, device=device):
            yield name, tensor


    def _operands(self) -> list:
        """``(path, registry)`` of the components' low-bit operand registries, in module order."""
        out = []
        for path, module in self._module.named_modules():
            state = getattr(module, "weight_operands", None)
            registry = state() if callable(state) else None
            if registry is not None:
                out.append((path, registry))
        return out

    def _check_operands(self) -> None:
        """Every rank, before the first tensor leaves: its shipped operands are the export of its current masters."""
        found = self._operands()
        if not found:
            return
        from isoexec.ops.quant.deepseek_v41_native.requant import check_current

        paths, registries = zip(*found)
        check_current(registries, paths)
        if self._verify:
            for path, registry in found:
                registry.verify(path)


def _local(parameter: torch.nn.Parameter) -> torch.Tensor:
    """The tensor a stream entry ships for ``parameter``: the Parameter, or the value the trainer derives on use."""
    derived = getattr(parameter, "_isoexec_derived", None)
    return parameter.detach() if derived is None else derived().detach()


def _local_meta(parameter: torch.nn.Parameter) -> torch.Tensor:
    """``_local``'s shape and dtype without deriving it (a meta tensor for a derived value)."""
    derived = getattr(parameter, "_isoexec_derived", None)
    return parameter if derived is None else torch.empty(derived.shape, dtype=derived.dtype, device="meta")


def _same_bytes(name: str, shipped: torch.Tensor, local: torch.Tensor) -> None:
    a = shipped.contiguous().reshape(-1).view(torch.uint8)
    b = local.contiguous().reshape(-1).view(torch.uint8)
    if a.numel() != b.numel() or not torch.equal(a, b):
        raise ValueError(f"WEIGHT_STREAM_MISMATCH: {name}: the gathered tensor's own rows differ from the Parameter "
                         "this rank's forward reads")


def _expert_role(logical_name: str) -> tuple[str, str]:
    """``(MoE path, role)`` of an EP-held expert tensor ``<moe>.experts.<e>.<role>``; the role may be a
    nested name (``w1.weight``)."""
    head, sep, tail = logical_name.rpartition(".experts.")
    index, _, role = tail.partition(".")
    if not sep or not index.isdigit() or not role:
        raise ValueError(f"{logical_name}: an EP-held tensor must be named <moe>.experts.<index>.<role>")
    return head, role


def _held_experts(moe: torch.nn.Module) -> list[torch.nn.Module]:
    """This rank's held expert modules in ascending global expert order. ``held_experts()`` returns the
    modules (``nn.MoE``) or their global ids (a package's own holders, keyed by id under ``experts``)."""
    held = list(moe.held_experts())
    if held and isinstance(held[0], int):
        experts = moe.get_submodule("experts")
        return [experts.get_submodule(str(index)) for index in held]
    return held


def _held_ids(moe: torch.nn.Module) -> list[int] | None:
    """The global ids of this rank's held experts when the package's holders are keyed by them (``held_experts()``
    returns ints, the order of ``_held_experts``); None for holders that state modules (equal contiguous ranges)."""
    held = list(moe.held_experts())
    return [int(index) for index in held] if held and isinstance(held[0], int) else None


__all__ = ["IsoExecWeightSource"]
