"""Connect SGLang's weight-update session to the native model's round lifecycle.

SGLang 0.5.23 requires every tensor or distributed load to run between ``begin_weight_update`` and
``end_weight_update``. Opening the session starts the model's update; closing it runs the model's
coverage, applied-byte and packed-storage checks, and a refused round answers ``success=False`` so
the host keeps generation paused. ``ModelRunner.sample`` first lets the model attach full logprob rows,
outside any captured graph, and the runner's sampler reports the logprobs of the model's own producer
(``sampler_logprobs``). With engine PP, weight requests reach every stage before any stage enters
the world agreement, each stage reads its own serialized bucket, and full logprob rows travel from the
last stage to the first. Installed in each scheduler process when the model is built.

GDN state: SGLang sizes its mamba slots from the bound pools' bytes alone. Its unused conv/SSM buffers have
zero native layers, while the model's pools join the slot lifecycle before metadata backends and graph capture.
"""

from __future__ import annotations

_INSTALLED = False


def _serialized_named_tensor_index(parallel, count: int) -> int:
    """Select the producer rank when a PP engine receives one payload per GPU."""
    if parallel.pp_size > 1 and count == parallel.pp_size * parallel.tp_size:
        return parallel.pp_rank * parallel.tp_size + parallel.tp_rank
    return parallel.tp_rank


def _models(manager, selector: str):
    return [runner.model for _, runner in manager._select_runners(selector)]


def _agree(model, error: str | None) -> str | None:
    """Every engine rank must reach the same verdict before the host is answered."""
    import torch

    group = getattr(model, "_weight_update_cpu_group", None)
    if group is None or torch.distributed.get_world_size(group) == 1:
        return error
    verdicts = [None] * torch.distributed.get_world_size(group)
    torch.distributed.all_gather_object(verdicts, error, group=group)
    failures = [f"rank{rank}: {item}" for rank, item in enumerate(verdicts) if item is not None]
    return "; ".join(failures) or None


def _relay_pp_weight_requests(scheduler_cls, request_types) -> None:
    """Relay weight requests before callbacks that synchronize all pipeline stages.

    SGLang's PP loop normally dispatches in ingest_requests(), then relays the
    returned list. A world collective in that dispatch would wait for stages
    still receiving the list. Use the existing asynchronous PP send early and
    suppress its later duplicate; keep its work alive until the loop commits it.
    """
    process = scheduler_cls.process_input_requests
    send = scheduler_cls._pp_send_pyobj_to_next_stage

    def process_input_requests(self, recv_reqs):
        if (self.pp_group.world_size > 1 and not self.pp_group.is_last_rank
                and any(isinstance(req, request_types) for req in recv_reqs)):
            self._pp_commit_comm_work(self.send_req_work)
            self.send_req_work = send(self, recv_reqs, async_send=True)
            self._isoexec_pp_weight_requests = recv_reqs
        return process(self, recv_reqs)

    def send_requests(self, data, async_send=False):
        forwarded = getattr(self, "_isoexec_pp_weight_requests", None)
        if forwarded is not None and data is forwarded:
            del self._isoexec_pp_weight_requests
            # The PP loop has just committed and cleared send_req_work.
            return []
        return send(self, data, async_send=async_send)

    scheduler_cls.process_input_requests = process_input_requests
    scheduler_cls._pp_send_pyobj_to_next_stage = send_requests


def _relay_pp_full_logprobs(scheduler_cls, logits_output_cls) -> None:
    """Carry the model's full rows from the last PP stage to the first."""
    import torch

    key = "isoexec_full_logprobs"
    prepare = scheduler_cls._pp_prepare_tensor_dict
    receive = scheduler_cls._pp_prep_batch_result

    def prepare_tensor_dict(self, result, batch):
        tensor_dict = prepare(self, result, batch)
        info = None if result.logits_output is None else result.logits_output.customized_info
        rows = None if info is None else info.get("full_logprobs")
        if rows is None:
            return tensor_dict
        if not isinstance(rows, list) or len(rows) != len(batch.reqs) or not rows:
            raise ValueError("PP full_logprobs must have one row per request")
        encoded = [row.encode("ascii") for row in rows]
        width = len(encoded[0])
        if width == 0 or any(len(row) != width for row in encoded):
            raise ValueError("PP full_logprobs rows must have one nonempty width")
        tensor_dict[key] = torch.frombuffer(bytearray(b"".join(encoded)), dtype=torch.uint8).reshape(
            len(rows), width
        ).to(tensor_dict["next_token_ids"].device)
        return tensor_dict

    def prep_batch_result(self, batch, mb_metadata, pp_outputs):
        packed = pp_outputs.tensors.pop(key, None)
        result = receive(self, batch, mb_metadata, pp_outputs)
        if packed is None:
            return result
        if packed.dtype != torch.uint8 or packed.ndim != 2 or packed.shape[0] != len(batch.reqs):
            raise ValueError("PP full_logprobs tensor has the wrong dtype or shape")
        width = packed.shape[1]
        blob = packed.to("cpu").contiguous().numpy().tobytes()
        rows = [blob[start : start + width].decode("ascii") for start in range(0, len(blob), width)]
        logits_output = result.logits_output
        if logits_output is None:
            logits_output = logits_output_cls(next_token_logits=None)
            result.logits_output = logits_output
        info = logits_output.customized_info or {}
        if "full_logprobs" in info:
            raise ValueError("PP full_logprobs already exists on the first stage")
        logits_output.customized_info = {**info, "full_logprobs": rows}
        return result

    scheduler_cls._pp_prepare_tensor_dict = prepare_tensor_dict
    scheduler_cls._pp_prep_batch_result = prep_batch_result


def _packed_weight_buffers(model) -> set[str]:
    """Skip only verified, nonpersistent aliases that are already restored with the weights."""
    from isoexec.ops.mm import packed_proj
    from isoexec.ops.moe.shared import packed_experts

    aliases = set()
    for prefix, module in model.named_modules():
        prefix = prefix + "." if prefix else ""
        projection = packed_proj._state(module)
        if projection is not None and packed_proj.check_module(module)[0]:
            if projection.bufname in module._non_persistent_buffers_set:
                aliases.add(prefix + projection.bufname)
        experts = packed_experts._state(module)
        if experts is not None and packed_experts.check_layer(module)[0]:
            for role, _, _ in packed_experts._ROLES:
                if experts[role].buffer_name in module._non_persistent_buffers_set:
                    aliases.add(prefix + experts[role].buffer_name)
    return aliases


def _offload_static_state(export):
    """Keep SGLang's buffer snapshot off the GPU while the trainer owns the device.

    SGLang 0.5.23 clones every named buffer on its current device, including the
    packed buffers that alias the model's expert weights. Its restore already
    copies by name into the original storage, so only the snapshot has to move.
    """
    from .model import SglangModel

    def export_static_state(model):
        if not isinstance(model, SglangModel):
            return export(model)
        aliases = _packed_weight_buffers(model)
        return {"buffers": [(name, buffer.detach().to("cpu", copy=True))
                            for name, buffer in model.named_buffers() if name not in aliases]}

    return export_static_state


def _safe_tensor_update(update):
    """Return a native model's load error before SGLang's TP barrier."""
    def update_weights_from_tensor(self, *args, **kwargs):
        try:
            return update(self, *args, **kwargs)
        except Exception as exc:  # every TP rank must reach the manager's barrier
            model = self.get_model()
            if not hasattr(model, "start_weight_update"):
                raise
            model._weight_update_failed = True
            return False, f"{type(exc).__name__}: {exc}"

    return update_weights_from_tensor


def _unscaled_bytes(runner, stage_bytes: int) -> int:
    """This PP stage's bytes per slot in the whole-model terms SGLang multiplies by a stage's layer share.

    SGLang's share is the largest stage's fraction of the mamba layers, at least ``1 / pp_size``, so
    ``stage_bytes * pp_size`` never reserves less than this stage holds.
    """
    return stage_bytes * runner.pp_group.world_size


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.io_struct import (
        BeginWeightUpdateReqInput,
        BeginWeightUpdateReqOutput,
        DestroyWeightsUpdateGroupReqInput,
        EndWeightUpdateReqInput,
        EndWeightUpdateReqOutput,
        GetWeightsByNameReqInput,
        InitWeightsUpdateGroupReqInput,
        UpdateWeightsFromDistributedReqInput,
        UpdateWeightsFromDistributedReqOutput,
        UpdateWeightsFromTensorReqInput,
        UpdateWeightsFromTensorReqOutput,
    )
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components import weight_updater as scheduler_weights
    from sglang.srt.managers.tp_worker import BaseTpWorker
    from sglang.srt.model_executor.model_runner_components.weight_updater import WeightUpdater
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.utils import MultiprocessingSerializer
    from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

    _relay_pp_weight_requests(Scheduler, (
        BeginWeightUpdateReqInput, EndWeightUpdateReqInput, GetWeightsByNameReqInput,
        InitWeightsUpdateGroupReqInput, DestroyWeightsUpdateGroupReqInput,
        UpdateWeightsFromTensorReqInput, UpdateWeightsFromDistributedReqInput,
    ))
    _relay_pp_full_logprobs(Scheduler, LogitsProcessorOutput)
    WeightUpdater.update_weights_from_tensor = _safe_tensor_update(WeightUpdater.update_weights_from_tensor)

    def deserialize_own_rank(self, payload):
        # slime sends one serialized bucket per colocated GPU. SGLang reads entry tp_rank, so a later PP
        # stage would open the first stage's CUDA IPC handles again and never its own; as SGLang notes,
        # that breaks producer-side IPC refcounting, and the producers keep every streamed bucket.
        monkey_patch_torch_reductions()
        index = _serialized_named_tensor_index(get_parallel(), len(payload))
        return MultiprocessingSerializer.deserialize(payload[index])

    BaseTpWorker.deserialize_own_rank = deserialize_own_rank
    scheduler_weights._export_static_state = _offload_static_state(scheduler_weights._export_static_state)
    SchedulerWeightUpdaterManager = scheduler_weights.SchedulerWeightUpdaterManager
    begin, end = SchedulerWeightUpdaterManager.begin_weight_update, SchedulerWeightUpdaterManager.end_weight_update

    def begin_weight_update(self, recv_req):
        out = begin(self, recv_req)
        error = None if out.success else out.message
        for model in _models(self, recv_req.selector):
            if hasattr(model, "start_weight_update"):
                if out.success:
                    try:
                        model.start_weight_update()
                    except Exception as exc:  # noqa: BLE001 -- answered to the host, which stays paused
                        error = f"{type(exc).__name__}: {exc}"
                error = _agree(model, error)
                if error is not None:
                    model._weight_update_failed = True
        return out if error is None else BeginWeightUpdateReqOutput(success=False, message=error)

    def end_weight_update(self, recv_req):
        selector = self._session.selector if self._session is not None else "all"
        out = end(self, recv_req)
        error = None if out.success else out.message
        for model in _models(self, selector):
            if hasattr(model, "finish_weight_update"):
                if out.success:
                    try:
                        model.finish_weight_update()
                    except Exception as exc:  # noqa: BLE001 -- answered to the host, which stays paused
                        error = f"{type(exc).__name__}: {exc}"
                error = _agree(model, error)
                if error is not None:
                    model._weight_update_failed = True
        return out if error is None else EndWeightUpdateReqOutput(success=False, message=error)

    def checked_update(update, output_cls):
        def update_weights(self, recv_req):
            try:
                out = update(self, recv_req)
            except Exception as exc:  # noqa: BLE001 -- share a load failure with every stage
                out = output_cls(success=False, message=f"{type(exc).__name__}: {exc}")
            error = None if out.success else out.message
            for model in _models(self, recv_req.selector):
                if hasattr(model, "start_weight_update"):
                    # Native handlers synchronize only their TP group. The IPC
                    # sender must retain the chunk until every PP stage copied it.
                    error = _agree(model, error)
                    if error is not None:
                        model._weight_update_failed = True
            return out if error is None else output_cls(success=False, message=error)

        return update_weights

    for name, output_cls in (
        ("update_weights_from_tensor", UpdateWeightsFromTensorReqOutput),
        ("update_weights_from_distributed", UpdateWeightsFromDistributedReqOutput),
    ):
        setattr(SchedulerWeightUpdaterManager, name,
                checked_update(getattr(SchedulerWeightUpdaterManager, name), output_cls))

    from sglang.srt.model_executor.model_runner import ModelRunner

    sample = ModelRunner.sample

    def observed_sample(self, logits_output, forward_batch):
        observe = getattr(self.model, "observe_logits", None)
        if observe is not None:
            observe(logits_output)
        return sample(self, logits_output, forward_batch)

    configurator, post_pool = ModelRunner.init_kv_cache_configurator, ModelRunner._init_post_memory_pool_components

    def init_kv_cache_configurator(self, *args, **kwargs):
        out = configurator(self, *args, **kwargs)
        from .sampler_logprobs import bind_sampler_logprobs
        from .sampling import bind_sampler

        bind_sampler(self)
        bind_sampler_logprobs(self)
        extra = getattr(self.model, "state_bytes_per_slot", None)
        if extra is not None:
            from ._state_pool import configure_state_pool

            configure_state_pool(self, _unscaled_bytes(self, int(extra())))
        return out

    def _init_post_memory_pool_components(self):
        from ._state_pool import finish_state_pool

        finish_state_pool(self)
        attach = getattr(self.model, "attach_state_pools", None)
        if attach is not None:
            attach(self.req_to_token_pool)
        return post_pool(self)

    ModelRunner.init_kv_cache_configurator = init_kv_cache_configurator
    ModelRunner._init_post_memory_pool_components = _init_post_memory_pool_components
    ModelRunner.sample = observed_sample
    SchedulerWeightUpdaterManager.begin_weight_update = begin_weight_update
    SchedulerWeightUpdaterManager.end_weight_update = end_weight_update
    _INSTALLED = True
