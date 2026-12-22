"""slime's Megatron actor with the native trainer model, weight source and pre-update gates.

slime keeps its rollout, loss, batching, training schedule, optimizer and native weight transport.
This actor replaces the model owner, supplies the weight source, holds the reference model's weights
for slime's KL loss, scores sampled tokens with the model-owned logprob operation (``scoring``),
compares the engine's reported log-probabilities and, when asked, its full-vocabulary rows with the
independent log-prob pass before the update, checks gradient buffers before the optimizer, finishes
parameter writes after it, and writes machine-readable receipts under ``args.isoexec["gate_dir"]``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from slime.backends.megatron_utils.actor import MegatronTrainRayActor


class GateStream:
    """The native weight source as one update round streams it.

    With verification, the round streams the source twice: the engine copies on the first pass and
    compares the applied Parameter bytes on the second, over the same transport. Faults for the
    negative checks act here on every trainer rank alike.
    """

    def __init__(self, source, *, verify: bool, fault: str | None) -> None:
        self.source, self.verify, self.fault = source, verify, fault

    @property
    def metadata(self):
        return self.source.metadata

    def iter_full(self):
        for _ in range(2 if self.verify else 1):
            for index, (name, tensor) in enumerate(self.source.iter_full()):
                if self.fault == "drop_weight" and index == 0:
                    continue
                if self.fault == "stop_mid_round" and index == 1:
                    raise RuntimeError("injected fault: weight update stopped mid-round")
                yield name, tensor


class LiveWeights:
    """slime's ``TensorBackuper`` for the native trainer: the live Parameters are the actor's copy.

    slime backs up the actor after every update and restores it around reference forwards. The native
    weight source streams the live Parameters, so while the actor is loaded it needs no host copy (14.3B
    parameters per DP replica for the MoE fixture). ``backup("ref")`` copies the live Parameters to pinned
    host memory. ``restore("ref")`` moves the actor's values out to host memory and writes the reference
    in place; ``restore("actor")`` writes the actor's values back. Every write is followed by a comparison
    of the live bytes' sums with the sums recorded when that copy was made.
    """

    def __init__(self, parameters, *, offload_train=False) -> None:
        self._parameters = parameters  # () -> the model's Parameters, in one order
        self._offload_train = offload_train
        self._actor_shards = {}
        self._tags: list[str] = []
        self._host: dict[str, tuple[list[torch.Tensor], torch.Tensor]] = {}
        self.loaded = "actor"
        self.live_valid = True  # False after a sleep that dropped the live bytes (DDP buffers without host backup)

    @property
    def backup_tags(self) -> list[str]:
        return list(self._tags)

    @torch.no_grad()
    def _copy_out(self, tag: str) -> None:
        from .megatron import bit_sums

        live = [parameter.detach() for parameter in self._parameters()]
        copies = self._host[tag][0] if tag in self._host else [
            torch.empty_like(tensor, device="cpu", pin_memory=tensor.is_cuda) for tensor in live]
        for copy, tensor in zip(copies, live, strict=True):
            copy.copy_(tensor, non_blocking=True)
        self._host[tag] = (copies, bit_sums(live))

    @torch.no_grad()
    def _copy_in(self, tag: str) -> None:
        from .megatron import bit_sums

        copies, sums = self._host[tag]
        live = [parameter.detach() for parameter in self._parameters()]
        for tensor, copy in zip(live, copies, strict=True):
            tensor.copy_(copy, non_blocking=True)
        if not torch.equal(bit_sums(live), sums):
            raise RuntimeError(f"the Parameters written for {tag!r} are not the bytes recorded for it")

    def backup(self, tag: str) -> None:
        if tag not in ("actor", "ref"):
            raise ValueError(f"the IsoExec slime actor keeps no {tag!r} weights")
        if self.loaded != "actor":
            raise RuntimeError(f"the {self.loaded!r} weights are loaded; only the actor's live Parameters are recorded")
        if tag == "ref" or self._offload_train:
            self._copy_out(tag)
            if tag == "actor":
                self._actor_shards = {id(p): buf for p, buf in zip(
                    self._parameters(), self._host[tag][0], strict=True)}
        if tag not in self._tags:
            self._tags.append(tag)

    def restore(self, tag: str) -> None:
        if tag not in self._tags:
            raise ValueError(f"no {tag!r} weights were recorded")
        if tag == self.loaded:
            if not self.live_valid:
                self._copy_in(tag)
                self.live_valid = True
            return
        if not self.live_valid:
            raise RuntimeError("the live Parameters were dropped by a sleep and not restored")
        if tag == "ref":
            self._copy_out("actor")
        self._copy_in(tag)
        self.loaded = tag

    def read_offloaded_parameter(self, parameter):
        return self._actor_shards[id(parameter)].to(parameter.device, non_blocking=True)

    def get(self, tag: str):
        raise RuntimeError("no host copy of the actor weights: the native weight source streams live Parameters")


def engine_receipt(answer) -> dict[str, Any]:
    """One engine's weight-update receipt from its ``get_weights_by_name`` answer.

    With attention DP, SGLang answers once per DP rank; each answer already holds every engine rank's
    receipt (the model gathers over the whole engine), so they must agree.
    """
    parts = answer if answer and isinstance(answer[0], list) else [answer]
    receipts = [json.loads(bytes(part)) for part in parts]
    if any(receipt != receipts[0] for receipt in receipts):
        raise RuntimeError("attention-DP ranks of one engine returned different weight-update receipts")
    return receipts[0]


def _write(settings: dict[str, Any], name: str, payload: dict[str, Any]) -> None:
    path = Path(settings["gate_dir"]) / name
    path.write_text(json.dumps(payload, sort_keys=True, indent=1, default=str), encoding="utf-8")
    print(f"ISOEXEC_SLIME_RECEIPT {name} " + json.dumps(payload, sort_keys=True, default=str), flush=True)


class IsoExecMegatronTrainRayActor(MegatronTrainRayActor):
    """The slime actor whose model, optimizer and weight source are IsoExec's native ones."""

    def init(self, args, role, with_ref: bool = False, with_opd_teacher: bool = False):
        if with_opd_teacher:
            raise ValueError("the IsoExec slime actor has no teacher model")
        from slime.backends.megatron_utils import actor as host

        from .megatron import native_stage

        original = host.TensorBackuper
        host.TensorBackuper = lambda source_getter: LiveWeights(
            lambda: list(native_stage(self.model).parameters()), offload_train=args.offload_train)
        try:
            return super().init(args, role, with_ref, with_opd_teacher)
        finally:
            host.TensorBackuper = original

    def sleep(self) -> None:
        """Pause the trainer. DDP buffers allocated without a host backup lose their bytes here; the next
        ``restore("actor")`` rewrites the Parameters from the actor's pinned copy and checks their sums."""
        out = super().sleep()
        if not all(getattr(chunk, "buffer_host_backup", True) for chunk in self.model):
            backuper = self.weights_backuper
            if backuper.loaded != "actor" or "actor" not in backuper._host:
                raise RuntimeError("a sleep without DDP buffer backup needs the actor's recorded host copy")
            backuper.live_valid = False
        return out

    def load_other_checkpoint(self, model_tag: str, path: str) -> None:
        """Record the reference model: the checkpoint this trainer was built from (``prepare_args`` refuses
        any other ``--ref-load``). No update has run, so the live Parameters are its weights."""
        del path
        self.weights_backuper.backup(model_tag)

    def initialize_model_and_optimizer(self, args, role: str):
        from .megatron import initialize_model_and_optimizer

        self._successful_steps = 0
        self._syncs = 0
        self._rollout_id = None
        self._grad_receipt = None
        self._fingerprints = None
        self._reference_log_probs = None
        out = initialize_model_and_optimizer(args, role)
        from .scoring import bind

        bind(out[0])  # slime's loss and log-prob pass score with the native head from here on
        return out

    def create_weight_updater(self):
        from isoexec.runtimes.megatron.weight_source import MegatronWeightSource
        from slime.backends.megatron_utils.update_weight import create_weight_updater

        settings = self.args.isoexec
        if getattr(self.args, "offload_train", False):
            # The trainer's live parameter pages are unmapped during colocated sync.
            self._weight_source = MegatronWeightSource(
                self.model, torch.bfloat16, read_parameter=self.weights_backuper.read_offloaded_parameter)
        else:
            self._weight_source = MegatronWeightSource(self.model, torch.bfloat16)
        # The first metadata read gathers across PP. Every rank must participate,
        # before rank 0 alone reads it to write the sync receipt.
        self._weight_metadata = self._weight_source.metadata
        stream = GateStream(self._weight_source, verify=settings["verify_weights"], fault=settings["fault"])
        return create_weight_updater(
            self.args, self.model, weights_getter=lambda: self.weights_backuper.get("actor"),
            model_name=type(self.hf_config).__name__.lower(), quantization_config=None, weight_source=stream,
        )

    # -- optimizer --------------------------------------------------------------------------------

    def before_optimizer_step(self, optimizer, model) -> None:
        from .megatron import gradient_receipt, parameter_fingerprints

        inject = self.args.isoexec["fault"] == "nonfinite_grad"
        self._grad_receipt = gradient_receipt(model, inject_nonfinite=inject)
        self._fingerprints = parameter_fingerprints(model)

    def after_optimizer_step(self, optimizer, model, grad_norm) -> None:
        from isoexec.runtimes.megatron.optimizer import finish_native_optimizer_step

        from .megatron import parameter_fingerprints

        finish_native_optimizer_step(model)
        self._successful_steps += 1
        # Fingerprints taken before the step; a collision can only hide a change, never invent one.
        names = [name for chunk in model for name, _ in chunk.named_parameters()]
        differs = (parameter_fingerprints(model) != self._fingerprints).tolist()
        changed = [name for name, moved in zip(names, differs, strict=True) if moved]
        totals = torch.tensor([len(changed)], dtype=torch.long)
        dist.all_reduce(totals, group=_gloo())
        _write(self.args.isoexec, f"optimizer_step{self._successful_steps}.rank{dist.get_rank()}.json", {
            "rollout_id": self._rollout_id, "successful_steps": self._successful_steps,
            "grad_norm": float(grad_norm) if grad_norm is not None else None,
            "gradients": self._grad_receipt, "changed_parameters_local": len(changed),
            "changed_parameters_all_ranks": int(totals.item()), "changed_examples": changed[:8],
        })
        if int(totals.item()) == 0:
            raise RuntimeError("the optimizer step changed no parameter bytes on any rank")

    # -- rollout consumption ----------------------------------------------------------------------

    def train(self, rollout_id: int, rollout_data_ref, external_data=None):
        self._rollout_id = rollout_id
        return super().train(rollout_id, rollout_data_ref, external_data=external_data)

    def train_actor(self, rollout_id: int, rollout_data, external_data=None) -> None:
        limit = self.args.isoexec["max_optimizer_steps"]
        if limit is not None and self._successful_steps >= limit:
            # A probe rollout: the same independent forward and comparison, and no update.
            from slime.backends.megatron_utils.data import get_data_iterator

            self.compute_log_prob(get_data_iterator(rollout_data), rollout_data["num_microbatches"])
            return
        super().train_actor(rollout_id, rollout_data, external_data=external_data)
        if limit is not None and self._successful_steps > limit:
            raise RuntimeError(f"{self._successful_steps} optimizer steps ran; the configured limit is {limit}")

    def compute_log_prob(self, data_iterator, num_microbatches, store_prefix: str = "",
                         use_rollout_top_p_replay: bool = True):
        out = self._log_prob_pass(data_iterator, num_microbatches, store_prefix, use_rollout_top_p_replay)
        if store_prefix == "ref_":
            self._reference_log_probs = out.get("ref_log_probs", [])
        elif not store_prefix:
            reference, self._reference_log_probs = self._reference_log_probs, None
            if reference is not None and self._successful_steps == 0:
                self._compare_reference_with_actor(reference, out.get("log_probs", []))
            self._compare_rollout_with_actor(data_iterator[0].rollout_data.get("rollout_log_probs"),
                                             out.get("log_probs", []))
        return out

    def _compare_rollout_with_actor(self, reported, actor) -> None:
        """The engine's reported log-probability of every sampled token against this pass's, bit for bit.

        The engines served the weights this pass runs on, and both values come from one logprob recipe
        (``runtimes.sglang.sampler_logprobs`` and ``scoring``), so a difference is a divergence between the
        two models. Every rank reports; the pass's output exists on the last PP stage, once per TP rank.
        The receipt is written for every rollout. The pass refuses on a difference only with
        ``--isoexec-full-logprobs``, like the full-row comparison.
        """
        from .megatron import bits

        if reported is None:
            return  # the rollout carried no engine log-probabilities (every rank sees the same keys)
        pairs = list(zip(reported, actor, strict=True)) if actor else []
        counts = torch.zeros(2, dtype=torch.int64)
        largest = torch.zeros(1, dtype=torch.float64)
        for engine, trainer in pairs:
            counts[0] += trainer.numel()
            if engine.shape != trainer.shape or engine.dtype != trainer.dtype:
                counts[1] += trainer.numel()
                largest[0] = float("inf")
            elif trainer.numel():
                counts[1] += int((bits(engine) != bits(trainer)).sum())
                largest[0] = max(float(largest[0]), float((engine.double() - trainer.double()).abs().max()))
        dist.all_reduce(counts, group=_gloo())
        dist.all_reduce(largest, op=dist.ReduceOp.MAX, group=_gloo())
        elements, different = counts.tolist()
        if dist.get_rank() == 0:
            _write(self.args.isoexec, f"sampled_logprob_rollout{self._rollout_id}.json", {
                "rollout_id": self._rollout_id, "successful_steps_before": self._successful_steps,
                "log_prob_elements": elements, "different": different, "max_abs_diff": float(largest[0]),
            })
        if self.args.isoexec["full_logprobs"] and (different or not elements):
            raise RuntimeError(f"the engine's sampled-token log-probabilities differ from the trainer's before the "
                               f"update: {different} of {elements} elements")

    def _compare_reference_with_actor(self, reference, actor) -> None:
        """Until the first update the actor's weights are the reference's, so the two passes over the same
        microbatches must return the same bits. A difference is a wrong reference copy or forward."""
        from .megatron import bits

        counts = torch.zeros(2, dtype=torch.int64)
        for ref, act in zip(reference, actor, strict=True):
            same_layout = ref.shape == act.shape and ref.dtype == act.dtype
            counts[0] += ref.numel()
            counts[1] += int((bits(ref) != bits(act)).sum()) if same_layout else ref.numel()
        dist.all_reduce(counts, group=_gloo())
        elements, different = counts.tolist()
        if dist.get_rank() == 0:
            _write(self.args.isoexec, f"reference_rollout{self._rollout_id}.json",
                   {"rollout_id": self._rollout_id, "log_prob_elements": elements, "different": different})
        if different or not elements:
            raise RuntimeError(f"before the first update the reference pass must equal the actor pass: "
                               f"{different} of {elements} log-prob elements differ")

    def _log_prob_pass(self, data_iterator, num_microbatches, store_prefix: str, use_rollout_top_p_replay: bool):
        settings = self.args.isoexec
        if store_prefix or not settings["full_logprobs"]:
            return super().compute_log_prob(data_iterator, num_microbatches, store_prefix=store_prefix,
                                            use_rollout_top_p_replay=use_rollout_top_p_replay)
        from slime.backends.megatron_utils.loss import get_log_probs_and_entropy
        from slime.backends.megatron_utils.model import forward_only

        from .prescore import PrescorePass, compare_microbatch, finish_pass, row_identities

        iterator = data_iterator[0]
        data = iterator.rollout_data
        rows, samples = data.get("rollout_full_logprobs"), data["sample_indices"]
        if rows is None:
            raise RuntimeError("full comparison is on but the rollout carried no full logprob rows")
        state = PrescorePass(temperature=float(self.args.rollout_temperature), vocab=int(rows[0].shape[-1]),
                             flip_bit=settings["fault"] == "flip_full_logprob_bit")
        versions = data.get("weight_versions") or [[] for _ in samples]
        # Every rank states its DP owner's rows, including stages that never see logits.
        for index, sample in enumerate(samples):
            state.input_rows.extend(row_identities(data["tokens"][index].cpu(), data["response_lengths"][index],
                                                   sample))
            state.weight_versions.update(str(v) for v in versions[index])
            if {str(v) for v in versions[index]} != {str(self.weight_updater.weight_version)}:
                state.version_failures.append({"sample": sample, "versions": versions[index],
                                               "expected": str(self.weight_updater.weight_version)})

        def compare_then_score(logits, **kwargs):
            local = iterator.micro_batch_indices[iterator.offset - 1]
            compare_microbatch(
                state, logits, samples=[samples[i] for i in local], tokens=[data["tokens"][i] for i in local],
                total_lengths=kwargs["total_lengths"], response_lengths=kwargs["response_lengths"],
                engine_rows=[rows[i] for i in local], weight_versions=[[str(v) for v in versions[i]] for i in local],
            )
            return get_log_probs_and_entropy(logits, **kwargs)

        from slime.observability.timer import timer

        with timer("log_probs"):
            out = forward_only(compare_then_score, self.args, self.model, data_iterator, num_microbatches,
                               store_prefix="", use_rollout_top_p_replay=use_rollout_top_p_replay)
        receipt = finish_pass(state, step=0 if self._rollout_id is None else self._rollout_id)
        if dist.get_rank() == 0:
            _write(settings, f"full_logprob_rollout{self._rollout_id}.json", {
                "rollout_id": self._rollout_id, "successful_steps_before": self._successful_steps, **receipt,
            })
        return out

    # -- weight sync ------------------------------------------------------------------------------

    def update_weights(self) -> None:
        if self.weights_backuper.loaded != "actor":
            raise RuntimeError(f"the {self.weights_backuper.loaded!r} weights are loaded; a sync streams the actor's")
        super().update_weights()
        self._syncs += 1
        settings = self.args.isoexec
        if dist.get_rank() != 0:
            return
        import ray

        from isoexec.runtimes.sglang.model import WEIGHT_RECEIPT_NAME

        metadata = self._weight_metadata
        payload = {
            "sync": self._syncs, "weight_version": str(self.weight_updater.weight_version),
            "successful_steps": self._successful_steps, "verify_weights": settings["verify_weights"],
            "source": {"parameters": len(metadata),
                       "bytes": sum(torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
                                    for _, dtype, shape in metadata)},
        }
        if settings["verify_weights"]:
            engines = ray.get(self.rollout_manager.get_updatable_engines_and_lock.remote())[0]
            answers = ray.get([engine.get_weights_by_name.remote(WEIGHT_RECEIPT_NAME, 1 << 24) for engine in engines])
            payload["engines"] = [engine_receipt(answer) for answer in answers if answer is not None]
            versions = ray.get([engine.get_weight_version.remote() for engine in engines])
            payload["engine_versions"] = [version for version in versions if version is not None]
        _write(settings, f"weights_sync{self._syncs}.json", payload)


def _gloo():
    from slime.utils.distributed_utils import get_gloo_group

    return get_gloo_group()


__all__ = ["GateStream", "IsoExecMegatronTrainRayActor", "engine_receipt"]
