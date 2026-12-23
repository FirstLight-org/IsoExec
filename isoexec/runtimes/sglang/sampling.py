"""Skip unit-temperature scaling only on a qualified, sanitized IsoExec sampler.

SGLang's optional ``Sampler._apply_temperature`` hook keeps its preprocessing,
sampling, logprob and RNG paths intact. Older SGLang builds retain their original
division. Metadata hooks mirror request temperatures on the host; no device value
is read by the per-batch predicate.

Raw division by one is not an identity for every FP32 bit pattern: it can quiet
signaling NaNs. The override therefore requires SGLang's own logits sanitizer to
be enabled already. It never enables that setting itself. Startup qualification
also checks the actual device's division on signed zeros, subnormals, normal
exponent boundaries and infinities; a mismatch retains the original division.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache, wraps
from types import MethodType

import torch


def _version(tensor: torch.Tensor) -> int | None:
    try:
        return tensor._version
    except RuntimeError:  # Inference tensors have no version counter.
        return None


def _current_rows(info) -> tuple[bool, ...] | None:
    rows = getattr(info, "_isoexec_unit_temperature_rows", None)
    tensor = getattr(info, "_isoexec_temperature_tensor", None)
    if (not isinstance(rows, tuple) or not all(type(row) is bool for row in rows)
            or not isinstance(tensor, torch.Tensor)
            or tensor is not info.temperatures
            or _version(tensor) is None
            or _version(tensor) != getattr(info, "_isoexec_temperature_version", None)):
        return None
    return rows


def _record_rows(info, rows: tuple[bool, ...] | None) -> None:
    tensor = info.temperatures
    info._isoexec_unit_temperature_rows = rows if rows is not None and len(rows) == tensor.numel() else None
    info._isoexec_temperature_tensor = tensor
    info._isoexec_temperature_version = _version(tensor)


def install_sampling_metadata(metadata_cls=None) -> None:
    """Maintain host row flags through SGLang's existing metadata callbacks.

    Install while constructing the IsoExec model, before graph warmup or requests
    create SamplingBatchInfo instances. The callbacks only add observations;
    Native samplers keep their original arithmetic and methods.
    """
    if metadata_cls is None:
        from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

        metadata_cls = SamplingBatchInfo
    if getattr(metadata_cls.adjusted_from_schedule_batch, "_isoexec_unit_temperature", False):
        return
    created = metadata_cls.adjusted_from_schedule_batch
    filtered = metadata_cls.adjusted_filter_batch
    merged = metadata_cls.adjusted_merge_batch
    filter_batch = metadata_cls.filter_batch
    merge_batch = metadata_cls.merge_batch

    @wraps(filter_batch)
    def observed_filter_batch(self, keep_indices, keep_indices_device):
        # The adjusted callback runs after native indexing replaced the tensor.
        # Establish its provenance before that replacement, not afterwards.
        self._isoexec_temperature_filter_rows = _current_rows(self)
        try:
            return filter_batch(self, keep_indices, keep_indices_device)
        finally:
            del self._isoexec_temperature_filter_rows

    @wraps(merge_batch)
    def observed_merge_batch(self, other):
        self._isoexec_temperature_merge_rows = (_current_rows(self), _current_rows(other))
        try:
            return merge_batch(self, other)
        finally:
            del self._isoexec_temperature_merge_rows

    @wraps(created)
    def adjusted_from_schedule_batch(self, batch, vocab_size):
        out = created(self, batch, vocab_size)
        _record_rows(self, tuple(req.sampling_params.temperature == 1.0 for req in batch.reqs))
        return out

    @wraps(filtered)
    def adjusted_filter_batch(self, keep_indices, keep_indices_device):
        rows = getattr(self, "_isoexec_temperature_filter_rows", None)
        out = filtered(self, keep_indices, keep_indices_device)
        valid = rows is not None and all(type(index) is int and 0 <= index < len(rows) for index in keep_indices)
        _record_rows(self, tuple(rows[index] for index in keep_indices) if valid else None)
        return out

    @wraps(merged)
    def adjusted_merge_batch(self, other):
        left, right = getattr(self, "_isoexec_temperature_merge_rows", (None, None))
        out = merged(self, other)
        _record_rows(self, left + right if left is not None and right is not None else None)
        return out

    adjusted_from_schedule_batch._isoexec_unit_temperature = True
    metadata_cls.adjusted_from_schedule_batch = adjusted_from_schedule_batch
    metadata_cls.adjusted_filter_batch = adjusted_filter_batch
    metadata_cls.adjusted_merge_batch = adjusted_merge_batch
    metadata_cls.filter_batch = observed_filter_batch
    metadata_cls.merge_batch = observed_merge_batch


def _unit_temperatures(info, logits: torch.Tensor) -> bool:
    rows = _current_rows(info)
    temperature = info.temperatures
    return (rows is not None and bool(rows) and all(rows)
            and temperature is getattr(info, "_isoexec_temperature_tensor", None)
            and logits.ndim == 2 and temperature.shape == (logits.shape[0], 1)
            and temperature.dtype == logits.dtype == torch.float32
            and temperature.device == logits.device)


def _qualification_bits() -> list[int]:
    # Four significands at every finite exponent, with both signs. This includes
    # both signed zeros and the smallest/largest positive/negative subnormals.
    bits = [(sign | (exponent << 23) | fraction)
            for sign in (0, 0x80000000) for exponent in range(255)
            for fraction in (0, 1, 0x3fffff, 0x7fffff)]
    return bits + [0x7f800000, 0xff800000]


@lru_cache(None)
def _qualify_division(device: torch.device) -> bool:
    """Startup-only, synchronizing check; never called from the sampler hook."""
    if device.type not in ("cpu", "cuda"):
        return False
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return False
    values = torch.tensor(_qualification_bits(), dtype=torch.int64, device=device).to(torch.int32).view(torch.float32)
    original = values.reshape(2, -1)
    scaled = original.clone().div_(torch.ones((2, 1), device=device, dtype=torch.float32))
    return torch.equal(original.view(torch.int32), scaled.view(torch.int32))


def bind_sampler(runner) -> dict:
    """Bind only this IsoExec runner's sampler; publish its status and counters.

    Call after ModelRunner.load_model (its sampler is created first), before
    requests run. Missing hooks/settings/qualification conservatively keep the
    original sampler. Runtime receipts are attached to the runner and sampler.
    """
    from .model import SglangModel

    previous = getattr(runner, "_isoexec_sampler_temperature_receipt", None)
    if previous is not None:
        return previous
    receipt = {"installed": False, "reason": "", "calls": 0, "skipped": 0, "fallback": 0}
    runner._isoexec_sampler_temperature_receipt = receipt

    def report(reason):
        receipt["reason"] = reason
        print("[ISOEXEC-SGLANG] sampler temperature: " + json.dumps(receipt, sort_keys=True), flush=True)
        return receipt

    if not isinstance(runner.model, SglangModel):
        return report("model is not SglangModel")
    if os.environ.get("ISOEXEC_SAMPLER_TEMP_SKIP", "1").lower() in ("", "0", "false", "no"):
        return report("ISOEXEC_SAMPLER_TEMP_SKIP is disabled")
    sampler = runner.sampler
    original = getattr(sampler, "_apply_temperature", None)
    if not callable(original):
        return report("SGLang Sampler._apply_temperature is unavailable; original division retained")
    from sglang.srt.environ import envs
    from sglang.srt.layers.sampler import Sampler

    if type(sampler) is not Sampler:
        return report("custom sampler class; original division retained")
    if not envs.SGLANG_SANITIZE_NAN_LOGITS.get():
        return report("SGLANG_SANITIZE_NAN_LOGITS is disabled; raw NaN division semantics retained")
    if sampler.use_ascend_backend or sampler.rl_on_policy_target is not None:
        return report("sampler uses Ascend or RL reporting; original division retained")
    device = torch.device(runner.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", runner.gpu_id)
    if not _qualify_division(device):
        return report("device FP32 unit-division qualification failed; original division retained")
    # Before any requests/graph warmup construct metadata, but only after this
    # runner can actually skip scaling. Default and refused runs do no tracking.
    install_sampling_metadata()

    @wraps(original)
    def apply_temperature(self, logits, sampling_info):
        receipt["calls"] += 1
        # The sanitizer flag may be changed at runtime. Retain the original path
        # immediately if sanitization is no longer requested.
        if envs.SGLANG_SANITIZE_NAN_LOGITS.get() and logits.device == device and _unit_temperatures(sampling_info, logits):
            receipt["skipped"] += 1
            if receipt["skipped"] == 1:
                print("[ISOEXEC-SGLANG] sampler temperature: first unit-temperature division skipped", flush=True)
            return None
        receipt["fallback"] += 1
        return original(logits, sampling_info)

    sampler._apply_temperature = MethodType(apply_temperature, sampler)
    sampler._isoexec_sampler_temperature_receipt = receipt
    receipt["installed"] = True
    return report("sanitized FP32 logits; device unit division qualified; host metadata required")


__all__ = ["bind_sampler", "install_sampling_metadata"]
