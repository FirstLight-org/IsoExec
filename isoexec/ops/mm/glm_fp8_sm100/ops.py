"""Shared helpers of the GLM FP8 projection on SM100: the device check and the K-shard merge tree."""
import torch


def _device(x):
    if not x.is_cuda or torch.cuda.get_device_capability(x.device)[0] != 10:
        raise ValueError("GLM scaled FP8 projection requires SM100")


def merge_partials(partials):
    """Merge FP32 rank or segment roots in increasing K order."""
    count = partials.shape[0]
    if partials.dtype != torch.float32 or count < 1 or count & (count - 1):
        raise ValueError("expected a power of two FP32 partials in K order")
    while partials.shape[0] > 1:
        partials = partials[::2] + partials[1::2]
    return partials[0]
