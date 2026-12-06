"""SM90 keeps main's program until the changes to its execution are checked on an H100.

The sites that keep main's SM90 behavior ask the live arch (``ops._dispatch.current_arch``) once the device is
set. A process that must not create a CUDA context (a vLLM plugin loads before vLLM starts its workers) asks
:func:`sm90_device`, which reads the first visible GPU through NVML only.
"""

from __future__ import annotations

from functools import cache


@cache
def sm90_device() -> bool:
    """Whether this process's first visible GPU is SM90, read through NVML (no CUDA context, no ``cuInit``)."""
    try:
        import pynvml
        from torch.cuda import _get_nvml_device_index

        index = _get_nvml_device_index(0)
        pynvml.nvmlInit()
        try:
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(pynvml.nvmlDeviceGetHandleByIndex(index))
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001 -- no NVML or no visible GPU: not an SM90 device
        return False
    return (int(major), int(minor)) == (9, 0)


__all__ = ["sm90_device"]
