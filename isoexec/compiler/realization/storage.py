"""Primitives for allocating registered parameters and buffers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
from torch import nn


def allocate_tensors(module: nn.Module, *, device: torch.device,
                     parameter_banks: Iterable[Sequence[nn.Parameter]] = (),
                     preallocated: Iterable[nn.Parameter] = ()) -> None:
    """Allocate registered parameters and buffers using their current shapes.

    Registered names sharing one tensor still share one physical tensor. Dtype,
    trainability, the Parameter's Python attributes, buffer values, and per-name
    persistence are preserved. A binding marks Parameters before allocation (for
    example Megatron's ``allreduce`` / ``shared``, ``ep_replicated``, the per-step
    EP gradient-sum group), and the allocated Parameter carries those marks.
    Note that this function does not constrain later registry changes.

    Megatron's ``to_empty_if_meta_device`` delegates to ``Module._apply``. This
    materializes a tied embedding/head separately across submodules. See:
    https://github.com/NVIDIA/Megatron-LM/blob/1ac85e91/megatron/training/utils/common_utils.py#L678-L703

    Allocation failure may leave the target module partially modified. Caller
    must discard it and reconstruct from the stage definition.

    Args:
        module: Module to allocate tensors.
        device: Device where the tensor is allocated.
        parameter_banks: Disjoint groups of named parameters to allocate as adjacent slices, in group order.
        preallocated: Registered parameters already materialized on this device. Keep their storage and identity.
    """
    registered = set(module.parameters())
    keep = set(preallocated)
    if any(p not in registered or p.is_meta or p.device != device for p in keep):
        raise ValueError("Preallocated parameters must be registered on the target device")
    if any(not parameter.is_meta for parameter in registered - keep):
        raise ValueError("Tensor allocation requires meta parameters")

    allocated: dict[torch.Tensor, torch.Tensor] = {p: p for p in keep}
    for bank in parameter_banks:
        if not bank:
            continue
        dtype = bank[0].dtype
        if any(p not in registered or p.dtype != dtype or not p.is_contiguous() for p in bank):
            raise ValueError("Parameter bank requires contiguous registered parameters of a common dtype")
        sizes = [p.numel() for p in bank]
        flat = torch.empty(sum(sizes), dtype=dtype, device=device)
        for parameter, view in zip(bank, flat.split(sizes), strict=True):
            if parameter in allocated:
                raise ValueError("A parameter cannot occupy two bank slices")
            allocated[parameter] = _carry(parameter, nn.Parameter(view.view_as(parameter),
                                                                  requires_grad=parameter.requires_grad))
    for child in module.modules():
        for name, meta_param in child._parameters.items():
            if meta_param is None:
                continue
            # Use meta parameter as the hash key to handle sharing; support
            # only embedding/head tie now.
            tensor = allocated.get(meta_param)
            if tensor is None:
                tensor = _carry(meta_param, nn.Parameter(torch.empty_like(meta_param, device=device),
                                                         requires_grad=meta_param.requires_grad))
                allocated[meta_param] = tensor
            child._parameters[name] = tensor

    for child in module.modules():
        for name, buffer in child._buffers.items():
            if buffer is None:
                continue
            tensor = allocated.get(buffer)
            if tensor is None:
                # TODO(jiangjiawei1103): Move meta buffer checks to top if all buffers must be meta.
                tensor = torch.empty_like(buffer, device=device) if buffer.is_meta else buffer.to(device=device)
                allocated[buffer] = tensor
            child._buffers[name] = tensor


def _carry(meta: nn.Parameter, allocated: nn.Parameter) -> nn.Parameter:
    """``allocated`` with ``meta``'s Python attributes (its ``__dict__``; autograd hooks are not attributes)."""
    allocated.__dict__.update(meta.__dict__)
    return allocated


def take_host_resident_buffers(module: nn.Module) -> list[tuple[nn.Module, str, torch.Tensor]]:
    """Detach the meta buffers a module keeps in host memory (``HOST_RESIDENT_BUFFERS``: tables too large
    for the device that kernels read through mapped host memory) before ``allocate_tensors``."""
    taken = []
    for child in module.modules():
        for name in getattr(child, "HOST_RESIDENT_BUFFERS", ()):
            buffer = child._buffers.get(name)
            if buffer is not None and buffer.is_meta:
                taken.append((child, name, buffer))
                child._buffers[name] = None
    return taken


def place_host_resident_buffers(taken: list[tuple[nn.Module, str, torch.Tensor]]) -> None:
    """Allocate each taken buffer as page-aligned host memory (an anonymous mapping the loader fills)."""
    import mmap

    for child, name, meta in taken:
        nbytes = meta.numel() * meta.element_size()
        mapping = mmap.mmap(-1, max(nbytes, mmap.PAGESIZE), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        tensor = torch.frombuffer(mapping, dtype=torch.uint8, count=nbytes).view(meta.dtype).view(meta.shape)
        child.__dict__.setdefault("_host_mappings", {})[name] = mapping
        child._buffers[name] = tensor
