"""Contiguous expert storage shared by named parameters and grouped GEMMs."""
import torch

from .param_storage import alloc_param_buffer


def alias_slices(tensors, shape):
    """The tensor of ``shape`` whose consecutive slices are ``tensors`` when they already tile one
    storage contiguously, else None."""
    t0 = tensors[0]
    expect = t0.data_ptr()
    base = t0.untyped_storage().data_ptr()
    for t in tensors:
        if (not t.is_contiguous() or t.dtype != t0.dtype or t.device != t0.device
                or t.untyped_storage().data_ptr() != base or t.data_ptr() != expect):
            return None
        expect += t.numel() * t.element_size()
    stride, acc = [], 1
    for s in reversed(shape):
        stride.append(acc)
        acc *= s
    out = torch.empty(0, dtype=t0.dtype, device=t0.device)
    out.set_(t0.untyped_storage(), t0.storage_offset(), tuple(shape), tuple(reversed(stride)))
    return out


def packed_slices(params, shape):
    """Alias ``params`` (in stacking order) as one ``shape`` tensor, packing them first if needed."""
    out = alias_slices(params, shape)
    if out is not None:
        return out
    out = alloc_param_buffer(shape, params[0].dtype, params[0].device)
    flat = out.view(-1)
    offset = 0
    for p in params:
        n = p.numel()
        view = flat[offset:offset + n].view(p.shape)
        view.copy_(p.detach())
        p.data = view
        offset += n
    return alias_slices(params, shape)
