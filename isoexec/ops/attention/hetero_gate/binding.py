"""One side of the class's ``attention.gate``: ``hetero_gate/csrc`` built for that side's device, and the torch
entry point (engine: one launch; trainer: the same forward launch under an autograd Function)."""

from __future__ import annotations

from functools import lru_cache

import torch

from isoexec.ops import _hetero_source as hs
from isoexec.ops.attention import hetero_recipe_gate as recipe


class Side:
    def __init__(self, arch: str):
        self.arch = arch
        self._ext, self._ready = None, False
        side = self

        class _Gate(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, g):
                ctx.save_for_backward(x, g)
                return side.ext().sigmoid_gate(x, g)

            @staticmethod
            def backward(ctx, dy):
                x, g = ctx.saved_tensors
                dx, dg = side.ext().sigmoid_gate_bwd(dy.to(torch.bfloat16), x, g)
                return (dx if ctx.needs_input_grad[0] else None), (dg if ctx.needs_input_grad[1] else None)

        self._fn = _Gate
        #: what ``ops/attention/resolve.py`` binds under the class
        self.sigmoid_gate = self._entry()

    def build(self):
        if self._ext is None:
            self._ext = hs.build("attn_gate", self.arch, recipe.CSRC, recipe.SOURCES, digest=recipe.source_digest())
        return self._ext

    def ext(self):
        """For RUNNING: refuses the other generation's device (checked once, on the first use)."""
        if not self._ready:
            hs.require_device(self.arch, f"gate_{'sm90_100' if self.arch == 'sm90' else 'sm100_90'}")
            self.build()
            self._ready = True
        return self._ext

    def _entry(self):
        """``fn(o, gate) -> rn_bf16(o * sigmoid(gate))``; ``gate`` holds ``o``'s elements in ``o``'s order (any
        view of them). One Python frame per call and no operand check of its own on the common path: the kernel's
        host entry (``csrc/host.cpp``) refuses anything but bf16 CUDA operands of one shape on one device."""
        autograd, grad_enabled, kernel = self._fn, torch.is_grad_enabled, []

        def sigmoid_gate(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            if gate.shape != o.shape:
                if gate.numel() != o.numel():
                    raise ValueError("attention.gate of the heterogeneous class takes bf16 CUDA operands of one size; "
                                     f"got {o.dtype}{tuple(o.shape)} / {gate.dtype}{tuple(gate.shape)}")
                gate = gate.view(o.shape) if _viewable(gate, o) else gate.reshape(o.shape)
            if grad_enabled() and (o.requires_grad or gate.requires_grad):
                return autograd.apply(o, gate)
            if not kernel:
                kernel.append(self.ext().sigmoid_gate)
            return kernel[0](o, gate)

        return sigmoid_gate


def _viewable(gate, o) -> bool:
    try:
        gate.view(o.shape)
        return True
    except RuntimeError:
        return False


@lru_cache(None)
def side(arch: str) -> Side:
    if arch not in ("sm90", "sm100"):
        raise ValueError(f"the heterogeneous class has a side for sm90 and sm100, not {arch!r}")
    return Side(arch)


__all__ = ["Side", "side"]
