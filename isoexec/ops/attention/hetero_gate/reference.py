"""``attention.gate`` evaluated literally: every IEEE step on the CPU, libdevice's ``expf`` as a table from the
device (it ends in the hardware ``ex2.approx`` and has no CPU statement)."""

from __future__ import annotations

import torch


def device_expf(v: torch.Tensor, device="cuda") -> torch.Tensor:
    return torch.exp(v.to(device=device, dtype=torch.float32)).cpu()


def sigmoid_gate(x: torch.Tensor, g: torch.Tensor, *, expf=device_expf) -> torch.Tensor:
    xf, gf = x.detach().cpu().float(), g.detach().cpu().float().reshape(x.shape)
    return (xf * (1.0 / (1.0 + expf(-gf)))).bfloat16()


__all__ = ["device_expf", "sigmoid_gate"]
