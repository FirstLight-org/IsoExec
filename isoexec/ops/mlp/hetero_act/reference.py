"""``mlp.act`` evaluated literally: every IEEE step on the CPU, libdevice's ``expf`` as a table from the device
(one elementwise call; it ends in the hardware ``ex2.approx`` and has no CPU statement)."""

from __future__ import annotations

import torch


def device_expf(v: torch.Tensor, device="cuda") -> torch.Tensor:
    return torch.exp(v.to(device=device, dtype=torch.float32)).cpu()


def silu_mul(g: torch.Tensor, u: torch.Tensor, *, expf=device_expf) -> torch.Tensor:
    gf, uf = g.detach().cpu().float(), u.detach().cpu().float()
    s = (gf / (1.0 + expf(-gf))).bfloat16()
    return (s.float() * (uf + 0.0)).bfloat16()


__all__ = ["device_expf", "silu_mul"]
