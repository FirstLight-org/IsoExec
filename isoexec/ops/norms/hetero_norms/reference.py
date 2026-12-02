"""The norm recipe's DAG evaluated literally, on the CPU, from the recipe module's own data
(``hetero_recipe.members`` / ``strides``): the oracle that depends on no GPU build.

One IEEE fp32 operation per statement, in the recipe's order. ``div_rn(ssq, N)`` is evaluated in float64 and
rounded once (53 >= 2 * 24 + 2 bits: the correctly rounded fp32 quotient); ``frsqrt_rn`` is
``_hetero_corpus.rsqrt_rn`` (float64, with the values near an fp32 rounding boundary decided exactly). No
``torch.sqrt``: ATen's CPU fp32 square root is not correctly rounded. The only thing the CPU cannot state is libdevice's ``expf`` (it ends in the hardware
``ex2.approx``): the gated norm takes ``expf`` as an argument -- a table evaluated on the device, one elementwise
call -- and every other step stays here.
"""

from __future__ import annotations

import torch

from isoexec.ops import _hetero_corpus as C
from isoexec.ops.norms import hetero_recipe as recipe


def row_sum_of_squares(x: torch.Tensor) -> torch.Tensor:
    """fp32 ``[M]``: lane chains from +0, then the butterfly; lane 0."""
    x = x.detach().cpu()
    n = x.shape[-1]
    L, _ = recipe.lanes(n)
    idx = torch.tensor([recipe.members(n, lane) for lane in range(L)])
    v = x.float()[:, idx]
    acc = torch.zeros(x.shape[0], L, dtype=torch.float32, device="cpu")
    for t in range(idx.shape[1]):
        acc = acc + v[:, :, t] * v[:, :, t]
    lane = torch.arange(L)
    for stride in recipe.strides(n):
        acc = acc + acc[:, lane ^ stride]
    return acc[:, 0]


def inv_rms(ssq: torch.Tensor, n: int, eps: float) -> torch.Tensor:
    ms = (ssq.double() / float(n)).float() + torch.tensor(eps, dtype=torch.float32)
    return C.rsqrt_rn(ms)


def _gamma(w: torch.Tensor, zero_centered: bool) -> torch.Tensor:
    g = w.detach().cpu().float()
    return (1.0 + g) if zero_centered else g


def rms_norm(x, w, eps: float, zero_centered: bool) -> torch.Tensor:
    x2 = x.detach().cpu().reshape(-1, x.shape[-1])
    r = inv_rms(row_sum_of_squares(x2), x2.shape[-1], eps)
    return ((x2.float() * r[:, None]) * _gamma(w, zero_centered)).bfloat16().view(x.shape)


def add_rms_norm(x, res, w, eps: float, zero_centered: bool):
    h = (x.detach().cpu().float() + res.detach().cpu().float()).bfloat16()
    return rms_norm(h, w, eps, zero_centered), h


def device_expf(v: torch.Tensor, device) -> torch.Tensor:
    """fp32 ``exp`` evaluated by the device (torch's elementwise CUDA kernel: libdevice ``expf``), back on CPU."""
    return torch.exp(v.to(device=device, dtype=torch.float32)).cpu()


def gated_rms_norm(x, z, w, eps: float, zero_centered: bool, *, expf) -> torch.Tensor:
    """``[T, hv, N] -> [T, hv * N]`` bf16. ``expf``: fp32 CPU tensor -> fp32 CPU tensor."""
    t, hv, n = x.shape
    x2, zf = x.detach().cpu().reshape(-1, n), z.detach().cpu().reshape(-1, n).float()
    r = inv_rms(row_sum_of_squares(x2), n, eps)
    silu = zf / (1.0 + expf(-zf))
    return (((x2.float() * r[:, None]) * _gamma(w, zero_centered)) * silu).bfloat16().view(t, hv * n)


__all__ = ["add_rms_norm", "device_expf", "gated_rms_norm", "inv_rms", "rms_norm", "row_sum_of_squares"]
