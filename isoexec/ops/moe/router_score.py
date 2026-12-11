# SPDX-License-Identifier: Apache-2.0
"""No-grad FP32 router product reading BF16 activations directly (SM90).

``route_score_fp32`` widens ``x`` to FP32 and runs the persistent FP32 kernel. The widening is exact, so
loading the BF16 tile and widening it in registers hands ``tl.dot`` the same FP32 operand values: each
element is still one chain of TF32 k8 WGMMA atoms in ascending K from a zero accumulator, the chain the
trainer's FP32 GEMM computes (``tests/test_router_score_bf16_gpu.py`` checks the bits). It saves the
``[T, H]`` FP32 copy (a read of 2 and a write of 4 bytes per element) the cast would materialise.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _router_bf16a_kernel(a_ptr, b_ptr, c_ptr, M, N, K, stride_am, stride_bn, stride_cm,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                         GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_m, num_n = tl.cdiv(M, BLOCK_M), tl.cdiv(N, BLOCK_N)
    group = GROUP_M * num_n
    first_m = pid // group * GROUP_M
    size_m = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group) % size_m
    pid_n = (pid % group) // size_m
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    am = tl.where(offs_m < M, offs_m, 0).to(tl.int64)
    bn = tl.where(offs_n < N, offs_n, 0)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for ki in range(tl.cdiv(K, BLOCK_K)):
        kk = ki * BLOCK_K + offs_k
        a = tl.load(a_ptr + am[:, None] * stride_am + kk[None, :], mask=kk[None, :] < K, other=0.0)
        b = tl.load(b_ptr + bn[None, :] * stride_bn + kk[:, None], mask=kk[:, None] < K, other=0.0)
        acc = tl.dot(a.to(tl.float32), b, acc)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptr + offs_m[:, None].to(tl.int64) * stride_cm + offs_n[None, :], acc, mask=mask)


def router_score_bf16a(x: torch.Tensor, w32: torch.Tensor, config: dict) -> torch.Tensor:
    """``x [M, K]`` BF16 contiguous rows, ``w32 [N, K]`` FP32 -> FP32 ``[M, N]`` with ``x.float() @ w32.T``'s bits
    under the persistent kernel's geometry ``config`` (BLOCK_SIZE_M/N/K, GROUP_SIZE_M, num_warps, num_stages)."""
    M, K = x.shape
    N = w32.shape[0]
    c = torch.empty(M, N, device=x.device, dtype=torch.float32)
    if M == 0:
        return c
    bm, bn = config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"]
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    _router_bf16a_kernel[grid](x, w32, c, M, N, K, x.stride(0), w32.stride(0), c.stride(0),
                               BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=config["BLOCK_SIZE_K"],
                               GROUP_M=config["GROUP_SIZE_M"], num_warps=config["num_warps"],
                               num_stages=config["num_stages"])
    return c
