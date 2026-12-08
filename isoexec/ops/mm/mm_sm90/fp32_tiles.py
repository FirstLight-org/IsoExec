"""FP32 ``mm`` on sm90 (the MoE router's ``route_score_fp32``): the vendored Triton kernel at a decode-sized tile.

The program is the vendored ``mm_batch_invariant.matmul_kernel_persistent`` -- the same jitted function, the same
source, called with other launch constants. Every output element is still one ``tl.dot`` chain over K in
ascending order from a zero accumulator (fp32 operands on the tf32 wgmma path, fp32 accumulation), written once;
BLOCK_SIZE_M / N only decide which program owns which output tile, and BLOCK_SIZE_K only how many k8 steps one
``tl.dot`` issues (the chain of k8 steps is the same). No K split, nothing read from M except the tile owner.
Measured bit-equal to the stock launch over the census and sweep shapes (``tests/test_fp32_tiles_gpu.py``).

Why: the stock launch tiles 128 x 128, so a router at decode M (N = 128..512 experts) runs on 2..4 programs and
its time is one K chain per program regardless of M; 64 x 16 tiles run the same chains on 16..32 programs.
"""

from __future__ import annotations

import torch

from isoexec.ops.mm import mm_batch_invariant as V

#: (max M, BLOCK_M, BLOCK_N, BLOCK_K, stages, warps); speed only. BLOCK_M stays 64 so the dot stays on wgmma
#: (one warpgroup per 64 rows), the instruction the stock launch uses.
TILES = (
    (512, 64, 16, 128, 4, 4),
    (1024, 64, 32, 128, 4, 4),
    (1 << 62, 64, 128, 64, 4, 4),
)


def tile(M: int) -> tuple[int, int, int, int, int]:
    for m, *t in TILES:
        if M <= m:
            return tuple(t)
    raise AssertionError


def supported(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (a.dtype is torch.float32 and b.dtype is torch.float32 and a.dim() == 2 and b.dim() == 2
            and a.is_cuda and b.is_cuda and a.shape[1] == b.shape[0] and a.shape[0] > 0 and b.shape[1] > 0)


def mm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a[M, K] @ b[K, N]`` in fp32 (``b = W.t()``): the vendored kernel's program at :func:`tile`'s launch."""
    import triton

    M, K = a.shape
    N = b.shape[1]
    c = torch.empty((M, N), device=a.device, dtype=torch.float32)
    BM, BN, BK, stages, warps = tile(M)
    nsms = V.num_compute_units(a.device.index)
    grid = (min(nsms, triton.cdiv(M, BM) * triton.cdiv(N, BN)),)
    V.matmul_kernel_persistent[grid](
        a, b, c, None, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=BK, GROUP_SIZE_M=8, NUM_SMS=nsms,
        A_LARGE=a.numel() > 2**31, B_LARGE=b.numel() > 2**31, C_LARGE=c.numel() > 2**31, HAS_BIAS=False,
        num_stages=stages, num_warps=warps,
    )
    return c


__all__ = ["TILES", "mm_fp32", "supported", "tile"]
