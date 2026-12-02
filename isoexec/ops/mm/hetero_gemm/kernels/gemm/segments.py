"""S(K, N): the published segment count of hetero_gemm_segtree_v1 (kernels/RECIPE.md §1.1).

    from kernels.gemm import segments
    S = segments.S(K, N)          # power of two; 1 = hetero_gemm_chain_v1

S is a pure function of the weight shape (K = in_features, N = out_features). It never reads M, the phase
(prefill / decode), the grid, the SM count (132 on H100, 148 on B200) or the device, so both devices -- and
every batch size -- run the same tree for the same weight. Changing the rule changes bits for the weights it
moves: bump POLICY_VERSION, and both sides of a deployment compare `table_digest()`.

Policy 1 (2026-11-10, fitted on B200; sweeps in kernels/results/b200/R4-segtree/rule_sweeps):

    S = 2  if N <= 2048 and K >= 4096,  or  N <= 4096 and K >= 6144
    S = 1  otherwise
    then halved until K % (16 S) == 0 (no padding inside a segment)

Why (B200, hot L2, us; "decode" = the mma.sync path at M <= 32, "prefill" = tcgen05 at M in {2048, 4096}):
  * Decode on a narrow weight launches N/32 CTAs (32 at N = 1024, 128 at N = 4096 of 148 SMs), each running a
    K-long chain: the weight stream is latency-bound. Splitting K multiplies the CTAs. Measured S = 1 -> 2 ->
    4 -> 8 at M = 1: N=1024,K=14336 24.4 -> 15.2 -> 9.7 -> 7.5 (cuBLAS 11.1); N=2048,K=4096 8.5 -> 7.2 -> 5.7;
    N=4096,K=14336 25.2 -> 21.6 -> 26.0 (cuBLAS 21.6). Wide weights (N >= 6144) already fill the machine and
    only pay the fold (N=6144,K=14336: 31.0 -> 32.5). Short K (2048) pays the fold more than it gains.
  * Prefill pays for S in TMEM: each work item holds S accumulators (S x BN <= 512 columns). S = 2 keeps
    the 256 x 256 2-CTA tile and costs 0-3 % vs v1 at M >= 2048 (often 0). S = 4 caps the tile at 256 x 128:
    3-12 % on N >= 2048, and even on N = 1024, K = 14336 where it is ~free at M = 2048 / 4096 / 16384 it costs
    8-15 % at M = 8192 (where v1 runs 256 x 256). S = 8 caps it at 128 x 64: 35-70 %. Hence S <= 2: the
    S = 4 decode gain on N = 1024 x long K (M = 1, K = 14336: 15.2 -> 9.9 us, cuBLAS 11.0) is given up.
  * H100 (sm90): S = 2 needs two accumulator fragments per thread, so it runs the 128 x 128 cooperative
    segtree config instead of 128 x 256 (see gemm/sm90/gemm_sm90.cuh); its prefill cost is not yet measured
    (kernels/COMMS.md hand-off). If it exceeds the budget there, the rule -- one rule for both devices --
    is what moves, never one device's S.
"""
from __future__ import annotations

import hashlib
import json

POLICY_VERSION = 1

#: The shapes the rule is published for (every N, K pair of the common LLM projections). S(K, N) is defined
#: for every shape; this table is what `table_digest()` pins and what the CPU check below asserts.
DIMS = (1024, 2048, 4096, 6144, 8192, 14336, 28672)


def _rule(K: int, N: int) -> int:
    if (N <= 2048 and K >= 4096) or (N <= 4096 and K >= 6144):
        return 2
    return 1


def S(K: int, N: int) -> int:
    """Segments for a weight [N, K] (power of two, K % (16 S) == 0). Reads only (K, N)."""
    K, N = int(K), int(N)
    if K <= 0 or N <= 0:
        raise ValueError(f"bad weight shape N={N} K={K}")
    s = _rule(K, N)
    while s > 1 and K % (16 * s):
        s //= 2
    return s


def table():
    """[(K, N, S)] over DIMS x DIMS."""
    return [(k, n, S(k, n)) for k in DIMS for n in DIMS]


def table_digest() -> str:
    """24-hex digest of (POLICY_VERSION, table()); both devices of a deployment must agree on it."""
    blob = json.dumps({"policy": POLICY_VERSION, "rows": table()}, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:24]


if __name__ == "__main__":
    print(f"hetero_gemm_segtree_v1 S(K, N), policy {POLICY_VERSION}, digest {table_digest()}")
    print("K \\ N  " + " ".join(f"{n:>6d}" for n in DIMS))
    for k in DIMS:
        print(f"{k:6d} " + " ".join(f"{S(k, n):>6d}" for n in DIMS))
    # the rule never reads anything but (K, N): spot-check the alignment fallback and odd shapes
    assert S(4104, 4097) == 1 and S(6144, 4097) == 1 and S(14336, 1000) == 2 and S(2048, 1024) == 1
    assert S(14352, 1024) == 1 and S(14368, 1024) == 2 and S(4096, 1000) == 2   # 14352 = 16 * 897, 14368 = 32 * 449
