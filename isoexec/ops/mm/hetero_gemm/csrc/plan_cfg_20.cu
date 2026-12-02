// IsoExec-owned launch plan 20 for hetero_gemm_segtree_v1 on sm90: coop 128x256x64 c1x2 park3.
// The vendored Gemm<> template (kernels/gemm/sm90/gemm_sm90.cuh, byte-identical upstream) instantiated with three
// segment-tree levels parked in the per-CTA global slot, so a whole 8-segment tree is ONE persistent launch.
// Ownership only: the K16 chains, the tree and the one rounding are the template's. One translation unit per plan.
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile20 = Shape<_128, _256, _64>;
using Cluster20 = Shape<_1, _2, _1>;
HETERO_SM90_DEFINE_PARK(20, Tile20, Cluster20, Coop, CoopEpi, 3, 1)
}  // namespace hetero_gemm_sm90
