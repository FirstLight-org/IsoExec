// hetero_gemm_segtree_v1 sm90 config 10: coop 128x256x64 c1x2 with the segment stack parked in global memory
// (L2-resident per-CTA slot; twin of config 0). One translation unit per config (parallel build).
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile10 = Shape<_128, _256, _64>;
using Cluster10 = Shape<_1, _2, _1>;
HETERO_SM90_DEFINE_PARK(10, Tile10, Cluster10, Coop, CoopEpi, 1, 1)
}  // namespace hetero_gemm_sm90
