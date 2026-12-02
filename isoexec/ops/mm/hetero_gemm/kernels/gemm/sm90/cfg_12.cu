// hetero_gemm_segtree_v1 sm90 config 12: pingpong 128x128x64 c1x2 with the segment stack parked in global memory
// (L2-resident per-CTA slot, one region per consumer warp group; twin of config 3). One translation unit per config.
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile12 = Shape<_128, _128, _64>;
using Cluster12 = Shape<_1, _2, _1>;
HETERO_SM90_DEFINE_PARK(12, Tile12, Cluster12, PP, PPEpi, 1, 1)
}  // namespace hetero_gemm_sm90
