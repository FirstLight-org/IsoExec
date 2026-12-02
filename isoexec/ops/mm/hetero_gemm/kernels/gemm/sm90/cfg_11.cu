// hetero_gemm_segtree_v1 sm90 config 11: coop 128x256x64 c2x1 with the segment stack parked in global memory
// (L2-resident per-CTA slot; twin of config 1). One translation unit per config (parallel build).
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile11 = Shape<_128, _256, _64>;
using Cluster11 = Shape<_2, _1, _1>;
HETERO_SM90_DEFINE_PARK(11, Tile11, Cluster11, Coop, CoopEpi, 1, 1)
}  // namespace hetero_gemm_sm90
