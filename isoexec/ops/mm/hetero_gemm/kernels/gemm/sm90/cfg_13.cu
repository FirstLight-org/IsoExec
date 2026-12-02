// hetero_gemm_segtree_v1 sm90 config 13: coop 256x128x64 c2x1 with the segment stack parked in global memory
// (L2-resident per-CTA slot). With S = 1 it is the plain chain on cuBLAS's other large H100 tile. One TU per config.
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile13 = Shape<_256, _128, _64>;
using Cluster13 = Shape<_2, _1, _1>;
HETERO_SM90_DEFINE_PARK(13, Tile13, Cluster13, Coop, CoopEpi, 1, 1)
}  // namespace hetero_gemm_sm90
