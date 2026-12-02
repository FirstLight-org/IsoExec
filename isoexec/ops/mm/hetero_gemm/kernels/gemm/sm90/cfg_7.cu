// hetero_gemm_segtree_v1 sm90 config 7: coop 128x128x64 c1x2, 2 segment-tree levels parked in global memory. One translation
// unit per config (parallel build).
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile7 = Shape<_128, _128, _64>;
using Cluster7 = Shape<_1, _2, _1>;
HETERO_SM90_DEFINE_PARK(7, Tile7, Cluster7, Coop, CoopEpi, 2, 1)
}  // namespace hetero_gemm_sm90
