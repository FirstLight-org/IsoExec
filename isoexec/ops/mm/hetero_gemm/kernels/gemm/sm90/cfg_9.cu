// hetero_gemm_segtree_v1 sm90 config 9: pingpong 64x64x64 c1x1, 2 segment-tree levels in registers. One translation
// unit per config (parallel build).
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile9 = Shape<_64, _64, _64>;
using Cluster9 = Shape<_1, _1, _1>;
HETERO_SM90_DEFINE_SEG(9, Tile9, Cluster9, PP, PPEpi, 2)
}  // namespace hetero_gemm_sm90
