// hetero_gemm_segtree_v1 sm90 config 8: pingpong 64x128x64 c1x1, 1 segment-tree level in registers. One translation
// unit per config (parallel build).
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile8 = Shape<_64, _128, _64>;
using Cluster8 = Shape<_1, _1, _1>;
HETERO_SM90_DEFINE_SEG(8, Tile8, Cluster8, PP, PPEpi, 1)
}  // namespace hetero_gemm_sm90
