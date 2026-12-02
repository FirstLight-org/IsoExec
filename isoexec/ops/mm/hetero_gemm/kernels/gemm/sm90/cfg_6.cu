// hetero_gemm_segtree_v1 sm90 config 6: coop 128x128x64 c1x2, 1 segment-tree level(s) in registers. One translation
// unit per config (parallel build).
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile6 = Shape<_128, _128, _64>;
using Cluster6 = Shape<_1, _2, _1>;
HETERO_SM90_DEFINE_SEG(6, Tile6, Cluster6, Coop, CoopEpi, 1)
}  // namespace hetero_gemm_sm90
