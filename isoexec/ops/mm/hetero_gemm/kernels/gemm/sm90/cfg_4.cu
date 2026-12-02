// hetero_gemm_chain_v1 sm90 config 4: pingpong 64x128x64 c1x1. One translation unit per config (parallel build).
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile4 = Shape<_64, _128, _64>;
using Cluster4 = Shape<_1, _1, _1>;
HETERO_SM90_DEFINE(4, Tile4, Cluster4, PP, PPEpi)
}  // namespace hetero_gemm_sm90
