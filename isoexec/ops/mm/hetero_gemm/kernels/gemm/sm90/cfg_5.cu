// hetero_gemm_chain_v1 sm90 config 5: pingpong 64x64x64 c1x1. One translation unit per config (parallel build).
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile5 = Shape<_64, _64, _64>;
using Cluster5 = Shape<_1, _1, _1>;
HETERO_SM90_DEFINE(5, Tile5, Cluster5, PP, PPEpi)
}  // namespace hetero_gemm_sm90
