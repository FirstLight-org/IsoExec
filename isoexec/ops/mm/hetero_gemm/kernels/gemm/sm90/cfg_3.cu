// hetero_gemm_chain_v1 sm90 config 3: pingpong 128x128x64 c1x2. One translation unit per config (parallel build).
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile3 = Shape<_128, _128, _64>;
using Cluster3 = Shape<_1, _2, _1>;
HETERO_SM90_DEFINE(3, Tile3, Cluster3, PP, PPEpi)
}  // namespace hetero_gemm_sm90
