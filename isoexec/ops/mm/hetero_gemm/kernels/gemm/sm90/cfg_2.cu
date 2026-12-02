// hetero_gemm_chain_v1 sm90 config 2: coop 128x128x64 c1x2. One translation unit per config (parallel build).
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile2 = Shape<_128, _128, _64>;
using Cluster2 = Shape<_1, _2, _1>;
HETERO_SM90_DEFINE(2, Tile2, Cluster2, Coop, CoopEpi)
}  // namespace hetero_gemm_sm90
