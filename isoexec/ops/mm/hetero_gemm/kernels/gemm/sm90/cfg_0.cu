// hetero_gemm_chain_v1 sm90 config 0: coop 128x256x64 c1x2. One translation unit per config (parallel build).
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile0 = Shape<_128, _256, _64>;
using Cluster0 = Shape<_1, _2, _1>;
HETERO_SM90_DEFINE(0, Tile0, Cluster0, Coop, CoopEpi)
}  // namespace hetero_gemm_sm90
