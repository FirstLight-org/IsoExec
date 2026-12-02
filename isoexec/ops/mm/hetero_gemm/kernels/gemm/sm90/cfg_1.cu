// hetero_gemm_chain_v1 sm90 config 1: coop 128x256x64 c2x1. One translation unit per config (parallel build).
#include "gemm_sm90.cuh"

namespace hetero_gemm_sm90 {
using Tile1 = Shape<_128, _256, _64>;
using Cluster1 = Shape<_2, _1, _1>;
HETERO_SM90_DEFINE(1, Tile1, Cluster1, Coop, CoopEpi)
}  // namespace hetero_gemm_sm90
