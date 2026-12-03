// The compiled (BN, CL, KA) configurations of the owned sm_100a launch plans (plan_sm100.cuh), split over a few
// translation units so nvcc builds them in parallel. Ownership only: every configuration runs the same program.
#pragma once

#include "plan_sm100.cuh"

namespace hetero_gemm_sm100_plan {

#define HETERO_SM100_CFG(BN, CL, KA) Config{BN, CL, KA, int(kBM), &launch<BN, CL, KA, kBM>}
#define HETERO_SM100_CFG_SHORT(BN, AR) Config{BN, 1, 1, AR, &launch<BN, 1, 1, AR>}

// Each TU defines one table; plan_sm100.cu concatenates them.
const Config *configs_c1(int &n);    // cta_group::1, 128-row tiles, KA = 1
const Config *configs_c1k(int &n);   // cta_group::1, narrow tiles with 2 / 4 K atoms per stage
const Config *configs_c2(int &n);    // cta_group::2, 256-row pair tiles
const Config *configs_c1s(int &n);   // cta_group::1, short-A stages (M <= 64 / 32)

}  // namespace hetero_gemm_sm100_plan
