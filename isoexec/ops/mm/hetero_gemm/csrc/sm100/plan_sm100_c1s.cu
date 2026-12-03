// Short-M configurations of the owned sm_100a launch plans: cta_group::1, KA = 1, A stages of 64 / 32 rows
// (plan_sm100.cuh, ``AR``). Ownership only: the same program as every other configuration.
#include "plan_sm100_cfg.cuh"

namespace hetero_gemm_sm100_plan {
const Config *configs_c1s(int &n) {
  static const Config k[] = {
      HETERO_SM100_CFG_SHORT(32, 64), HETERO_SM100_CFG_SHORT(48, 64), HETERO_SM100_CFG_SHORT(64, 64),
      HETERO_SM100_CFG_SHORT(80, 64), HETERO_SM100_CFG_SHORT(96, 64), HETERO_SM100_CFG_SHORT(128, 64),
      HETERO_SM100_CFG_SHORT(32, 32), HETERO_SM100_CFG_SHORT(48, 32), HETERO_SM100_CFG_SHORT(64, 32),
      HETERO_SM100_CFG_SHORT(80, 32), HETERO_SM100_CFG_SHORT(96, 32), HETERO_SM100_CFG_SHORT(128, 32),
  };
  n = int(sizeof(k) / sizeof(k[0]));
  return k;
}
}  // namespace hetero_gemm_sm100_plan
