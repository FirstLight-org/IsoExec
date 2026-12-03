// Owned sm_100a launch plans: cta_group::1 (one SM per 128-row tile), one 64-wide K atom per stage.
#include "plan_sm100_cfg.cuh"

namespace hetero_gemm_sm100_plan {
const Config *configs_c1(int &n) {
  static const Config k[] = {
      HETERO_SM100_CFG(16, 1, 1),  HETERO_SM100_CFG(32, 1, 1),  HETERO_SM100_CFG(48, 1, 1),
      HETERO_SM100_CFG(64, 1, 1),  HETERO_SM100_CFG(80, 1, 1),  HETERO_SM100_CFG(96, 1, 1),
      HETERO_SM100_CFG(112, 1, 1), HETERO_SM100_CFG(128, 1, 1), HETERO_SM100_CFG(144, 1, 1),
      HETERO_SM100_CFG(160, 1, 1), HETERO_SM100_CFG(176, 1, 1), HETERO_SM100_CFG(192, 1, 1),
      HETERO_SM100_CFG(208, 1, 1), HETERO_SM100_CFG(224, 1, 1), HETERO_SM100_CFG(240, 1, 1),
      HETERO_SM100_CFG(256, 1, 1),
  };
  n = int(sizeof(k) / sizeof(k[0]));
  return k;
}
}  // namespace hetero_gemm_sm100_plan
