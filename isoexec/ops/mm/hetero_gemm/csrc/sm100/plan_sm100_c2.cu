// Owned sm_100a launch plans: cta_group::2 pairs (a 256-row tile per CTA pair, each CTA loads half of B).
#include "plan_sm100_cfg.cuh"

namespace hetero_gemm_sm100_plan {
const Config *configs_c2(int &n) {
  static const Config k[] = {
      HETERO_SM100_CFG(64, 2, 1),  HETERO_SM100_CFG(96, 2, 1),  HETERO_SM100_CFG(128, 2, 1),
      HETERO_SM100_CFG(144, 2, 1), HETERO_SM100_CFG(160, 2, 1), HETERO_SM100_CFG(176, 2, 1),
      HETERO_SM100_CFG(192, 2, 1), HETERO_SM100_CFG(208, 2, 1), HETERO_SM100_CFG(224, 2, 1),
      HETERO_SM100_CFG(240, 2, 1), HETERO_SM100_CFG(256, 2, 1), HETERO_SM100_CFG(128, 2, 2),
      HETERO_SM100_CFG(256, 2, 2),
  };
  n = int(sizeof(k) / sizeof(k[0]));
  return k;
}
}  // namespace hetero_gemm_sm100_plan
