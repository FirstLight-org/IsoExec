// Owned sm_100a launch plans: cta_group::1 narrow tiles with 2 or 4 K atoms per stage (decode-shaped launches:
// fewer, larger stages amortize the per-stage barrier round trip).
#include "plan_sm100_cfg.cuh"

namespace hetero_gemm_sm100_plan {
const Config *configs_c1k(int &n) {
  static const Config k[] = {
      HETERO_SM100_CFG(16, 1, 2),  HETERO_SM100_CFG(32, 1, 2),  HETERO_SM100_CFG(48, 1, 2),
      HETERO_SM100_CFG(64, 1, 2),  HETERO_SM100_CFG(96, 1, 2),  HETERO_SM100_CFG(128, 1, 2),
      HETERO_SM100_CFG(16, 1, 4),  HETERO_SM100_CFG(32, 1, 4),  HETERO_SM100_CFG(64, 1, 4),
  };
  n = int(sizeof(k) / sizeof(k[0]));
  return k;
}
}  // namespace hetero_gemm_sm100_plan
