// sm_90a instantiation of the variable-length kernel (IsoExec v2 tree): variant mufu, non-causal, segment tree, PackGQA, head dim 256 (64-key tile).
#include "hetero_sm90_launch.cuh"
HETERO_SM90_INSTANTIATE_VARLEN_D256(0, false, true, true)
