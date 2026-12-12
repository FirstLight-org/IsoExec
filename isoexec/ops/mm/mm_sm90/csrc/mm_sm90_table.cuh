// The compiled configuration table. segments.py::_CONFIGS mirrors it and ops.config_ids() checks both
// directions, so the two cannot drift. Grouped by translation unit only to parallelise the build.
//
// X(name, BM, BN, CM, CN, schedule, ElementD, out_fp32, levels, swap, stages)
//   swap: tokens on the wgmma N side (see Gemm::kSwap); stages: 0 = all of shared memory
//   schedule: WS (one consumer warpgroup, one tile per CTA), PP (pingpong, persistent),
//             CO (cooperative, persistent)
#pragma once

// bf16 out, single chain per batch: the plain mm and the pik leaf wire
#define ISOEXEC_MM_SM90_TU0(X)                                   \
  X(ws_64x16, 64, 16, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 0)       \
  X(ws_64x32, 64, 32, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 0)       \
  X(ws_64x64, 64, 64, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 0)       \
  X(ws_64x128, 64, 128, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 0)

#define ISOEXEC_MM_SM90_TU1(X)                                   \
  X(pp_64x128, 64, 128, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 0, 0)     \
  X(pp_64x256, 64, 256, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 0, 0)     \
  X(pp_128x128, 128, 128, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 0, 0)   \
  X(co_128x64, 128, 64, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0)

#define ISOEXEC_MM_SM90_TU2(X)                                   \
  X(co_128x128, 128, 128, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0)   \
  X(co_128x256, 128, 256, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0)   \
  X(co_128x256_c2, 128, 256, 2, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0)

#define ISOEXEC_MM_SM90_TU3(X)                                   \
  X(co_256x128_c2, 256, 128, 1, 2, CO, cutlass::bfloat16_t, 0, 0, 0, 0) \
  X(co_128x128_c2, 128, 128, 2, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0) \
  X(pp_128x128_c2, 128, 128, 2, 1, PP, cutlass::bfloat16_t, 0, 0, 0, 0)

// fp32 out, single chain per batch: segment roots for the split execution (combine kernel after)
#define ISOEXEC_MM_SM90_TU4(X)                                   \
  X(ws_64x64_f32, 64, 64, 1, 1, WS, float, 1, 0, 0, 0)                 \
  X(co_128x128_f32, 128, 128, 1, 1, CO, float, 1, 0, 0, 0)             \
  X(co_128x256_f32, 128, 256, 2, 1, CO, float, 1, 0, 0, 0)

// onchip fold, up to 8 segments per CTA: bf16 root (the mm at S > 1) and fp32 node (pik node wire)
#define ISOEXEC_MM_SM90_TU5(X)                                   \
  X(ws_64x32_t3, 64, 32, 1, 1, WS, cutlass::bfloat16_t, 0, 3, 0, 0)    \
  X(ws_64x64_t3, 64, 64, 1, 1, WS, cutlass::bfloat16_t, 0, 3, 0, 0)    \
  X(co_128x64_t3, 128, 64, 1, 1, CO, cutlass::bfloat16_t, 0, 3, 0, 0)

#define ISOEXEC_MM_SM90_TU6(X)                                   \
  X(ws_64x32_t3_f32, 64, 32, 1, 1, WS, float, 1, 3, 0, 0)              \
  X(ws_64x64_t3_f32, 64, 64, 1, 1, WS, float, 1, 3, 0, 0)              \
  X(ws_64x128_t3_f32, 64, 128, 1, 1, WS, float, 1, 3, 0, 0)            \
  X(co_128x64_t3_f32, 128, 64, 1, 1, CO, float, 1, 3, 0, 0)

// swapped operands (tokens on the wgmma N side) for decode M: sw_<weight rows>x<tokens>_s<stages>
#define ISOEXEC_MM_SM90_TU7(X)                                                \
  X(sw_64x8_s6, 64, 8, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 6)               \
  X(sw_64x16_s6, 64, 16, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 6)             \
  X(sw_64x32_s6, 64, 32, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 6)             \
  X(sw_64x64_s6, 64, 64, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 6)

#define ISOEXEC_MM_SM90_TU8(X)                                                \
  X(sw_64x16_s10, 64, 16, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 10)           \
  X(sw_64x32_s10, 64, 32, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 10)           \
  X(swpp_64x16, 64, 16, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 1, 0)              \
  X(swpp_64x32, 64, 32, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 1, 0)              \
  X(swpp_64x64, 64, 64, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 1, 0)

#define ISOEXEC_MM_SM90_TU9(X)                                                \
  X(swco_128x16, 128, 16, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 1, 0)            \
  X(swco_128x32, 128, 32, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 1, 0)            \
  X(swco_128x64, 128, 64, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 1, 0)            \
  X(sw_64x128_s6, 64, 128, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 6)

// swapped onchip fold, fp32 node (pik node wire at decode M)
#define ISOEXEC_MM_SM90_TU10(X)                                               \
  X(sw_64x16_s6_t3_f32, 64, 16, 1, 1, WS, float, 1, 3, 1, 6)                    \
  X(sw_64x32_s6_t3_f32, 64, 32, 1, 1, WS, float, 1, 3, 1, 6)                    \
  X(swpp_64x32_t3_f32, 64, 32, 1, 1, PP, float, 1, 3, 1, 0)                     \
  X(swpp_64x64_t3_f32, 64, 64, 1, 1, PP, float, 1, 3, 1, 0)                     \
  X(swco_128x32_t3_f32, 128, 32, 1, 1, CO, float, 1, 3, 1, 0)

// wave-quantization tiles for mid M
#define ISOEXEC_MM_SM90_TU11(X)                                               \
  X(co_256x128, 256, 128, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0)          \
  X(co_128x192, 128, 192, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0)          \
  X(co_256x64, 256, 64, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0)

// depth-1 fold (two segments per CTA: pik's m = 2 at TP4, G = 8), fp32 node
#define ISOEXEC_MM_SM90_TU12(X)                                               \
  X(sw_64x16_s10_t1_f32, 64, 16, 1, 1, WS, float, 1, 1, 1, 10)                \
  X(swpp_64x32_t1_f32, 64, 32, 1, 1, PP, float, 1, 1, 1, 0)                   \
  X(ws_64x128_t1_f32, 64, 128, 1, 1, WS, float, 1, 1, 0, 0)                   \
  X(pp_64x128_t1_f32, 64, 128, 1, 1, PP, float, 1, 1, 0, 0)                   \
  X(co_128x128_t1_f32, 128, 128, 1, 1, CO, float, 1, 1, 0, 0)

// decode-M fp32 node tiles: narrow weight-row tiles with a bounded pipeline, so that a small-M rank fills every
// SM with whole-K tiles (no cross-CTA reduction; same chains, same fold): t3 serves 1, 2, 4 and 8 leaves
#define ISOEXEC_MM_SM90_TU13(X)                                               \
  X(ws_64x16_s8_t3_f32, 64, 16, 1, 1, WS, float, 1, 3, 0, 8)                  \
  X(ws_64x32_s8_t3_f32, 64, 32, 1, 1, WS, float, 1, 3, 0, 8)

#define ISOEXEC_MM_SM90_TU14(X)                                               \
  X(sw_64x64_s6_t3_f32, 64, 64, 1, 1, WS, float, 1, 3, 1, 6)                  \
  X(sw_64x48_s6_t3_f32, 64, 48, 1, 1, WS, float, 1, 3, 1, 6)

#define ISOEXEC_MM_SM90_TU15(X)                                               \
  X(sw_64x16_s16_t3_f32, 64, 16, 1, 1, WS, float, 1, 3, 1, 16)                \
  X(sw_64x32_s12_t3_f32, 64, 32, 1, 1, WS, float, 1, 3, 1, 12)                \
  X(sw_64x64_s8_t3_f32, 64, 64, 1, 1, WS, float, 1, 3, 1, 8)

// swapped fp32 fold, token tiles for M in (64, 128] and, at one leaf, M in (256, 512] (<= 4 token tiles)
#define ISOEXEC_MM_SM90_TU16(X)                                               \
  X(sw_64x96_s6_t3_f32, 64, 96, 1, 1, WS, float, 1, 3, 1, 6)                  \
  X(sw_64x128_s4_t3_f32, 64, 128, 1, 1, WS, float, 1, 3, 1, 4)                \
  X(sw_64x128_s6_t3_f32, 64, 128, 1, 1, WS, float, 1, 3, 1, 6)

// depth-2 fold (four segments per CTA: pik's m = 4 at TP2), fp32 node: the 4-leaf node in one pass without the
// depth-3 configurations' third parked fragment (registers) and without the pair plan's workspace round trip
#define ISOEXEC_MM_SM90_TU17(X)                                               \
  X(ws_64x128_t2_f32, 64, 128, 1, 1, WS, float, 1, 2, 0, 0)                   \
  X(pp_64x128_t2_f32, 64, 128, 1, 1, PP, float, 1, 2, 0, 0)                   \
  X(co_128x128_t2_f32, 128, 128, 1, 1, CO, float, 1, 2, 0, 0)                 \
  X(co_128x64_t2_f32, 128, 64, 1, 1, CO, float, 1, 2, 0, 0)                   \
  X(pp_64x64_t2_f32, 64, 64, 1, 1, PP, float, 1, 2, 0, 0)

// fold tiles sized to the register file: a 64 x BN fp32 fragment per warpgroup is BN/2 registers, and the fold
// keeps levels + 1 of them live (accumulator + parked roots). 128 x 160 / 128 x 192 at depth 1 (m = 2, TP4) and
// 128 x 96 at depth 2 (m = 4, TP2) fit where 128 x 256 cannot; 160 divides N = 5120 (no partial weight tile).
#define ISOEXEC_MM_SM90_TU18(X)                                               \
  X(co_128x160_t1_f32, 128, 160, 1, 1, CO, float, 1, 1, 0, 0)                 \
  X(co_128x192_t1_f32, 128, 192, 1, 1, CO, float, 1, 1, 0, 0)                 \
  X(co_128x160_f32, 128, 160, 1, 1, CO, float, 1, 0, 0, 0)                    \
  X(co_128x96_t2_f32, 128, 96, 1, 1, CO, float, 1, 2, 0, 0)                   \
  X(pp_64x160_t1_f32, 64, 160, 1, 1, PP, float, 1, 1, 0, 0)

#define ISOEXEC_MM_SM90_NTU 19

// Push variants (Gemm kPush: the row-parallel reduction's wire routed from the epilogue, mm_sm90_push.cuh) of
// the fp32 node configurations the decode node plans pick (ops.choose_node_config at the RL sites, TP 2/4/8,
// M <= 1024). Same mainloop, same accumulator; only where each element is stored differs.
#define ISOEXEC_MM_SM90_PUSH0(X)                                              \
  X(ws_64x64_f32, 64, 64, 1, 1, WS, float, 1, 0, 0, 0)                        \
  X(ws_64x128_t1_f32, 64, 128, 1, 1, WS, float, 1, 1, 0, 0)                   \
  X(ws_64x128_t3_f32, 64, 128, 1, 1, WS, float, 1, 3, 0, 0)                   \
  X(ws_64x16_s8_t3_f32, 64, 16, 1, 1, WS, float, 1, 3, 0, 8)                  \
  X(ws_64x64_t3_f32, 64, 64, 1, 1, WS, float, 1, 3, 0, 0)                     \
  X(ws_64x32_t3_f32, 64, 32, 1, 1, WS, float, 1, 3, 0, 0)                     \
  X(ws_64x32_s8_t3_f32, 64, 32, 1, 1, WS, float, 1, 3, 0, 8)

#define ISOEXEC_MM_SM90_PUSH1(X)                                              \
  X(pp_64x128_t1_f32, 64, 128, 1, 1, PP, float, 1, 1, 0, 0)                   \
  X(co_128x128_t1_f32, 128, 128, 1, 1, CO, float, 1, 1, 0, 0)                 \
  X(co_128x128_f32, 128, 128, 1, 1, CO, float, 1, 0, 0, 0)                    \
  X(co_128x64_t3_f32, 128, 64, 1, 1, CO, float, 1, 3, 0, 0)

#define ISOEXEC_MM_SM90_PUSH2(X)                                              \
  X(sw_64x16_s10_t1_f32, 64, 16, 1, 1, WS, float, 1, 1, 1, 10)                \
  X(sw_64x16_s6_t3_f32, 64, 16, 1, 1, WS, float, 1, 3, 1, 6)                  \
  X(sw_64x16_s16_t3_f32, 64, 16, 1, 1, WS, float, 1, 3, 1, 16)                \
  X(sw_64x32_s6_t3_f32, 64, 32, 1, 1, WS, float, 1, 3, 1, 6)                  \
  X(sw_64x32_s12_t3_f32, 64, 32, 1, 1, WS, float, 1, 3, 1, 12)

#define ISOEXEC_MM_SM90_PUSH3(X)                                              \
  X(sw_64x48_s6_t3_f32, 64, 48, 1, 1, WS, float, 1, 3, 1, 6)                  \
  X(sw_64x64_s6_t3_f32, 64, 64, 1, 1, WS, float, 1, 3, 1, 6)                  \
  X(sw_64x64_s8_t3_f32, 64, 64, 1, 1, WS, float, 1, 3, 1, 8)                  \
  X(sw_64x96_s6_t3_f32, 64, 96, 1, 1, WS, float, 1, 3, 1, 6)                  \
  X(sw_64x128_s6_t3_f32, 64, 128, 1, 1, WS, float, 1, 3, 1, 6)

#define ISOEXEC_MM_SM90_PUSH4(X)                                              \
  X(swpp_64x32_t1_f32, 64, 32, 1, 1, PP, float, 1, 1, 1, 0)                   \
  X(swpp_64x64_t3_f32, 64, 64, 1, 1, PP, float, 1, 3, 1, 0)                   \
  X(swpp_64x32_t3_f32, 64, 32, 1, 1, PP, float, 1, 3, 1, 0)                   \
  X(swco_128x32_t3_f32, 128, 32, 1, 1, CO, float, 1, 3, 1, 0)

#define ISOEXEC_MM_SM90_PUSH5(X) ISOEXEC_MM_SM90_TU17(X)

#define ISOEXEC_MM_SM90_NPUSH 6

#define ISOEXEC_MM_SM90_PUSH_ALL(X)                                                                 \
  ISOEXEC_MM_SM90_PUSH0(X) ISOEXEC_MM_SM90_PUSH1(X) ISOEXEC_MM_SM90_PUSH2(X) ISOEXEC_MM_SM90_PUSH3(X) \
  ISOEXEC_MM_SM90_PUSH4(X) ISOEXEC_MM_SM90_PUSH5(X)

#define ISOEXEC_MM_SM90_ALL(X)                                   \
  ISOEXEC_MM_SM90_TU0(X) ISOEXEC_MM_SM90_TU1(X) ISOEXEC_MM_SM90_TU2(X) ISOEXEC_MM_SM90_TU3(X) \
  ISOEXEC_MM_SM90_TU4(X) ISOEXEC_MM_SM90_TU5(X) ISOEXEC_MM_SM90_TU6(X) ISOEXEC_MM_SM90_TU7(X) \
  ISOEXEC_MM_SM90_TU8(X) ISOEXEC_MM_SM90_TU9(X) ISOEXEC_MM_SM90_TU10(X) ISOEXEC_MM_SM90_TU11(X) \
  ISOEXEC_MM_SM90_TU12(X) ISOEXEC_MM_SM90_TU13(X) ISOEXEC_MM_SM90_TU14(X) ISOEXEC_MM_SM90_TU15(X) \
  ISOEXEC_MM_SM90_TU16(X) ISOEXEC_MM_SM90_TU17(X) ISOEXEC_MM_SM90_TU18(X)

#define ISOEXEC_MM_SM90_KS_WS cutlass::gemm::KernelTmaWarpSpecialized
#define ISOEXEC_MM_SM90_ES_WS cutlass::epilogue::TmaWarpSpecialized
#define ISOEXEC_MM_SM90_KS_PP cutlass::gemm::KernelTmaWarpSpecializedPingpong
#define ISOEXEC_MM_SM90_ES_PP cutlass::epilogue::TmaWarpSpecialized
#define ISOEXEC_MM_SM90_KS_CO cutlass::gemm::KernelTmaWarpSpecializedCooperative
#define ISOEXEC_MM_SM90_ES_CO cutlass::epilogue::TmaWarpSpecializedCooperative
#define ISOEXEC_MM_SM90_SN_WS "ws"
#define ISOEXEC_MM_SM90_SN_PP "pingpong"
#define ISOEXEC_MM_SM90_SN_CO "cooperative"

#define ISOEXEC_MM_SM90_TYPE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST)                                     \
  ::isoexec_mm_sm90::Gemm<BM, BN, CM, CN, ISOEXEC_MM_SM90_KS_##S, ISOEXEC_MM_SM90_ES_##S, ED, LV, SW, ST>

#define ISOEXEC_MM_SM90_DEFINE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST)                                   \
  namespace isoexec_mm_sm90 {                                                                          \
  int run_##name(LaunchArgs const& a) { return ISOEXEC_MM_SM90_TYPE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST)::run(a); } \
  int stages_##name() { return ISOEXEC_MM_SM90_TYPE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST)::Stages; } \
  }

#define ISOEXEC_MM_SM90_DECLARE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST)                                  \
  namespace isoexec_mm_sm90 {                                                                          \
  int run_##name(LaunchArgs const& a);                                                                 \
  int stages_##name();                                                                                 \
  }

#define ISOEXEC_MM_SM90_PUSH_TYPE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST)                                \
  ::isoexec_mm_sm90::Gemm<BM, BN, CM, CN, ISOEXEC_MM_SM90_KS_##S, ISOEXEC_MM_SM90_ES_##S, ED, LV, SW, ST, true>

#define ISOEXEC_MM_SM90_PUSH_DEFINE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST)                              \
  namespace isoexec_mm_sm90 {                                                                          \
  int run_push_##name(LaunchArgs const& a) {                                                           \
    return ISOEXEC_MM_SM90_PUSH_TYPE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST)::run(a);             \
  }                                                                                                    \
  }

#define ISOEXEC_MM_SM90_PUSH_DECLARE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST)                             \
  namespace isoexec_mm_sm90 {                                                                          \
  int run_push_##name(LaunchArgs const& a);                                                            \
  }
