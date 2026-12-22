// The compiled configuration table. segments.py::_CONFIGS mirrors it and ops.config_ids() checks both
// directions, so the two cannot drift. Grouped by translation unit only to parallelise the build.
//
// X(name, BM, BN, CM, CN, schedule, ElementD, out_fp32, levels, swap, stages, stash)
//   swap: tokens on the wgmma N side (see Gemm::kSwap); stages: 0 = all of shared memory
//   stash: tree levels kept in a per-CTA global slot rather than registers (cooperative only)
//   schedule: WS (one consumer warpgroup, one tile per CTA), PP (pingpong, persistent),
//             CO (cooperative, persistent)
#pragma once

// bf16 out, single chain per batch: the plain mm and the pik leaf wire
#define ISOEXEC_MM_SM90_TU0(X)                                   \
  X(ws_64x16, 64, 16, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 0, 0)       \
  X(ws_64x32, 64, 32, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 0, 0)       \
  X(ws_64x64, 64, 64, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 0, 0)       \
  X(ws_64x128, 64, 128, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 0, 0)

#define ISOEXEC_MM_SM90_TU1(X)                                   \
  X(pp_64x128, 64, 128, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 0, 0, 0)     \
  X(pp_64x256, 64, 256, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 0, 0, 0)     \
  X(pp_128x128, 128, 128, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 0, 0, 0)   \
  X(co_128x64, 128, 64, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0)

#define ISOEXEC_MM_SM90_TU2(X)                                   \
  X(co_128x128, 128, 128, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0)   \
  X(co_128x256, 128, 256, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0)   \
  X(co_128x256_c2, 128, 256, 2, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0)

#define ISOEXEC_MM_SM90_TU3(X)                                   \
  X(co_256x128_c2, 256, 128, 1, 2, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0) \
  X(co_128x128_c2, 128, 128, 2, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0) \
  X(pp_128x128_c2, 128, 128, 2, 1, PP, cutlass::bfloat16_t, 0, 0, 0, 0, 0)

// fp32 out, single chain per batch: segment roots for the split execution (combine kernel after)
#define ISOEXEC_MM_SM90_TU4(X)                                   \
  X(ws_64x64_f32, 64, 64, 1, 1, WS, float, 1, 0, 0, 0, 0)                 \
  X(co_128x128_f32, 128, 128, 1, 1, CO, float, 1, 0, 0, 0, 0)             \
  X(co_128x256_f32, 128, 256, 2, 1, CO, float, 1, 0, 0, 0, 0)

// onchip fold, up to 8 segments per CTA: bf16 root (the mm at S > 1) and fp32 node (pik node wire)
#define ISOEXEC_MM_SM90_TU5(X)                                   \
  X(ws_64x32_t3, 64, 32, 1, 1, WS, cutlass::bfloat16_t, 0, 3, 0, 0, 0)    \
  X(ws_64x64_t3, 64, 64, 1, 1, WS, cutlass::bfloat16_t, 0, 3, 0, 0, 0)    \
  X(co_128x64_t3, 128, 64, 1, 1, CO, cutlass::bfloat16_t, 0, 3, 0, 0, 0)

#define ISOEXEC_MM_SM90_TU6(X)                                   \
  X(ws_64x32_t3_f32, 64, 32, 1, 1, WS, float, 1, 3, 0, 0, 0)              \
  X(ws_64x64_t3_f32, 64, 64, 1, 1, WS, float, 1, 3, 0, 0, 0)              \
  X(ws_64x128_t3_f32, 64, 128, 1, 1, WS, float, 1, 3, 0, 0, 0)            \
  X(co_128x64_t3_f32, 128, 64, 1, 1, CO, float, 1, 3, 0, 0, 0)

// swapped operands (tokens on the wgmma N side) for decode M: sw_<weight rows>x<tokens>_s<stages>
#define ISOEXEC_MM_SM90_TU7(X)                                                \
  X(sw_64x8_s6, 64, 8, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 6, 0)               \
  X(sw_64x16_s6, 64, 16, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 6, 0)             \
  X(sw_64x32_s6, 64, 32, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 6, 0)             \
  X(sw_64x64_s6, 64, 64, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 6, 0)

#define ISOEXEC_MM_SM90_TU8(X)                                                \
  X(sw_64x16_s10, 64, 16, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 10, 0)           \
  X(sw_64x32_s10, 64, 32, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 10, 0)           \
  X(swpp_64x16, 64, 16, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 1, 0, 0)              \
  X(swpp_64x32, 64, 32, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 1, 0, 0)              \
  X(swpp_64x64, 64, 64, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 1, 0, 0)

#define ISOEXEC_MM_SM90_TU9(X)                                                \
  X(swco_128x16, 128, 16, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0)            \
  X(swco_128x32, 128, 32, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0)            \
  X(swco_128x64, 128, 64, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0)            \
  X(sw_64x128_s6, 64, 128, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 6, 0)

// swapped onchip fold, fp32 node (pik node wire at decode M)
#define ISOEXEC_MM_SM90_TU10(X)                                               \
  X(sw_64x16_s6_t3_f32, 64, 16, 1, 1, WS, float, 1, 3, 1, 6, 0)                    \
  X(sw_64x32_s6_t3_f32, 64, 32, 1, 1, WS, float, 1, 3, 1, 6, 0)                    \
  X(swpp_64x32_t3_f32, 64, 32, 1, 1, PP, float, 1, 3, 1, 0, 0)                     \
  X(swpp_64x64_t3_f32, 64, 64, 1, 1, PP, float, 1, 3, 1, 0, 0)                     \
  X(swco_128x32_t3_f32, 128, 32, 1, 1, CO, float, 1, 3, 1, 0, 0)

// wave-quantization tiles for mid M
#define ISOEXEC_MM_SM90_TU11(X)                                               \
  X(co_256x128, 256, 128, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0)          \
  X(co_128x192, 128, 192, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0)          \
  X(co_256x64, 256, 64, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0)

// depth-1 fold (two segments per CTA: pik's m = 2 at TP4, G = 8), fp32 node
#define ISOEXEC_MM_SM90_TU12(X)                                               \
  X(sw_64x16_s10_t1_f32, 64, 16, 1, 1, WS, float, 1, 1, 1, 10, 0)                \
  X(swpp_64x32_t1_f32, 64, 32, 1, 1, PP, float, 1, 1, 1, 0, 0)                   \
  X(ws_64x128_t1_f32, 64, 128, 1, 1, WS, float, 1, 1, 0, 0, 0)                   \
  X(pp_64x128_t1_f32, 64, 128, 1, 1, PP, float, 1, 1, 0, 0, 0)                   \
  X(co_128x128_t1_f32, 128, 128, 1, 1, CO, float, 1, 1, 0, 0, 0)

// Column-parallel occupancy and wave-quantization tiles (RL shapes). Same program as every
// configuration above; they differ in which CTA owns which output tile and how many CTAs share an SM.
// ws_*_s<n>: a stage count below "all of shared memory", so two or three CTAs share an SM and a grid of
// 1.1 .. 2 waves of tiles runs as one.
#define ISOEXEC_MM_SM90_TU13(X)                                               \
  X(ws_64x64_s4, 64, 64, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 4, 0)            \
  X(ws_64x96_s4, 64, 96, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 4, 0)            \
  X(ws_64x128_s4, 64, 128, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 4, 0)          \
  X(ws_64x192_s3, 64, 192, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 3, 0)          \
  X(ws_128x128_s3, 128, 128, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 3, 0)

// swapped operands with wider token tiles (mixed decode + prompt M up to ~1k): the token extent is cut in
// multiples of 8 instead of 64, so M = 280 or 812 wastes few rows
#define ISOEXEC_MM_SM90_TU14(X)                                               \
  X(swco_128x96, 128, 96, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0)            \
  X(swco_128x128, 128, 128, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0)          \
  X(swco_128x160, 128, 160, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0)          \
  X(swco_128x192, 128, 192, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0)

#define ISOEXEC_MM_SM90_TU15(X)                                               \
  X(swpp_64x96, 64, 96, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 1, 0, 0)              \
  X(swpp_64x128, 64, 128, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 1, 0, 0)            \
  X(swpp_64x192, 64, 192, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 1, 0, 0)            \
  X(sw_64x96_s4, 64, 96, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 4, 0)             \
  X(sw_64x128_s3, 64, 128, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 3, 0)

// wider/narrower weight tiles and the other cluster shapes for large M
#define ISOEXEC_MM_SM90_TU16(X)                                               \
  X(co_128x160, 128, 160, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0)            \
  X(co_128x224, 128, 224, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0)            \
  X(pp_64x192, 64, 192, 1, 1, PP, cutlass::bfloat16_t, 0, 0, 0, 0, 0)              \
  X(co_128x256_c12, 128, 256, 1, 2, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0)        \
  X(co_256x128_c21, 256, 128, 2, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0)

// Column-parallel swapped tiles whose cluster runs along the tokens, so one TMA multicast of a
// weight tile feeds every token tile (the weight streams from HBM once at mixed M), and token / weight extents cut
// so a launch is close to a whole number of waves at the RL shapes.
#define ISOEXEC_MM_SM90_TU17(X)                                        \
  X(swco_128x144_c12, 128, 144, 1, 2, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0) \
  X(swco_128x128_c12, 128, 128, 1, 2, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0) \
  X(swco_128x192_c12, 128, 192, 1, 2, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0) \
  X(swco_128x256_c12, 128, 256, 1, 2, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0)

#define ISOEXEC_MM_SM90_TU18(X)                                        \
  X(swco_128x208_c14, 128, 208, 1, 4, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0) \
  X(swco_128x176_c14, 128, 176, 1, 4, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0) \
  X(swco_128x256_c14, 128, 256, 1, 4, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0) \
  X(swco_128x96_c14, 128, 96, 1, 4, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0)

#define ISOEXEC_MM_SM90_TU19(X)                                        \
  X(sw_64x48_s8, 64, 48, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 8, 0) \
  X(sw_64x112_s6, 64, 112, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 6, 0) \
  X(sw_64x80_s8, 64, 80, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 8, 0) \
  X(sw_64x144_s5, 64, 144, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 1, 5, 0)

#define ISOEXEC_MM_SM90_TU20(X)                                        \
  X(ws_64x80_s8, 64, 80, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 8, 0) \
  X(ws_64x112_s6, 64, 112, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 6, 0) \
  X(ws_64x144_s6, 64, 144, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 6, 0) \
  X(ws_64x176_s5, 64, 176, 1, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 5, 0)

// Clusters that multicast both operands (swapped: 4 weight tiles x 2 token tiles; plain: 4 token tiles
// share one weight tile), cutting the L2 -> SM operand traffic per CTA at mixed M.
#define ISOEXEC_MM_SM90_TU21(X)                                        \
  X(swco_128x144_c42, 128, 144, 4, 2, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0) \
  X(swco_128x128_c42, 128, 128, 4, 2, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0) \
  X(swco_128x192_c42, 128, 192, 4, 2, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0) \
  X(swco_128x96_c42, 128, 96, 4, 2, CO, cutlass::bfloat16_t, 0, 0, 1, 0, 0)

#define ISOEXEC_MM_SM90_TU22(X)                                        \
  X(ws_64x80_c41, 64, 80, 4, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 0, 0) \
  X(ws_64x96_c41, 64, 96, 4, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 0, 0) \
  X(ws_64x128_c41, 64, 128, 4, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 0, 0) \
  X(ws_64x144_c41, 64, 144, 4, 1, WS, cutlass::bfloat16_t, 0, 0, 0, 0, 0)


// decode-M fp32 node tiles: narrow weight-row tiles with a bounded pipeline, so that a small-M rank fills every
// SM with whole-K tiles (no cross-CTA reduction; same chains, same fold): t3 serves 1, 2, 4 and 8 leaves
#define ISOEXEC_MM_SM90_TU23(X)                                               \
  X(ws_64x16_s8_t3_f32, 64, 16, 1, 1, WS, float, 1, 3, 0, 8, 0)                  \
  X(ws_64x32_s8_t3_f32, 64, 32, 1, 1, WS, float, 1, 3, 0, 8, 0)

#define ISOEXEC_MM_SM90_TU24(X)                                               \
  X(sw_64x64_s6_t3_f32, 64, 64, 1, 1, WS, float, 1, 3, 1, 6, 0)                  \
  X(sw_64x48_s6_t3_f32, 64, 48, 1, 1, WS, float, 1, 3, 1, 6, 0)

#define ISOEXEC_MM_SM90_TU25(X)                                               \
  X(sw_64x16_s16_t3_f32, 64, 16, 1, 1, WS, float, 1, 3, 1, 16, 0)                \
  X(sw_64x32_s12_t3_f32, 64, 32, 1, 1, WS, float, 1, 3, 1, 12, 0)                \
  X(sw_64x64_s8_t3_f32, 64, 64, 1, 1, WS, float, 1, 3, 1, 8, 0)

// swapped fp32 fold, token tiles for M in (64, 128] and, at one leaf, M in (256, 512] (<= 4 token tiles)
#define ISOEXEC_MM_SM90_TU26(X)                                               \
  X(sw_64x96_s6_t3_f32, 64, 96, 1, 1, WS, float, 1, 3, 1, 6, 0)                  \
  X(sw_64x128_s4_t3_f32, 64, 128, 1, 1, WS, float, 1, 3, 1, 4, 0)                \
  X(sw_64x128_s6_t3_f32, 64, 128, 1, 1, WS, float, 1, 3, 1, 6, 0)

// large-M onchip folds on the 128x128 cooperative tile: 4 and 8 segments per CTA. The lowest tree level waits
// in registers, the levels above it in a per-CTA global (L2-resident) slot (`s`). fp32 node (pik node wire)
// and bf16 root (TP1: the whole tree on one device, rounded once where it is stored)
#define ISOEXEC_MM_SM90_TU27(X)                                                 \
  X(co_128x128_t2s1_f32, 128, 128, 1, 1, CO, float, 1, 2, 0, 0, 1)

#define ISOEXEC_MM_SM90_TU28(X)                                                 \
  X(co_128x128_t3s2, 128, 128, 1, 1, CO, cutlass::bfloat16_t, 0, 3, 0, 0, 2)

// large-M single chains whose epilogue overlaps the next tile: pingpong fp32 roots (one leaf per rank, a short K
// extent: the fp32 store of one consumer's tile runs under the other consumer's mainloop)
#define ISOEXEC_MM_SM90_TU29(X)                                                 \
  X(pp_128x128_f32, 128, 128, 1, 1, PP, float, 1, 0, 0, 0, 0)                   \
  X(pp_64x256_f32, 64, 256, 1, 1, PP, float, 1, 0, 0, 0, 0)                     \
  X(pp_128x128_c2_f32, 128, 128, 2, 1, PP, float, 1, 0, 0, 0, 0)                \
  X(co_128x128_t3s1, 128, 128, 1, 1, CO, cutlass::bfloat16_t, 0, 3, 0, 0, 1)    \
  X(co_128x128_t3, 128, 128, 1, 1, CO, cutlass::bfloat16_t, 0, 3, 0, 0, 0)      \
  X(co_128x128_t2_f32, 128, 128, 1, 1, CO, float, 1, 2, 0, 0, 0)

// 176-wide weight tiles. N 3584 = 20.4 x 176, so M 1500 (12 x 21 tiles) and M 3072 (24 x 21) run 1.91 /
// 3.82 waves of 132 SMs (co_128x192: 1.73 / 2.55 with 256x128). Needs the extended GMMA shapes
// (CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED, _extension.py): without them a 176-wide tile is 11 n16 wgmmas.
// (168, cuBLAS's width here, fails CuTe's epilogue tile divisibility in this CUTLASS.)
#define ISOEXEC_MM_SM90_TU30(X)                                        \
  X(co_128x176, 128, 176, 1, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0) \
  X(co_128x176_c21, 128, 176, 2, 1, CO, cutlass::bfloat16_t, 0, 0, 0, 0, 0)

#define ISOEXEC_MM_SM90_NTU 31

// The same configurations (same mainloop, same bits) with the chunk epilogue (kEpi = 2, mm_sm90_chunk.cuh): the
// producer K1 of the fused large-M row-parallel site. Cooperative fp32 node configs only. Own translation unit.
#define ISOEXEC_MM_SM90_CHUNK(X)                                                \
  X(co_128x128_f32, 128, 128, 1, 1, CO, float, 1, 0, 0, 0, 0)                \
  X(co_128x256_f32, 128, 256, 2, 1, CO, float, 1, 0, 0, 0, 0)                \
  X(co_128x128_t1_f32, 128, 128, 1, 1, CO, float, 1, 1, 0, 0, 0)             \
  X(co_128x128_t2_f32, 128, 128, 1, 1, CO, float, 1, 2, 0, 0, 0)

#define ISOEXEC_MM_SM90_CHUNK_TYPE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST, SX)                             \
  ::isoexec_mm_sm90::Gemm<BM, BN, CM, CN, ISOEXEC_MM_SM90_KS_##S, ISOEXEC_MM_SM90_ES_##S, ED, LV, SW, ST, SX, 2>

#define ISOEXEC_MM_SM90_CHUNK_DEFINE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST, SX)                           \
  namespace isoexec_mm_sm90 {                                                                                    \
  int run_chunk_##name(LaunchArgs const& a) {                                                                    \
    return ISOEXEC_MM_SM90_CHUNK_TYPE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST, SX)::run(a);             \
  }                                                                                                              \
  }

#define ISOEXEC_MM_SM90_CHUNK_DECLARE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST, SX)                          \
  namespace isoexec_mm_sm90 {                                                                                    \
  int run_chunk_##name(LaunchArgs const& a);                                                                     \
  }

#define ISOEXEC_MM_SM90_ALL(X)                                   \
  ISOEXEC_MM_SM90_TU0(X) ISOEXEC_MM_SM90_TU1(X) ISOEXEC_MM_SM90_TU2(X) ISOEXEC_MM_SM90_TU3(X) \
  ISOEXEC_MM_SM90_TU4(X) ISOEXEC_MM_SM90_TU5(X) ISOEXEC_MM_SM90_TU6(X) ISOEXEC_MM_SM90_TU7(X) \
  ISOEXEC_MM_SM90_TU8(X) ISOEXEC_MM_SM90_TU9(X) ISOEXEC_MM_SM90_TU10(X) ISOEXEC_MM_SM90_TU11(X) \
  ISOEXEC_MM_SM90_TU12(X) ISOEXEC_MM_SM90_TU13(X) ISOEXEC_MM_SM90_TU14(X) ISOEXEC_MM_SM90_TU15(X) \
  ISOEXEC_MM_SM90_TU16(X) ISOEXEC_MM_SM90_TU17(X) ISOEXEC_MM_SM90_TU18(X) ISOEXEC_MM_SM90_TU19(X) \
  ISOEXEC_MM_SM90_TU20(X) ISOEXEC_MM_SM90_TU21(X) ISOEXEC_MM_SM90_TU22(X) ISOEXEC_MM_SM90_TU23(X) \
  ISOEXEC_MM_SM90_TU24(X) ISOEXEC_MM_SM90_TU25(X) ISOEXEC_MM_SM90_TU26(X) ISOEXEC_MM_SM90_TU27(X) \
  ISOEXEC_MM_SM90_TU28(X) ISOEXEC_MM_SM90_TU29(X) ISOEXEC_MM_SM90_TU30(X)

#define ISOEXEC_MM_SM90_KS_WS cutlass::gemm::KernelTmaWarpSpecialized
#define ISOEXEC_MM_SM90_ES_WS cutlass::epilogue::TmaWarpSpecialized
#define ISOEXEC_MM_SM90_KS_PP cutlass::gemm::KernelTmaWarpSpecializedPingpong
#define ISOEXEC_MM_SM90_ES_PP cutlass::epilogue::TmaWarpSpecialized
#define ISOEXEC_MM_SM90_KS_CO cutlass::gemm::KernelTmaWarpSpecializedCooperative
#define ISOEXEC_MM_SM90_ES_CO cutlass::epilogue::TmaWarpSpecializedCooperative
#define ISOEXEC_MM_SM90_SN_WS "ws"
#define ISOEXEC_MM_SM90_SN_PP "pingpong"
#define ISOEXEC_MM_SM90_SN_CO "cooperative"

#define ISOEXEC_MM_SM90_TYPE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST, SX)                                     \
  ::isoexec_mm_sm90::Gemm<BM, BN, CM, CN, ISOEXEC_MM_SM90_KS_##S, ISOEXEC_MM_SM90_ES_##S, ED, LV, SW, ST, SX>

#define ISOEXEC_MM_SM90_DEFINE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST, SX)                                   \
  namespace isoexec_mm_sm90 {                                                                          \
  int run_##name(LaunchArgs const& a) { return ISOEXEC_MM_SM90_TYPE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST, SX)::run(a); } \
  int stages_##name() { return ISOEXEC_MM_SM90_TYPE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST, SX)::Stages; } \
  }

#define ISOEXEC_MM_SM90_DECLARE(name, BM, BN, CM, CN, S, ED, F32, LV, SW, ST, SX)                                  \
  namespace isoexec_mm_sm90 {                                                                          \
  int run_##name(LaunchArgs const& a);                                                                 \
  int stages_##name();                                                                                 \
  }
