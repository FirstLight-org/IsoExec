// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "record.cuh"

namespace kda_sm100 {
struct DecRecParams {
  const uint16_t *q, *k, *v;       // [N][H][128]
  const void *g, *beta;            // [N][H][128], [N][H]
  int g_bf16, beta_bf16;
  int N, H;
  RecRef rec;
  const int *slots;                // [N] (negative: NULL lane, output +0, nothing written)
  uint16_t *o;                     // [N][H][128]
  // the row kernel's hand-off to the state pass, per (sequence, head): w, qg, u [128] bf16, Mq row [64]
  // bf16, and pos (-1: NULL lane)
  uint16_t *wW, *wQG, *wU, *wMQ;
  int *wpos;
  int null_slot;                   // a slot id that is also a NULL lane (an engine's null block; -1: none)
  // Fused-input form (0 / nullptr = the plain form above). qkv_ld: elements between consecutive tokens of
  // q, k, v (their head rows stay 128-contiguous), e.g. the columns of one wider projection output.
  // gate_f: when set, g is the raw bf16 forget projection f [N][g_ld] and the row kernel evaluates the
  // gate stage itself (layer.cu gate_fwd: lb (*) sigmoid(e(A_log_h) (*) (bf(f) (+) dt_bias_c))).
  // beta_raw: when set, beta is the raw bf16 beta projection b [N][beta_ld] and the row kernel applies
  // layer.cu beta_fwd's rn(sigmoid(bf(b))). Same operations in the same order: the same bits.
  int64_t qkv_ld;
  int gate_f;
  int64_t g_ld;
  const float *dt_bias, *A_log;
  float lb;
  int beta_raw;
  int64_t beta_ld;
  uint16_t *conv_state;  // BF16 [slot][3*H*D][3], arbitrary page stride
  const float *conv_weight;  // FP32 [3*H*D][4]
  int64_t conv_slot_stride;
  // 0: channel-major windows [slot][3*H*D][3]. Otherwise tap-major [slot][3][conv_tap_stride] (vLLM's
  // state-length-first conv layout): tap t of channel c at t * conv_tap_stride + c.
  int64_t conv_tap_stride;
  // Fused gated RMS norm of the output rows (layer.cu gnorm_fwd_kernel's program, per (sequence, head) row of 128):
  // gn_y == nullptr leaves it to the separate kernel. The state pass then runs in clusters of the four value slices
  // of one head, which exchange their slices' partial sums of squares through distributed shared memory.
  const uint16_t *gn_z;   // [N][gn_z_ld] bf16 gate rows; head h at columns [128 h, 128 h + 128)
  int64_t gn_z_ld;
  const void *gn_w;       // [128] bf16 (gn_w_bf16) or fp32
  int gn_w_bf16;
  float gn_eps;
  uint16_t *gn_y;         // [N][H][128] bf16
};
}  // namespace kda_sm100
