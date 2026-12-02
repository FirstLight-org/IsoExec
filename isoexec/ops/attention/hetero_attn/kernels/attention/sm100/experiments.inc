// Included by ext.cu under -DHETERO_SM100_EXPERIMENTS only. NOT the recipe: configurations that
// revert one recipe deviation at a time (or change the exp column set) so its cost can be priced.
//   hetero_attn_fwd_exp(q, k, v, out, lse, causal, scale_log2_bits, config)
// `config` indexes HETERO_EXP_LIST below. G = 4 (Hq32/Hkv8) and G = 8 (Hq16/Hkv2).

// groups_to_pairs: hetero_attn_sm100.cuh.
/** FA4 fragment rule (softmax.py apply_exp2_convert): 4 fragments of 32, pair step k = 2*(p%16):
 *  emulated iff !(k % freq < freq - res || j == 3 || j < start). */
constexpr uint64_t fa4_pairs(int freq, int res, int start) {
  uint64_t m = 0;
  for (int p = 0; p < 64; ++p) {
    const int j = p / 16, k = 2 * (p % 16);
    if (!(k % freq < freq - res || j >= 3 || j < start)) m |= 1ull << p;
  }
  return m;
}
constexpr uint64_t kEmuFoundation = fa4_pairs(8, 4, 1);    // d128_prologue's set, 32 columns
constexpr uint64_t kEmuFa4Causal = fa4_pairs(16, 4, 1);    // FA4 HEAD hd128 causal, 16 columns
constexpr uint64_t kEmuFa4Full = fa4_pairs(10, 4, 1);      // FA4 HEAD hd128 non-causal 2cta, 24
constexpr uint64_t kEmuG1 = groups_to_pairs(0x0202);       // c>>3 in {1,9}: 16 columns
constexpr uint64_t kEmuG3 = groups_to_pairs(0x0222);       // {1,5,9}: 24 columns
constexpr uint64_t kEmuG6 = groups_to_pairs(0x2A2A);       // {1,3,5,9,11,13}: 48 columns
constexpr uint64_t kEmuG8 = groups_to_pairs(0xAAAA);       // odd groups: 64 columns
constexpr uint64_t kEmuG5 = groups_to_pairs(0x2A22);       // {1,5,9,11,13}: 40 columns
constexpr uint64_t kEmuG7 = groups_to_pairs(0x2AAA);       // {1,3,5,7,9,11,13}: 56 columns
static_assert(kEmuRecipeB == groups_to_pairs(0x2222));
constexpr uint64_t kOptFoundation = kOptFa4Sum | kOptFtzRescale | kOptFastFinal | kOptNoLse;

#define HETERO_EXP_LIST(X)                         \
  X(0, kEmuNone, 0)                                \
  X(1, kEmuRecipeB, 0)                             \
  X(2, kEmuNone, kOptFa4Sum)                       \
  X(3, kEmuRecipeB, kOptFa4Sum)                    \
  X(4, kEmuNone, kOptFtzRescale)                   \
  X(5, kEmuRecipeB, kOptFtzRescale)                \
  X(6, kEmuNone, kOptDescending)                   \
  X(7, kEmuRecipeB, kOptDescending)                \
  X(8, kEmuNone, kOptFastFinal | kOptNoLse)        \
  X(9, kEmuRecipeB, kOptFastFinal | kOptNoLse)     \
  X(10, kEmuFoundation, kOptFoundation)            \
  X(11, kEmuFoundation, 0)                         \
  X(12, kEmuFa4Causal, 0)                          \
  X(13, kEmuFa4Full, 0)                            \
  X(14, kEmuG1, 0)                                 \
  X(15, kEmuG3, 0)                                 \
  X(16, kEmuG6, 0)                                 \
  X(17, kEmuG8, 0)                                 \
  X(18, kEmuRecipeB, kOptFoundation)              \
  X(19, kEmuNone, kOptSumAfter)                    \
  X(20, kEmuRecipeB, kOptSumAfter)                 \
  X(21, kEmuNone, kOptComputeAll)                  \
  X(22, kEmuRecipeB, kOptComputeAll)               \
  X(23, kEmuNone, kOptComputeAll | kOptSumAfter)   \
  X(24, kEmuRecipeB, kOptComputeAll | kOptSumAfter)\
  X(25, kEmuNone, kOptLateArrive)                  \
  X(26, kEmuRecipeB, kOptLateArrive)               \
  X(27, kEmuNone, kOptMax8)                        \
  X(28, kEmuRecipeB, kOptMax8)                    \
  X(29, kEmuNone, kOptProfile)                     \
  X(30, kEmuRecipeB, kOptProfile)                  \
  X(31, kEmuNone, kOptSeq)                         \
  X(32, kEmuRecipeB, kOptSeq)                      \
  X(33, kEmuG6, kOptSeq)                           \
  X(34, kEmuFa4Causal, kOptSeq)                    \
  X(35, kEmuNone, kOptSeq | kOptProfile)           \
  X(36, kEmuRecipeB, kOptSeq | kOptProfile)        \
  X(37, kEmuNone, kOptSplit96)                     \
  X(38, kEmuRecipeB, kOptSplit96)                  \
  X(39, kEmuNone, kOptSplit4)                      \
  X(40, kEmuRecipeB, kOptSplit4)                   \
  X(41, kEmuG6, kOptSplit96)                       \
  X(42, kEmuG6, kOptSplit4)                        \
  X(43, kEmuNone, kOptSpin)                        \
  X(44, kEmuRecipeB, kOptSpin)                     \
  X(45, kEmuNone, kOptSpin | kOptSplit4)           \
  X(46, kEmuRecipeB, kOptSpin | kOptSplit4)        \
  X(47, kEmuG6, kOptSpin | kOptSplit4)             \
  X(48, kEmuNone, kOptAhead1)                      \
  X(49, kEmuRecipeB, kOptAhead1)                   \
  X(50, kEmuNone, kOptAhead1 | kOptSplit4)         \
  X(51, kEmuRecipeB, kOptAhead1 | kOptSplit4)      \
  X(52, kEmuFoundation, kOptFoundation | kOptSumAfter)                  \
  X(53, kEmuFoundation, kOptFoundation | kOptSumAfter | kOptNoMaxnreg)  \
  X(54, kEmuRecipeB, kScheduleOpt | kOptNoMaxnreg) \
  X(55, kEmuFoundation, kOptFoundation | kOptNoMaxnreg) \
  X(56, kEmuRecipeB, kScheduleOpt | kOptSumAfter)  \
  X(57, kEmuRecipeB, kScheduleOpt | (1u << kOptRegShift)) \
  X(58, kEmuRecipeB, kScheduleOpt | (2u << kOptRegShift)) \
  X(59, kEmuRecipeB, kScheduleOpt | (3u << kOptRegShift)) \
  X(60, kEmuFoundation, kOptFoundation | (2u << kOptRegShift)) \
  X(61, kEmuFoundation, kOptFoundation | (3u << kOptRegShift)) \
  X(62, kEmuRecipeB, (2u << kOptRegShift)) \
  X(63, kEmuRecipeB, kOptFa4Sum | (2u << kOptRegShift)) \
  X(64, kEmuFoundation, (2u << kOptRegShift)) \
  X(65, kEmuRecipeB, kOptFoundation | (2u << kOptRegShift)) \
  X(66, kEmuRecipeB, kOptFtzRescale | (2u << kOptRegShift)) \
  X(67, kEmuRecipeB, kOptFastFinal | kOptNoLse | (2u << kOptRegShift)) \
  X(68, kEmuNone, (2u << kOptRegShift)) \
  X(69, kEmuNone, kOptSplit4 | (2u << kOptRegShift)) \
  X(70, kEmuG1, kScheduleOpt) \
  X(71, kEmuG3, kScheduleOpt) \
  X(72, kEmuG5, kScheduleOpt) \
  X(73, kEmuG6, kScheduleOpt) \
  X(74, kEmuG7, kScheduleOpt) \
  X(75, kEmuG8, kScheduleOpt) \
  X(76, kEmuFa4Causal, kScheduleOpt) \
  X(77, kEmuRecipeB, kScheduleOpt | kOptNoKVLoad) \
  X(78, kEmuNone, kScheduleOpt | kOptNoKVLoad) \
  X(79, kEmuRecipeB, kScheduleOpt | kOptLateVote) \
  X(80, kEmuRecipeB, kScheduleOpt | kOptSplitLoad) \
  X(81, kEmuRecipeB, kScheduleOpt | kOptLateVote | kOptSplitLoad) \
  X(82, kEmuNone, kScheduleOpt | kOptLateVote | kOptSplitLoad) \
  X(83, kEmuRecipeB, kScheduleOpt | kOptLateVote | kOptSplitLoad | (2u << kOptRegShift)) \
  X(84, kEmuRecipeB, kScheduleOpt | kOptLateVote | kOptSplitLoad | kOptSumAfter) \
  X(85, kEmuNone, kScheduleOpt | kOptLateVote | kOptSplitLoad | (2u << kOptRegShift))

// Round 3: softmax warp-tile scheduling (numerically identical to the recipe: same per-element
// ops and reduction order; only TMEM re-reads, vote form, P announcement points and register
// allocation differ). 100/107 = round-2 production B/A; 150/156 = round-3 production B/A.
constexpr uint64_t kRs = kScheduleOpt | kOptReload | kOptSplitLoad;
constexpr uint64_t kRh = kOptAhead1 | kOptReload | kOptSplitLoad | kOptFlatVote;  // P in halves
static_assert(kScheduleB == (kRh | kOptSplit3 | kOptNoMaxnreg));
static_assert(kScheduleA_r4 == (kScheduleOpt | kOptFlatVote | kOptSplitLoad | kOptNoMaxnreg));
#define HETERO_EXP_LIST2(X)                                                    \
  X(100, kEmuRecipeB, kScheduleOpt)                                            \
  X(103, kEmuRecipeB, kRs)                                                     \
  X(130, kEmuRecipeB, kScheduleOpt | kOptFlatVote)                             \
  X(131, kEmuRecipeB, kRs | kOptFlatVote)                                      \
  X(140, kEmuRecipeB, kRh)                                                     \
  X(143, kEmuRecipeB, kRh | kOptNoMaxnreg)                                     \
  X(150, kEmuRecipeB, kScheduleB)                                              \
  X(152, kEmuRecipeB, kRh | kOptNoMaxnreg | kOptSplit4)                        \
  X(153, kEmuRecipeB, kRh | kOptSplit3)                                        \
  X(154, kEmuRecipeB, kScheduleB | kOptProfile)                                \
  X(155, kEmuRecipeB, kScheduleOpt | kOptProfile)                              \
  X(107, kEmuNone, kScheduleOpt)                                               \
  X(118, kEmuNone, kRs)                                                        \
  X(132, kEmuNone, kScheduleOpt | kOptFlatVote)                                \
  X(141, kEmuNone, kRh)                                                        \
  X(146, kEmuNone, kScheduleOpt | kOptFlatVote | kOptSplitLoad)                \
  X(156, kEmuNone, kScheduleA_r4)                                                  \
  X(157, kEmuNone, kRh | kOptNoMaxnreg | kOptSplit3)                           \
  HETERO_EXP_CORR(X)

// Round 4: FA4's four roles (kOptCorr) and its knobs. 200-209 variant B, 210-219 variant A.
constexpr uint64_t kCS = kOptCorr | kOptCorrHybrid;
#define HETERO_EXP_CORR(X)                                                     \
  X(200, kEmuRecipeB, kScheduleB | kOptCorr)                                   \
  X(201, kEmuRecipeB, kScheduleB | kCS)                                        \
  X(202, kEmuRecipeB, kScheduleB | kOptCorr | kOptCorrIdle)                    \
  X(203, kEmuRecipeB, kScheduleB | kCS | kOptCorrSoftEpi)                      \
  X(204, kEmuRecipeB, kScheduleB | kOptCorr | kOptCorrSoftEpi)                 \
  X(205, kEmuRecipeB, kScheduleB | kCS | kOptCorrRegs)                         \
  X(206, kEmuRecipeB, kScheduleB | kOptCorr | kOptCorrRegs)                    \
  X(208, kEmuRecipeB, kScheduleB | kOptCorr | kOptProfile)                     \
  X(209, kEmuRecipeB, kScheduleB | kOptCorr | kOptCorrIdle | kOptProfile)      \
  X(219, kEmuRecipeB, kScheduleB | kCS | kOptProfile)                          \
  X(210, kEmuNone, kScheduleA_r4 | kOptCorr)                                       \
  X(211, kEmuNone, kScheduleA_r4 | kCS)                                            \
  X(212, kEmuNone, kScheduleA_r4 | kOptCorr | kOptCorrIdle)                        \
  X(213, kEmuNone, kScheduleA_r4 | kCS | kOptCorrSoftEpi)                          \
  X(216, kEmuNone, kScheduleOpt | kOptPair | kOptCorr)                         \
  X(217, kEmuNone, kScheduleOpt | kOptPair)

// Round 5: variant A (production since 2026-11-10). 300+ = variant A, 350+ = variant B references.
constexpr uint64_t kCy = kOptCycles;
constexpr uint64_t kTP(int pair) { return kOptTiePub | (uint64_t(pair) << kOptTieShift); }
constexpr uint64_t kTie(int pair) { return kOptTieVote | kOptTiePub | (uint64_t(pair) << kOptTieShift); }
constexpr uint64_t kDefer(int pair) { return kOptDeferPub | (uint64_t(pair) << kOptDeferShift); }
constexpr uint64_t kAh = kOptAhead1 | kOptFlatVote | kOptSplitLoad | kOptNoMaxnreg;  // A, P in halves
static_assert(kScheduleA == (kAh | kOptSplit96 | kTP(8)), "production A = config 468");
constexpr uint64_t kPipe(int lag) { return kOptPipe | (uint64_t(lag) << kOptLagShift); }
// Round-5 build: -DHETERO_SM100_EXPERIMENTS -DHETERO_EXP_LEAN -DHETERO_EXP_R5 (LIST3, the
// persistent / 2-CTA routes below and the production entry, G = 4 only). Configs 300-304 and 500/600
// are the round-4 A schedule (kScheduleA_r4); 305 / 468 are production A (kScheduleA).
// Idle per-KV-tile cost (clock64 span of the MMA issuer's loop, 8 CTAs, Hq8/Hkv2, Sq 256, slope
// Sk 4k -> 16k; *_Cy configs): round-4 A 2768 clk, production A 2625, B 2488 (FA4, same shape by
// wall-clock slope and the clock implied by config 301: ~2330). Measured and dropped (configs
// removed to keep the build small; the switches stay):
//   B's schedule on A (kRh|Split3)                 2839     kOptPipe (lag 2..16)       2766-2790
//   kOptPipe + kOptPipeSync (lag 2/4/8)  3026/2998/2752     kOptPipe + kOptFakeDep    2928-3031
//   kOptDeferPub (Split4, pair 0..8)          2768-2823     P in halves (kAh)               2966
//   kOptSplit96 (untied)                           3305     kOptSpin / kOptMmaPoll    2768 / 2979
//   kOptQkHalves                                   3093     kOptTwoIssuers            3360-4430
//   kOptIssuer9                                    2766     kOptTieVote alone (kAh)         3088
//   kTie (vote + pub) on kAh, pair 0..14      2704-2966     Split4 + kTP(4/8/12)  2870/2889/2742
//   Split3 + kTP(4/8/12)            2740/2778/2672          kOptSplit112 (+-Split96, ties) 2689-2939
//   halves + kTP(8/12)                       2653/2660      Split96 + kTP(4/6/8/10/12) 2662/2643/2628/2660/2658
//   kRh + Split96 + kTP(8/12)                2693/2688      kOptHalfStore + Split96 + kTP   2666-2784
//   kOptQkSplit (+ Split96 + kTP)            3069-3138      production A + kTieVote / Spin / Issuer9 /
//   B + kTP(4/8) (kOptReload path)           2715/2612        regs 192 / no Ahead1: 2736/2625/2625/2626/2675
//   kOptNoExp (MUFU-free, TIMING ONLY): Split4 2546, halves 2290, kRh 2227 (the MMA/issue floor).
// Full load (Hq32/Hkv8, GPU shared with other jobs: per-round ratio vs FA4, median of 40 rounds):
//   kOpt2Cta (+ the A schedule, tie through seq[.][3]) 4-10% slower than the grid kernel;
//   kOptCorr / kOptCorr|Hybrid / SoftEpi with the A schedule 1-4% slower (grid), +-1% (persistent);
//   persistent vs grid (A): s16k +1%, s8k +1%, s4k -2%, s2k -7%, s1k -15%, decode q1 +40%
//   -> ext.cu's g_persist_auto rule.
#define HETERO_EXP_LIST3(X)                                                    \
  X(300, kEmuNone, kScheduleA_r4)                                              \
  X(301, kEmuNone, kScheduleA_r4 | kCy)                                        \
  X(304, kEmuNone, kScheduleA_r4 | kOptTrace)                                  \
  X(348, kEmuNone, kScheduleA_r4 | kOptNoExp | kCy)                            \
  X(350, kEmuRecipeB, kScheduleB)                                              \
  X(351, kEmuRecipeB, kScheduleB | kCy)                                        \
  X(354, kEmuRecipeB, kScheduleB | kOptTrace)                                  \
  X(432, kEmuNone, kAh | kTP(8) | kCy)                                         \
  X(438, kEmuNone, kAh | kOptSplit96 | kTP(8) | kCy)                           \
  X(441, kEmuNone, kAh | kOptSplit96 | kTP(6) | kCy)                           \
  X(451, kEmuNone, kAh | kOptSplit96 | kTP(8) | kOptTrace)                     \
  X(468, kEmuNone, kAh | kOptSplit96 | kTP(8))                                 \
  X(305, kEmuNone, kScheduleA | kCy)                                           \
  X(469, kEmuNone, kAh | kOptSplit112 | kOptSplit96 | kTP(8))                  \
  X(481, kEmuNone, kAh | kOptSplit96 | kTP(8) | kOptQkSplit)                   \
  X(488, kEmuNone, kAh | kOptSplit96 | kTP(8) | kOptQkSplit | kOptNoExp | kCy) \
  X(490, kEmuNone, kAh | kOptSplit96 | kTP(8) | kOptHalfStore | kCy)           \
  X(491, kEmuNone, kAh | kOptSplit96 | kTP(4) | kOptHalfStore | kCy)           \
  X(492, kEmuNone, kAh | kOptSplit96 | kTP(2) | kOptHalfStore | kCy)           \
  X(493, kEmuNone, kAh | kOptSplit96 | kTP(12) | kOptHalfStore | kCy)          \
  X(494, kEmuNone, kAh | kOptSplit96 | kTP(8) | kOptHalfStore)                \
  X(470, kEmuNone, kAh | kOptSplit96 | kTP(8) | kOptCorr)                      \
  X(471, kEmuNone, kAh | kOptSplit96 | kTP(8) | kCS)                           \
  X(472, kEmuNone, kAh | kOptSplit96 | kTP(8) | kOptCorr | kOptCorrSoftEpi)    \
  X(475, kEmuNone, kRh | kOptNoMaxnreg | kOptSplit96 | kTP(8) | kCy)           \
  X(478, kEmuNone, kRh | kOptNoMaxnreg | kOptSplit96 | kTP(12) | kCy)          \
  X(479, kEmuNone, kAh | kOptSplit96 | kTP(8) | kOptSpin | kCy)                \
  X(495, kEmuNone, kAh | kOptSplit96 | kTP(8) | kOptIssuer9 | kCy)             \
  X(496, kEmuNone, kAh | kOptSplit96 | kTie(8) | kCy)                          \
  X(497, kEmuNone, kAh | kOptSplit96 | kTP(8) | (2ull << kOptRegShift) | kCy)  \
  X(498, kEmuNone, kOptAhead1 | kOptFlatVote | kOptSplitLoad | kOptSplit96 | kTP(8) | kCy)

// Round 5, persistent kernel (non-causal; causal calls fall back to the grid kernel).
#define HETERO_EXP_PERSIST(X)                                                  \
  X(500, kEmuNone, kScheduleA_r4)                                              \
  X(501, kEmuNone, kAh | kOptSplit96 | kTP(8))                                 \
  X(502, kEmuNone, kAh | kOptSplit96 | kTP(8) | kOptCorr)                      \
  X(503, kEmuNone, kAh | kOptSplit96 | kTP(8) | kCS)                           \
  X(550, kEmuRecipeB, kScheduleB)
// Round 5, cta_group::2 pairs (non-causal; causal calls fall back to the grid kernel).
#define HETERO_EXP_TWO(X)                                                      \
  X(600, kEmuNone, kScheduleA_r4)                                              \
  X(601, kEmuNone, kAh | kOptSplit96 | kTP(8))                                 \
  X(650, kEmuRecipeB, kScheduleB)

#ifdef HETERO_EXP_LEAN
#undef HETERO_EXP_LIST
#define HETERO_EXP_LIST(X)
#endif
#ifdef HETERO_EXP_R5  // round-5 only build: LIST3, G = 4
#undef HETERO_EXP_LIST
#define HETERO_EXP_LIST(X)
#undef HETERO_EXP_LIST2
#define HETERO_EXP_LIST2(X)
#endif

void hetero_attn_fwd_exp(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor out, at::Tensor lse,
                         bool causal, int64_t scale_log2_bits, int64_t config) {
  check_inputs(q, k, v, out, lse);
  const at::cuda::CUDAGuard guard(q.device());
  const int G = int(q.size(2) / k.size(2));
  TORCH_CHECK(G == 4 || G == 8, "experiments: G in {4, 8}");
#ifdef HETERO_EXP_R5
  TORCH_CHECK(G == 4, "round-5 build: G = 4 only");
#define HETERO_EXP_G8(...)
#else
#define HETERO_EXP_G8(...) __VA_ARGS__
#endif
  const float s = bits_to_float(scale_log2_bits);
#define HETERO_EXP_CASE(id, emu, opt)                                                    \
  case id:                                                                               \
    if (G == 4) {                                                                        \
      if (causal) return launch<4, emu, true, opt>(q, k, v, out, lse, s);                \
      return launch<4, emu, false, opt>(q, k, v, out, lse, s);                           \
    }                                                                                    \
    HETERO_EXP_G8(if (causal) return launch<8, emu, true, opt>(q, k, v, out, lse, s);    \
                  return launch<8, emu, false, opt>(q, k, v, out, lse, s);)              \
    break;
#define HETERO_EXP_PCASE(id, emu, opt)                                                   \
  case id:                                                                               \
    if (G == 4) {                                                                        \
      if (causal) return launch<4, emu, true, opt>(q, k, v, out, lse, s);                \
      return launch_persistent<4, emu, opt>(q, k, v, out, lse, s);                       \
    }                                                                                    \
    break;
#define HETERO_EXP_TCASE(id, emu, opt)                                                   \
  case id:                                                                               \
    if (G == 4) {                                                                        \
      if (causal) return launch<4, emu, true, opt>(q, k, v, out, lse, s);                \
      return launch<4, emu, false, (opt) | kOpt2Cta>(q, k, v, out, lse, s);              \
    }                                                                                    \
    break;
  switch (config) {
    HETERO_EXP_LIST(HETERO_EXP_CASE)
    HETERO_EXP_LIST2(HETERO_EXP_CASE)
    HETERO_EXP_LIST3(HETERO_EXP_CASE)
    HETERO_EXP_PERSIST(HETERO_EXP_PCASE)
    HETERO_EXP_TWO(HETERO_EXP_TCASE)
    default: TORCH_CHECK(false, "unknown experiment config ", config);
  }
#undef HETERO_EXP_CASE
}

void hetero_attn_fwd_prof(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor out, at::Tensor lse,
                          bool causal, int64_t scale_log2_bits, int64_t config, at::Tensor prof) {
  g_prof = reinterpret_cast<unsigned long long*>(prof.data_ptr());
  hetero_attn_fwd_exp(q, k, v, out, lse, causal, scale_log2_bits, config);
  g_prof = nullptr;
}
