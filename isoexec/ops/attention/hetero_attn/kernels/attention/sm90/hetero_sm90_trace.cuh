// DIAGNOSTIC (compiled only with -DHETERO_SM90_TRACE; no effect on the production build): per work item and
// consumer warpgroup, 16 int64 slots at g_trace + 16 * ((2 * CTA + wg) * kTracePer + work_idx):
// [0] globaltimer at item start, [1..5] clock64 at item start, Q ready, tile-0 S ready, mainloop end, epilogue
// end; [8] smid, [9] m_block, [10] bidh, [11] bidb, [12] wg, [13] n_block_max. No atomics / loads: stamps are
// a timer read plus a store.
#pragma once
#ifdef HETERO_SM90_TRACE
namespace hetero_sm90 {
constexpr int kTracePer = 512;
__device__ long long* g_trace = nullptr;
__device__ __forceinline__ long long gtimer() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ long long* trace_rec(int thread_idx, int work_idx) {
  if (g_trace == nullptr || thread_idx % 128 != 0 || work_idx >= kTracePer) return nullptr;
  return g_trace + 16 * ((int64_t(2) * blockIdx.x + thread_idx / 128) * kTracePer + work_idx);
}
__device__ __forceinline__ void trace_begin(int thread_idx, int work_idx, int m_block, int bidh, int bidb) {
  long long* r = trace_rec(thread_idx, work_idx);
  if (!r) return;
  unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  r[1] = clock64(); r[0] = gtimer(); r[8] = smid; r[9] = m_block; r[10] = bidh; r[11] = bidb; r[12] = thread_idx / 128;
}
__device__ __forceinline__ void trace_stamp(int thread_idx, int work_idx, int k, long long extra = -1) {
  long long* r = trace_rec(thread_idx, work_idx);
  if (!r) return;
  r[k] = clock64();
  if (extra >= 0) r[13] = extra;
}
}  // namespace hetero_sm90
#define HETERO_TRACE_BEGIN(t, w, m, h, b) hetero_sm90::trace_begin(t, w, m, h, b)
#define HETERO_TRACE(t, w, k) hetero_sm90::trace_stamp(t, w, k)
#define HETERO_TRACE_X(t, w, k, x) hetero_sm90::trace_stamp(t, w, k, x)
#else
#define HETERO_TRACE_BEGIN(t, w, m, h, b) ((void)0)
#define HETERO_TRACE(t, w, k) ((void)0)
#define HETERO_TRACE_X(t, w, k, x) ((void)0)
#endif
