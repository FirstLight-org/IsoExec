// SPDX-License-Identifier: MIT
// glm_kpool_sm100: the ABSORBED program's own kernels (recipe sm100_glm_kpool_abs_v1, README section 8).
//
//   canon      table [R, S] (absolute key positions, -1) -> ascending, de-duplicated global latent rows
//              (a membership bitmap compacted in order: set semantics)
//              [R, KCAP] with trailing -1 (dsa_sm100's list contract), base[r] + position.
//   head_gemm  Y[r, h, n] = bf16( sum_k X[r, h, k] W_h(k, n) ): one mma.sync m16n8k16 chain per output
//              element over k (ascending 16-steps from zero) -- a pure function of the row's own X and the
//              weight, so the absorption is batch-invariant (placement invariance of mma.sync).
//              W_h(k, n) = W[(h*hs + roff + k) * ld + n] ("KN") or W[(h*hs + roff + n) * ld + k] ("NK").
//   wgrad      G[h, i, j] = sum_r A[r, h, i] B[r, h, j] in fp32, rows in ascending chunks of 64, one chain
//              per element (deterministic, no atomics; the backward's weight gradients).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include "common.cuh"
#include "absorb_tc.cuh"

namespace glm_kpool {

// ------------------------------------------------------------------------------------------------ canon
// Set semantics: the members of [lo, hi) become bits of a shared-memory bitmap over [min, max] (in chunks
// of CANON_BITS), and the bitmap is compacted in ascending order by a block scan.  The OR is an integer
// shared-memory atomic (order-free, exact), the same pattern as attn.cu's bitmap_kernel.
constexpr int CANON_THREADS = 256;
constexpr int CANON_N = 4096;                  // max table width
constexpr int CANON_PER = CANON_N / CANON_THREADS;
constexpr int CANON_WORDS = 2048;              // 64K positions per chunk
constexpr int CANON_WPT = CANON_WORDS / CANON_THREADS;

__device__ __forceinline__ int block_excl_scan(int v, int* wsum, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[w] = x;
    __syncthreads();
    int off = 0;
    total = 0;
#pragma unroll
    for (int i = 0; i < CANON_THREADS / 32; ++i) {
        if (i < w) off += wsum[i];
        total += wsum[i];
    }
    __syncthreads();
    return off + x - v;
}

__global__ void __launch_bounds__(CANON_THREADS) canon_kernel(const int* __restrict__ table, const int64_t* __restrict__ base,
                                                              const int* __restrict__ lo, const int* __restrict__ hi,
                                                              int* __restrict__ lists, int S, int KCAP, int64_t base_stride,
                                                              int hi_const) {
    __shared__ uint32_t words[CANON_WORDS];
    __shared__ int wsum[CANON_THREADS / 32];
    __shared__ int red[2][CANON_THREADS / 32];
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int* t = table + static_cast<int64_t>(r) * S;
    const int l0 = lo[r], h0 = hi ? hi[r] : hi_const;
    int v[CANON_PER];
    int mn = 0x7fffffff, mx = -1;
#pragma unroll
    for (int j = 0; j < CANON_PER; ++j) {
        const int i = j * CANON_THREADS + tid;
        int x = i < S ? t[i] : -1;
        x = (x >= l0 && x < h0) ? x : -1;
        v[j] = x;
        if (x >= 0) {
            mn = min(mn, x);
            mx = max(mx, x);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    if (lane == 0) {
        red[0][w] = mn;
        red[1][w] = mx;
    }
    __syncthreads();
    mn = 0x7fffffff;
    mx = -1;
#pragma unroll
    for (int i = 0; i < CANON_THREADS / 32; ++i) {
        mn = min(mn, red[0][i]);
        mx = max(mx, red[1][i]);
    }
    int* out = lists + static_cast<int64_t>(r) * KCAP;
    const int64_t b0 = base ? base[r] : r * base_stride;
    int run = 0;
    for (int64_t c = mn; c <= mx; c += CANON_WORDS * 32) {      // no member -> no chunk
#pragma unroll
        for (int i = 0; i < CANON_WPT; ++i) words[i * CANON_THREADS + tid] = 0u;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < CANON_PER; ++j) {
            const int64_t l = v[j] - c;
            if (v[j] >= 0 && l >= 0 && l < CANON_WORDS * 32) atomicOr(&words[l >> 5], 1u << (l & 31));
        }
        __syncthreads();
        uint32_t mine[CANON_WPT];                                // this thread's contiguous words
        int cnt = 0;
#pragma unroll
        for (int i = 0; i < CANON_WPT; ++i) {
            mine[i] = words[tid * CANON_WPT + i];
            cnt += __popc(mine[i]);
        }
        int total;
        int pos = run + block_excl_scan(cnt, wsum, total);
#pragma unroll
        for (int i = 0; i < CANON_WPT; ++i) {
            uint32_t m = mine[i];
            while (m) {
                const int bit = __ffs(m) - 1;
                m &= m - 1;
                if (pos < KCAP) out[pos] = static_cast<int>(b0 + c + (tid * CANON_WPT + i) * 32 + bit);
                ++pos;
            }
        }
        run += total;
        __syncthreads();
    }
    for (int i = run + tid; i < KCAP; i += CANON_THREADS) out[i] = -1;
}

// ------------------------------------------------------------------------------------------------ head_gemm
constexpr int HG_MI = 2, HG_ROWS = 64 * HG_MI, HG_COLS = 64, HG_KC = 64, HG_THREADS = 128, HG_ST = 2;
constexpr int WG_THREADS = 128;

template <bool NK>
__global__ void __launch_bounds__(HG_THREADS) head_gemm_kernel(const __nv_bfloat16* __restrict__ X, int64_t sxr, int64_t sxh,
                                                               const __nv_bfloat16* __restrict__ W, int64_t hs, int64_t roff,
                                                               int64_t ld, __nv_bfloat16* __restrict__ Y, int64_t syr,
                                                               int64_t syh, int R, int K) {
    __shared__ __align__(128) uint8_t xs[HG_ST][HG_ROWS * HG_KC * 2];
    __shared__ __align__(128) uint8_t ws[HG_ST][HG_KC * HG_COLS * 2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, lr = lane >> 2, lc = lane & 3;
    const int r0 = blockIdx.x * HG_ROWS, n0 = blockIdx.y * HG_COLS, h = blockIdx.z;
    float acc[HG_MI][8][4];
#pragma unroll
    for (int m = 0; m < HG_MI; ++m)
#pragma unroll
        for (int n = 0; n < 8; ++n) acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.f;
    const int nk = K / HG_KC;
    auto load = [&](int kt) {
        if (kt < nk) {
            const int k0 = kt * HG_KC, st = kt % HG_ST;
            const uint32_t xb = smem_u32(xs[st]), wb = smem_u32(ws[st]);
            for (int c = tid; c < HG_ROWS * 8; c += HG_THREADS) {
                const int row = c >> 3, ch = c & 7;
                const uint32_t dst = xb + swz<8>(row, ch);
                if (r0 + row < R)
                    cp_async16(dst, X + (r0 + row) * sxr + h * sxh + k0 + ch * 8);
                else
                    st_shared_zero16(dst);
            }
            for (int c = tid; c < HG_KC * 8; c += HG_THREADS) {
                const int row = c >> 3, ch = c & 7;
                // weight chunk: KN -> smem [k][n]; NK -> smem [n][k]
                const int64_t wrow = NK ? (h * hs + roff + n0 + row) : (h * hs + roff + k0 + row);
                const int64_t wcol = NK ? (k0 + ch * 8) : (n0 + ch * 8);
                cp_async16(wb + swz<8>(row, ch), W + wrow * ld + wcol);
            }
        }
        cp_async_commit();
    };
#pragma unroll
    for (int s = 0; s < HG_ST - 1; ++s) load(s);
    for (int kt = 0; kt < nk; ++kt) {
        cp_async_wait<HG_ST - 2>();
        __syncthreads();                        // stage kt landed; stage kt-1 is free
        load(kt + HG_ST - 1);
        const uint32_t xb = smem_u32(xs[kt % HG_ST]), wb = smem_u32(ws[kt % HG_ST]);
#pragma unroll
        for (int ks = 0; ks < HG_KC / 16; ++ks) {
            uint32_t a[HG_MI][4];
#pragma unroll
            for (int m = 0; m < HG_MI; ++m)
                ldsm_x4(xb + swz<8>((warp * HG_MI + m) * 16 + (lane & 15), ks * 2 + (lane >> 4)), a[m][0], a[m][1], a[m][2], a[m][3]);
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0, b1, b2, b3;
                if (NK)
                    ldsm_x4(wb + swz<8>(np * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 2 + ((lane >> 3) & 1)), b0, b1, b2, b3);
                else
                    ldsm_x4_t(wb + swz<8>(ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3), np * 2 + (lane >> 4)), b0, b1, b2, b3);
#pragma unroll
                for (int m = 0; m < HG_MI; ++m) {
                    mma16816(acc[m][2 * np], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1);
                    mma16816(acc[m][2 * np + 1], a[m][0], a[m][1], a[m][2], a[m][3], b2, b3);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < HG_MI; ++m) {
        const int ra = r0 + (warp * HG_MI + m) * 16 + lr, rb = ra + 8;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int col = n0 + n * 8 + 2 * lc;
            if (ra < R) *reinterpret_cast<uint32_t*>(Y + ra * syr + h * syh + col) = pack_bf16(acc[m][n][0], acc[m][n][1]);
            if (rb < R) *reinterpret_cast<uint32_t*>(Y + rb * syr + h * syh + col) = pack_bf16(acc[m][n][2], acc[m][n][3]);
        }
    }
}

// ------------------------------------------------------------------------------------------------ wgrad
__global__ void __launch_bounds__(WG_THREADS) wgrad_kernel(const __nv_bfloat16* __restrict__ A, int64_t sar, int64_t sah,
                                                           const __nv_bfloat16* __restrict__ B, int64_t sbr, int64_t sbh,
                                                           float* __restrict__ G, int I, int J, int R) {
    __shared__ __align__(128) uint8_t as[64 * 64 * 2];
    __shared__ __align__(128) uint8_t bs[64 * 64 * 2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, lr = lane >> 2, lc = lane & 3;
    const int i0 = blockIdx.x * 64, j0 = blockIdx.y * 64, h = blockIdx.z;
    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    const uint32_t ab = smem_u32(as), bb = smem_u32(bs);
    for (int rr = 0; rr < R; rr += 64) {
        for (int c = tid; c < 64 * 8; c += WG_THREADS) {
            const int row = c >> 3, ch = c & 7;
            if (rr + row < R) {
                cp_async16(ab + swz<8>(row, ch), A + (rr + row) * sar + h * sah + i0 + ch * 8);
                cp_async16(bb + swz<8>(row, ch), B + (rr + row) * sbr + h * sbh + j0 + ch * 8);
            } else {
                st_shared_zero16(ab + swz<8>(row, ch));
                st_shared_zero16(bb + swz<8>(row, ch));
            }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3;   // A^T fragment: m = i (this warp's 16), k = rows
            ldsm_x4_t(ab + swz<8>(ks * 16 + (lane & 7) + (((lane >> 4) & 1) << 3), warp * 2 + ((lane >> 3) & 1)), a0, a1, a2, a3);
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(bb + swz<8>(ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3), np * 2 + (lane >> 4)), b0, b1, b2, b3);
                mma16816(acc[2 * np], a0, a1, a2, a3, b0, b1);
                mma16816(acc[2 * np + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }
    const int ia = i0 + warp * 16 + lr, ib = ia + 8;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col = j0 + n * 8 + 2 * lc;
        float* g0 = G + (static_cast<int64_t>(h) * I + ia) * J + col;
        float* g1 = G + (static_cast<int64_t>(h) * I + ib) * J + col;
        g0[0] = acc[n][0];
        g0[1] = acc[n][1];
        g1[0] = acc[n][2];
        g1[1] = acc[n][3];
    }
}

// ------------------------------------------------------------------------------------------------ quant_v41
// The V4.1 FP8 record quantizer (the window-record quantizer of vLLM 0.33's FLASHMLA_SPARSE_DSV41 on SM100, as
// sparse_sm100/tests/_inputs.quantize_v41 states it), one thread per 32-element block:
//   s = max(amax, 1e-4f) * fl(1 / 448);  E = biased exponent of s, + 1 when s is not a power of two (the exact
//   ceiling of log2: the input is BF16);  scale = 2^(E - 127);  code = e4m3(x / scale) (RNE; the division by a power
//   of two is exact and |x / scale| <= 448);  scale byte = E.  Per token: the bytes do not depend on the batch.
__device__ __forceinline__ uint8_t e4m3_torch(float v) {
    const uint32_t sign = (__float_as_uint(v) >> 24) & 0x80u;
    if (!(fabsf(v) < 464.0f)) return static_cast<uint8_t>(sign | 0x7Fu);
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(v));
    return static_cast<uint8_t>(r & 0xFFu);
}

__global__ void quant_v41_kernel(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out, int64_t n) {
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;   // block g % 16 of token g / 16
    if (g >= n * 16) return;
    const int64_t tok = g >> 4;
    const int blk = static_cast<int>(g & 15);
    const uint4* src = reinterpret_cast<const uint4*>(x + tok * 512 + blk * 32);
    float v[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 w = src[i];
        const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[8 * i + 2 * j] = __uint_as_float(ww[j] << 16);
            v[8 * i + 2 * j + 1] = __uint_as_float(ww[j] & 0xFFFF0000u);
        }
    }
    float amax = 0.0f;
    bool nan = false;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        nan |= v[i] != v[i];
        amax = fmaxf(amax, fabsf(v[i]));
    }
    (void)nan;
    const uint32_t sbits = __float_as_uint(__fmul_rn(fmaxf(amax, 1e-4f), 1.0f / 448.0f));
    const uint32_t eb = ((sbits >> 23) & 255u) + ((sbits & 0x7fffffu) != 0u ? 1u : 0u);
    const float scale = __uint_as_float(eb << 23);
    uint8_t* row = out + tok * 528;
    uint32_t packed[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) w |= static_cast<uint32_t>(e4m3_torch(__fdiv_rn(v[4 * i + j], scale))) << (8 * j);
        packed[i] = w;
    }
    uint4* dst = reinterpret_cast<uint4*>(row + blk * 32);
    dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    row[512 + blk] = static_cast<uint8_t>(eb);
}

// ------------------------------------------------------------------------------------------------ host
// base / hi: per-row tensors, or (decode) None with base = r * base_stride and hi = hi_const.
torch::Tensor canon(torch::Tensor table, const c10::optional<torch::Tensor>& base, torch::Tensor lo,
                    const c10::optional<torch::Tensor>& hi, int64_t kcap, int64_t base_stride, int64_t hi_const) {
    TORCH_CHECK(table.is_cuda() && table.scalar_type() == torch::kInt32 && table.dim() == 2 && table.is_contiguous());
    TORCH_CHECK(table.size(1) <= CANON_N && table.size(1) <= kcap && kcap % 64 == 0, "table width must fit the list capacity");
    TORCH_CHECK(lo.scalar_type() == torch::kInt32 && lo.is_contiguous() && lo.numel() == table.size(0));
    TORCH_CHECK(!base || (base->scalar_type() == torch::kInt64 && base->is_contiguous() && base->numel() == table.size(0)));
    TORCH_CHECK(!hi || (hi->scalar_type() == torch::kInt32 && hi->is_contiguous() && hi->numel() == table.size(0)));
    c10::cuda::CUDAGuard guard(table.device());
    const int R = table.size(0);
    auto lists = torch::empty({R, kcap}, table.options());
    if (R == 0) return lists;
    canon_kernel<<<R, CANON_THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        table.data_ptr<int>(), base ? base->data_ptr<int64_t>() : nullptr, lo.data_ptr<int>(),
        hi ? hi->data_ptr<int>() : nullptr, lists.data_ptr<int>(), int(table.size(1)), int(kcap), base_stride, int(hi_const));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return lists;
}

// x bf16 [N, 512] (contiguous rows) -> uint8 [N, 528]: the V4.1 fp8 token rows (64 rows = one page).
torch::Tensor quant_v41(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.size(1) == 512 && x.is_contiguous());
    c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty({x.size(0), 528}, x.options().dtype(torch::kUInt8));
    const int64_t n = x.size(0);
    if (n == 0) return out;
    const int64_t threads = n * 16;
    quant_v41_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<uint8_t>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// X [R, H, K] bf16 (last dim contiguous); W bf16 2-D [rows, ld]; returns Y [R, H, N] bf16.
torch::Tensor head_gemm(torch::Tensor X, torch::Tensor W, int64_t hs, int64_t roff, int64_t N, bool nk) {
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == torch::kBFloat16 && X.dim() == 3 && X.stride(2) == 1);
    TORCH_CHECK(W.scalar_type() == torch::kBFloat16 && W.dim() == 2 && W.is_contiguous());
    const int R = X.size(0), H = X.size(1), K = X.size(2);
    TORCH_CHECK(K % 64 == 0 && N % 64 == 0 && X.stride(0) % 8 == 0 && X.stride(1) % 8 == 0, "K, N multiples of 64");
    c10::cuda::CUDAGuard guard(X.device());
    auto Y = torch::empty({R, H, N}, X.options());
    if (R == 0) return Y;
    dim3 grid((R + HG_ROWS - 1) / HG_ROWS, N / HG_COLS, H);
    auto x = reinterpret_cast<const __nv_bfloat16*>(X.data_ptr());
    auto w = reinterpret_cast<const __nv_bfloat16*>(W.data_ptr());
    auto y = reinterpret_cast<__nv_bfloat16*>(Y.data_ptr());
    if (nk)
        head_gemm_kernel<true><<<grid, HG_THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            x, X.stride(0), X.stride(1), w, hs, roff, W.size(1), y, Y.stride(0), Y.stride(1), R, K);
    else
        head_gemm_kernel<false><<<grid, HG_THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
            x, X.stride(0), X.stride(1), w, hs, roff, W.size(1), y, Y.stride(0), Y.stride(1), R, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y;
}

// cuTensorMapEncodeTiled is a driver-API call and needs the device's context current on the CALLING thread. A thread
// that has not yet issued a runtime call for the device (autograd's device thread at the first backward node) has
// none (CUDA_ERROR_INVALID_CONTEXT): bind the primary context there.
static void ensure_driver_context(int device) {
    CUcontext cur = nullptr;
    if (cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur != nullptr) return;
    CUdevice dev;
    CUcontext primary = nullptr;
    TORCH_CHECK(cuDeviceGet(&dev, device) == CUDA_SUCCESS && cuDevicePrimaryCtxRetain(&primary, dev) == CUDA_SUCCESS &&
                cuCtxSetCurrent(primary) == CUDA_SUCCESS, "head_gemm_tc: no CUDA context for device ", device);
}

// The tcgen05 schedule of head_gemm (absorb_tc.cuh): same contract, same bits; N a multiple of 256.
template <bool NK, int NC>
static void launch_hg_tc(const hgtc::Maps &maps, int hs, int roff, __nv_bfloat16 *y, int64_t syr, int64_t syh, int R, int K,
                         int H, int N, int sms) {
    using C = hgtc::HG<NC>;
    const int nrt = (R + hgtc::MR - 1) / hgtc::MR, nnt = N / NC, ntiles = nrt * nnt * H;
    auto kern = hgtc::head_gemm_tc_kernel<NK, NC>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM_BYTES));
    kern<<<std::min(ntiles, sms), hgtc::NT_P, C::SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(
        maps, hs, roff, y, syr, syh, R, K, nrt, nnt, ntiles);
}

// nc: the output-column tile (64 / 128 / 256), 0 = chosen per shape for wave balance. Execution only: every nc
// gives the same bytes (tests/test_absorbed_gpu.py forces each).
torch::Tensor head_gemm_tc(torch::Tensor X, torch::Tensor W, int64_t hs, int64_t roff, int64_t N, bool nk, int64_t nc) {
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == torch::kBFloat16 && X.dim() == 3 && X.stride(2) == 1);
    TORCH_CHECK(W.scalar_type() == torch::kBFloat16 && W.dim() == 2 && W.is_contiguous());
    const int R = X.size(0), H = X.size(1), K = X.size(2);
    TORCH_CHECK(K % hgtc::KC == 0 && N % 64 == 0 && X.stride(0) % 8 == 0 && X.stride(1) % 8 == 0,
                "K and N multiples of 64");
    TORCH_CHECK(nc == 0 || nc == 64 || nc == 128 || nc == 256, "nc: 0 (auto), 64, 128 or 256");
    c10::cuda::CUDAGuard guard(X.device());
    auto Y = torch::empty({R, H, N}, X.options());
    if (R == 0) return Y;
    TORCH_CHECK(X.data_ptr() != nullptr && reinterpret_cast<uintptr_t>(X.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(W.data_ptr()) % 16 == 0, "TMA needs 16-byte aligned operands");
    ensure_driver_context(X.get_device());
    hgtc::Maps maps{};
    {
        const cuuint64_t dims[3] = {cuuint64_t(K), cuuint64_t(H), cuuint64_t(R)};
        const cuuint64_t strides[2] = {cuuint64_t(X.stride(1) * 2), cuuint64_t(X.stride(0) * 2)};
        const cuuint32_t box[3] = {64, 1, hgtc::MR}, estr[3] = {1, 1, 1};
        const CUresult r = cuTensorMapEncodeTiled(&maps.x, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, X.data_ptr(), dims, strides, box,
                                                  estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (X) failed: ", int(r));
    }
    {
        const cuuint64_t dims[2] = {cuuint64_t(W.size(1)), cuuint64_t(W.size(0))};
        const cuuint64_t strides[1] = {cuuint64_t(W.size(1) * 2)};
        const cuuint32_t box[2] = {64, 64}, estr[2] = {1, 1};
        const CUresult r = cuTensorMapEncodeTiled(&maps.w, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, W.data_ptr(), dims, strides, box,
                                                  estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (W) failed: ", int(r));
    }
    {
        const cuuint64_t dims[3] = {cuuint64_t(N), cuuint64_t(H), cuuint64_t(R)};
        const cuuint64_t strides[2] = {cuuint64_t(Y.stride(1) * 2), cuuint64_t(Y.stride(0) * 2)};
        const cuuint32_t box[3] = {32, 1, 32}, estr[3] = {1, 1, 1};
        const CUresult r = cuTensorMapEncodeTiled(&maps.y, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, Y.data_ptr(), dims, strides, box,
                                                  estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (Y) failed: ", int(r));
    }
    TORCH_CHECK(nk ? (H * hs <= W.size(0) && roff + N <= hs && K <= W.size(1))
                   : (H * hs <= W.size(0) && roff + K <= hs && N <= W.size(1)), "weight window out of range");
    int sms = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, X.get_device()));
    if (nc == 0) {   // fewest (waves x per-tile cost), a tile costing its columns plus a fixed 64-column overhead
        int64_t best = -1;
        for (int c : {256, 128, 64}) {
            if (N % c) continue;
            const int64_t tiles = int64_t((R + hgtc::MR - 1) / hgtc::MR) * (N / c) * H;
            const int64_t cost = ((tiles + sms - 1) / sms) * (c + 64);
            if (best < 0 || cost < best) { best = cost; nc = c; }
        }
    }
    TORCH_CHECK(N % nc == 0, "N must be a multiple of the column tile");
    auto y = reinterpret_cast<__nv_bfloat16*>(Y.data_ptr());
    const int ihs = int(hs), iro = int(roff), iN = int(N);
    if (nk) {
        if (nc == 256) launch_hg_tc<true, 256>(maps, ihs, iro, y, Y.stride(0), Y.stride(1), R, K, H, iN, sms);
        else if (nc == 128) launch_hg_tc<true, 128>(maps, ihs, iro, y, Y.stride(0), Y.stride(1), R, K, H, iN, sms);
        else launch_hg_tc<true, 64>(maps, ihs, iro, y, Y.stride(0), Y.stride(1), R, K, H, iN, sms);
    } else {
        if (nc == 256) launch_hg_tc<false, 256>(maps, ihs, iro, y, Y.stride(0), Y.stride(1), R, K, H, iN, sms);
        else if (nc == 128) launch_hg_tc<false, 128>(maps, ihs, iro, y, Y.stride(0), Y.stride(1), R, K, H, iN, sms);
        else launch_hg_tc<false, 64>(maps, ihs, iro, y, Y.stride(0), Y.stride(1), R, K, H, iN, sms);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y;
}

// G [H, I, J] fp32 = sum_r A[r, h, :I]^T B[r, h, :J]
torch::Tensor wgrad(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.scalar_type() == torch::kBFloat16 && B.scalar_type() == torch::kBFloat16 && A.dim() == 3 && B.dim() == 3);
    TORCH_CHECK(A.stride(2) == 1 && B.stride(2) == 1 && A.size(0) == B.size(0) && A.size(1) == B.size(1));
    const int R = A.size(0), H = A.size(1), I = A.size(2), J = B.size(2);
    TORCH_CHECK(I % 64 == 0 && J % 64 == 0);
    c10::cuda::CUDAGuard guard(A.device());
    auto G = torch::empty({H, I, J}, A.options().dtype(torch::kFloat32));
    if (H == 0) return G;
    wgrad_kernel<<<dim3(I / 64, J / 64, H), WG_THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(A.data_ptr()), A.stride(0), A.stride(1),
        reinterpret_cast<const __nv_bfloat16*>(B.data_ptr()), B.stride(0), B.stride(1), G.data_ptr<float>(), I, J, R);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return G;
}

}  // namespace glm_kpool

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("canon", &glm_kpool::canon);
    m.def("head_gemm", &glm_kpool::head_gemm);
    m.def("head_gemm_tc", &glm_kpool::head_gemm_tc);
    m.def("wgrad", &glm_kpool::wgrad);
    m.def("quant_v41", &glm_kpool::quant_v41);
}
