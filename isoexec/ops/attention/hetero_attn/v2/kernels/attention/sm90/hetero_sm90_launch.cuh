// hetero_attn_v1 sm_90a launcher (FA3-derived; flash_fwd_launch_template.h, BSD-3-Clause, see fa3/LICENSE).
#pragma once

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/cluster_launch.hpp"

#include "hetero_sm90_api.h"
#include "fa3/tile_scheduler.hpp"
#include "fa3/mainloop_fwd_sm90.hpp"
#include "fa3/epilogue_fwd.hpp"
#include "fa3/flash_fwd_kernel_sm90.h"

namespace hetero_sm90 {

using namespace cute;

template <int Variant, bool Causal, int ClusterM, bool Seg, bool Pack = false>
struct KernelTraits {
  static constexpr int kStages = 2;    // FA3 sm90 value
  static constexpr int kBlockM = 128;  // 2 consumer warpgroups x 64 rows (FA3 hdim128 value)
  using ClusterShape = Shape<Int<ClusterM>, _1, _1>;
  using Mainloop = flash::CollectiveMainloopHeteroSm90<kStages, ClusterShape, kBlockM, Causal, Variant,
                                                      /*SkipUnitRescale=*/true, Seg, Pack>;
  using Epilogue = flash::CollectiveEpilogueHeteroSm90<typename Mainloop::TileShape_MNK_PV, ClusterShape,
                                                       cutlass::bfloat16_t, Mainloop::NumMmaThreads, Pack,
                                                       typename Mainloop::PackDesc>;
  // FA3: static persistent for non-causal, dynamic (LPT + L2 swizzle) persistent for causal.
  using Scheduler = std::conditional_t<!Causal, flash::StaticPersistentTileScheduler,
      flash::DynamicPersistentTileScheduler<Mainloop::NumMmaThreads, Mainloop::NumProducerThreads>>;
  using Kernel = flash::enable_sm90<flash::FlashAttnFwdHeteroSm90<Mainloop, Epilogue, Scheduler>>;
};

}  // namespace hetero_sm90

template <int Variant, bool Causal, int ClusterM, bool Seg, bool Pack>
int hetero_attn_sm90_smem_bytes() {
  return hetero_sm90::KernelTraits<Variant, Causal, ClusterM, Seg, Pack>::Kernel::SharedStorageSize;
}

template <int Variant, bool Causal, int ClusterM, bool Seg, bool Pack>
cudaError_t run_hetero_attn_sm90(const HeteroAttnSm90Params& p, cudaStream_t stream) {
  using namespace cute;
  static_assert(!(Causal && ClusterM > 1), "FA3 uses clusters for non-causal only");
  static_assert(!(Pack && ClusterM > 1), "PackGQA: cluster M = 1 only");
  using T = hetero_sm90::KernelTraits<Variant, Causal, ClusterM, Seg, Pack>;
  using Mainloop = typename T::Mainloop;
  using Epilogue = typename T::Epilogue;
  using AttnKernel = typename T::Kernel;
  using Element = cutlass::bfloat16_t;

  int const log2g = Pack ? p.pack_log2g : 0;
  if constexpr (Pack) {  // G = Hq / Hkv = 2^log2g must divide kBlockM
    if (log2g < 0 || (1 << log2g) > T::kBlockM || (p.hkv << log2g) != p.hq) return cudaErrorInvalidValue;
  }
  typename Mainloop::Arguments mainloop_args{
      static_cast<Element const*>(p.q),
      {p.sq, 128, p.hq, p.b},                                   // shape_Q
      {p.q_row, _1{}, p.q_head, p.q_batch},                     // stride_Q
      static_cast<Element const*>(p.k),
      {p.sk, 128, p.hkv, p.b},                                  // shape_K
      {p.k_row, _1{}, p.k_head, p.k_batch},                     // stride_K
      static_cast<Element const*>(p.v),
      {p.v_row, _1{}, p.v_head, p.v_batch},                     // stride_V
      p.scale_log2,
      Seg ? p.seg_tiles : 0, Seg ? p.seg_nslots : 0, Seg ? static_cast<float4*>(p.seg_ws) : nullptr, log2g};
  typename Mainloop::PackDesc o_pack{};
  if constexpr (Pack) {
    o_pack = Mainloop::make_pack_desc(p.o, log2g, p.sq, p.hkv, p.b, p.o_row, p.o_head, p.o_batch);
  }
  if constexpr (Seg) {
    if (p.seg_tiles <= 0 || p.seg_nslots <= 0 || p.seg_ws == nullptr) return cudaErrorInvalidValue;
  }
  typename Epilogue::Arguments epilogue_args{
      static_cast<Element*>(p.o),
      {p.sq, 128, p.hq, p.b},                                   // shape_O
      {p.o_row, _1{}, p.o_head, p.o_batch},                     // stride_O
      p.lse,
      {_1{}, int64_t(p.sq), int64_t(p.hq) * p.sq},              // stride_LSE: [B, Hq, Sq]
      log2g, o_pack};

  // Pack: blocks of kBlockM packed rows = kBlockM / G tokens of one kv head
  int const rows_m = Pack ? T::kBlockM >> log2g : T::kBlockM;
  int num_blocks_m = (p.sq + rows_m - 1) / rows_m;
  num_blocks_m = (num_blocks_m + ClusterM - 1) / ClusterM * ClusterM;
  flash::TileSchedulerArguments scheduler_args{
      num_blocks_m, Pack ? p.hkv : p.hq, p.b, Pack ? 1 : p.hq / p.hkv,
      p.sk, 128, 128, int(sizeof(Element)),
      p.tile_count_semaphore};

  int num_sm = p.num_sm / ClusterM * ClusterM;
  typename AttnKernel::Params kernel_params = AttnKernel::to_underlying_arguments({
      mainloop_args, epilogue_args, {p.device, num_sm}, scheduler_args});

  dim3 grid_dims = AttnKernel::get_grid_shape(kernel_params);
  dim3 block_dims = AttnKernel::get_block_shape();
  int smem_size = AttnKernel::SharedStorageSize;
  void const* kernel = (void const*)cutlass::device_kernel<AttnKernel>;
  cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
  if (err != cudaSuccess) return err;
  if constexpr (ClusterM > 1) {
    dim3 cluster_dims(ClusterM, 1, 1);
    cutlass::ClusterLaunchParams launch_params{grid_dims, block_dims, cluster_dims, smem_size, stream};
    cutlass::Status st = cutlass::launch_kernel_on_cluster(launch_params, kernel, kernel_params);
    if (st != cutlass::Status::kSuccess) {
      err = cudaGetLastError();
      return err != cudaSuccess ? err : cudaErrorLaunchFailure;
    }
  } else {
    cutlass::device_kernel<AttnKernel><<<grid_dims, block_dims, smem_size, stream>>>(kernel_params);
  }
  return cudaGetLastError();
}

#define HETERO_SM90_INSTANTIATE(V, C, CL, SEG)                                                          \
  template cudaError_t run_hetero_attn_sm90<V, C, CL, SEG, false>(const HeteroAttnSm90Params&, cudaStream_t); \
  template int hetero_attn_sm90_smem_bytes<V, C, CL, SEG, false>();
#define HETERO_SM90_INSTANTIATE_PACK(V, C, SEG)                                                         \
  template cudaError_t run_hetero_attn_sm90<V, C, 1, SEG, true>(const HeteroAttnSm90Params&, cudaStream_t); \
  template int hetero_attn_sm90_smem_bytes<V, C, 1, SEG, true>();
