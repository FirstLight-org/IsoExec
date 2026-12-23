// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "blackwell.cuh"
#include "../../../sm100_common/csrc/tmem_pair.cuh"

namespace moe100 {
template <uint32_t Group> struct ExpertTile {
  static_assert(Group == 1 || Group == 2);
  __device__ static uint32_t setup(uint32_t *slot, uint32_t columns, bool alloc_warp) {
    if constexpr (Group == 2) return isoexec_sm100::tmem::setup<2>(slot, columns, alloc_warp);
    else return isoexec_sm100::tmem::setup<1>(slot, columns, alloc_warp);
  }
  __device__ static void teardown(uint32_t base, uint32_t columns, bool alloc_warp) {
    isoexec_sm100::tmem::teardown<Group>(base, columns, alloc_warp);
  }
  __device__ static void load(const CUtensorMap *map, uint64_t *bar, uint64_t hint, void *dst, int k, int row) {
    if constexpr (Group == 2) cute::SM100_TMA_2SM_LOAD_2D::copy(map, bar, hint, dst, k, row);
    else cute::SM90_TMA_LOAD_2D::copy(map, bar, hint, dst, k, row);
  }
  __device__ static void fma(uint64_t a, uint64_t b, uint32_t c, uint32_t scale, uint64_t idesc) {
    if constexpr (Group == 2) {
      asm volatile("{ .reg .pred p; setp.ne.b32 p,%4,0; tcgen05.mma.cta_group::2.kind::f16 [%0],%1,%2,%3,p; }"
                   :: "r"(c), "l"(a), "l"(b), "r"(uint32_t(idesc >> 32)), "r"(scale));
    } else Umma1Sm::fma(a, b, c, scale, idesc);
  }
  __device__ static void commit(Barrier *bar) {
    if constexpr (Group == 2)
      cutlass::arch::umma_arrive_multicast_2x1SM(reinterpret_cast<uint64_t *>(bar), 3);
    else cutlass::arch::umma_arrive(reinterpret_cast<uint64_t *>(bar));
  }
};
} // namespace moe100
