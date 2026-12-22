// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace isoexec_reductions {

// An eight-leaf tile with three producer slots needs one dedicated carry slot.
// Pair 0 saves (0+1) in slot 3. Pair 1 reads it and writes ((0+1)+(2+3))
// back to slot 3. Pair 2 can save (4+5) in retired producer slot 2: the
// final two leaves use slots 0 and 1. All lifetimes end at the existing
// final-consumer barrier before this epilogue stage is reused for another tile.
template<uint32_t Leaves, uint32_t Ring>
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr uint32_t leaf_carry_slot(uint32_t pair, uint32_t level) {
    if constexpr (Leaves == 8 && Ring == 3)
        return (pair >= 2 && level == 0) ? 2 : 3;
    return Ring + level;
}

}  // namespace isoexec_reductions
