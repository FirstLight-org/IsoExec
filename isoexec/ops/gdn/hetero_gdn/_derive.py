"""Derive the heterogeneous class's GDN sources from the in-tree arch families at recorded commits.

    python -m isoexec.ops.gdn.hetero_gdn._derive write    # (re)create kernels/{core,core_sm90,conv} and SOURCES.json
                                                          # (kernels/core_sm100 is authored: listed, not derived)
    python -m isoexec.ops.gdn.hetero_gdn._derive check    # exit 1 if the tree is not what this module derives

    kernels/core       <-  ops/gdn/gdn_cpr_sm100/csrc @ PORTABLE_COMMIT   mma.sync only: compiles for sm_90a and sm_100a
    kernels/core_sm90  <-  ops/gdn/gdn_cpr_sm90/csrc  @ POLICY_COMMIT     the Hopper-side execution of the same program
                                                                          (wgmma chunk form; sm_90a only)
    kernels/conv       <-  ops/gdn/conv_sm90/csrc     @ POLICY_COMMIT     scalar graph (conv_sm100's source uses f32x2
                                                                          PTX and does not assemble for sm_90a)

POLICY_COMMIT is the tip of branch ``sm90-policy-gdn``: the sm90 families aligned with ``ops/schedule_policy.py``
(the conv tap chain seeded with +0, 6ad605ce; literal +0 decode coefficients past the row, d1c4892d; the decode
K-step skip kept as a stated step program, 58731172; the record's state moved as whole fragments, b3845bc1). The
literal +0 coefficients are applied to the portable core here too (``EDITS``), so both sources run one program.

Origins are read from the git object store (``git show <commit>:<path>``), not from the working tree: the tree
this branch carries still has the pre-policy sm90 sources, and an arch family moving on must not move the class.
Files under ``kernels/reference`` are this class's own (the literal reference's primitives) and are only hashed.
The derivation is a set of exact textual edits (``EDITS``); ``derived()`` fails if an origin file no longer has
the text an edit replaces. ``ops/gdn/tests/test_hetero_gdn_vendor_cpu.py`` holds the tree to it wherever the
recorded commits are available; everywhere, ``ops/_hetero_build`` enforces the manifest's SHA-256 of every file.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

TREE = Path(__file__).resolve().parent
GDN = TREE.parent
REPO = GDN.parents[2]
K = TREE / "kernels"

#: hetero-sm90-100 as this class branched from it (the gdn_cpr_sm100 source the portable core is taken from).
PORTABLE_COMMIT = "0f86f863e8a5b71a879a7fe4fa82414b093a55a0"
#: sm90-policy-gdn: gdn_cpr_sm90 and conv_sm90 running the schedule policy's program.
POLICY_COMMIT = "5873117229a702ce2e27636a141c604635d2fcb4"

CORE_FILES = ("bindings.cu", "chunk.cuh", "core.cu", "decode.cu", "params.cuh", "prepared.cu", "recipe.cuh",
              "rows.cu", "slab.cuh", "state.cuh", "tile.cuh")
HOPPER_FILES = ("backward.cu", "bindings.cpp", "decode.cu", "fused.cu", "launch.h", "prefill.cu", "prefill.cuh",
                "recipe.cuh", "rows.cu", "state.cuh", "sweep.cu", "tile.cuh", "wy.cu", "wy_chunk.cuh")
CONV_FILES = ("bindings.cpp", "common.cuh", "conv_bwd.cu", "conv_fwd.cu")
#: kernels/<dir> -> (repo path of the origin directory, commit, files)
ORIGINS = {
    "core": ("isoexec/ops/gdn/gdn_cpr_sm100/csrc", PORTABLE_COMMIT, CORE_FILES),
    "core_sm90": ("isoexec/ops/gdn/gdn_cpr_sm90/csrc", POLICY_COMMIT, HOPPER_FILES),
    "conv": ("isoexec/ops/gdn/conv_sm90/csrc", POLICY_COMMIT, CONV_FILES),
}

RECIPE_OLD = """namespace gdn_cpr_sm100 {

constexpr int D = 128;   // head_k_dim == head_v_dim
constexpr int C = 64;    // chunk length (absolute-position aligned)
constexpr int NC = 32;   // FOLD32 chunks (== lanes per warp)
constexpr int CE = 4;    // FOLD32 elements per chunk
"""
RECIPE_NEW = """// The schedule's hardware specifications are not stated in this source. isoexec/ops/gdn/hetero_recipe.py
// derives them from isoexec/ops/schedule_policy.py (ONE value for the Hopper and the Blackwell build) and
// they arrive here as compiler definitions only; bindings.cu reads them back (`schedule()`).
#ifndef GDN_HET_CHUNK
#error "GDN_HET_CHUNK (the recurrence block, schedule_policy.no_merge) must come from ops/gdn/hetero_recipe.py"
#endif
#ifndef GDN_HET_L2_LANES
#error "GDN_HET_L2_LANES (the l2-norm fold's lanes, schedule_policy.lanes) must come from ops/gdn/hetero_recipe.py"
#endif
#ifndef GDN_HET_K_STEP
#error "GDN_HET_K_STEP (the contraction block, one tensor-core update) must come from ops/gdn/hetero_recipe.py"
#endif

namespace gdn_hetero {

constexpr int D = 128;                 // head_k_dim == head_v_dim
constexpr int C = GDN_HET_CHUNK;       // chunk length (absolute-position aligned)
constexpr int NC = GDN_HET_L2_LANES;   // FOLD32 chunks (== lanes per warp)
constexpr int CE = D / NC;             // FOLD32 elements per chunk
constexpr int KS = GDN_HET_K_STEP;     // k elements one mma.sync.m16n8k16 update folds
// What this source's tiles, record and shared-memory layout are built for. Another value is another kernel.
static_assert(C == 64, "the tiles, the record and the shared-memory layout are built for a 64-token block");
static_assert(NC == 32 && CE == 4 && NC * CE == D, "the l2-norm fold is one warp: 32 lanes of 4-element leaves");
static_assert(KS == 16 && D % KS == 0 && C % KS == 0, "contractions advance by m16n8k16's sixteen k elements");
"""
BIND_OLD = """  m.def("record_layout", &gdn_hetero::record_layout);
"""
BIND_NEW = """  m.def("record_layout", &gdn_hetero::record_layout);
  m.def("schedule", [] {
    return std::vector<std::pair<std::string, int64_t>>{
        {"head_dim", gdn_hetero::D}, {"chunk", gdn_hetero::C}, {"l2_lanes", gdn_hetero::NC},
        {"l2_leaf", gdn_hetero::CE}, {"k_step", gdn_hetero::KS}};
  });
"""

# ---- the portable decode as the sm90 family's final decode (58731172): the coefficients past the row are stored
# ---- literal +0 (the design's kernel_next C2); the K-step skip of the origin stays (a proved step program)
C2_OLD = """    sm.X[j * C + m] = x;
    sm.xu[m] = xu_entry(x, sm.beta[m]);
    sm.xw[m] = xw_entry(x, sm.beta[m], sm.gam[m]);
"""
C2_NEW = """    sm.X[j * C + m] = x;
    sm.xu[m] = m <= j ? xu_entry(x, sm.beta[m]) : uint16_t(0);   // literal +0 past j (no coefficient exists there)
    sm.xw[m] = m <= j ? xw_entry(x, sm.beta[m], sm.gam[m]) : uint16_t(0);
"""
# ---- the Hopper-side source: the schedule readback (bindings.cpp is host code and cannot include recipe.cuh)
HOP_SCHEDULE_FN = """
// The schedule this module was compiled with (-DGDN_HET_*; isoexec/ops/gdn/hetero_recipe.py reads it back).
std::vector<std::pair<std::string, int64_t>> gdn_hsm90_schedule() {
  using namespace gdn_hsm90;
  return {{"head_dim", D}, {"chunk", C}, {"l2_lanes", NC}, {"l2_leaf", CE}, {"k_step", KS}};
}
"""
HOP_BIND_DECL_OLD = """namespace gdn_hsm90 {
void decode_rows("""
HOP_BIND_DECL_NEW = """std::vector<std::pair<std::string, int64_t>> gdn_hsm90_schedule();

namespace gdn_hsm90 {
void decode_rows("""
HOP_BIND_OLD = """  m.def("record_layout", &gdn_hsm90_record_layout);"""
HOP_BIND_NEW = """  m.def("schedule", &gdn_hsm90_schedule);            // the policy's schedule as compiled (-DGDN_HET_*)
  m.def("record_layout", &gdn_hsm90_record_layout);"""

# ----------------------------------------------------------------------------------------------------------
# The tcgen05 realisation of the chunk chains (the Blackwell execution, -DGDN_CHAINS_TCGEN05=1). Every edit is an
# `#if GDN_CHAINS_TCGEN05 ... #else <the origin's text> #endif` around one wgmma site (or an inserted block that
# is empty without the flag), so the sm_90a build compiles the origin's statements unchanged. The primitives are
# kernels/core_sm90/tc.cuh (authored here). (file, the origin's text, its replacement).
def _alt(tc: str, old: str) -> str:
    return "#if GDN_CHAINS_TCGEN05\n" + tc + "#else\n" + old + "#endif\n"


def _only(tc: str) -> str:
    return "#if GDN_CHAINS_TCGEN05\n" + tc + "#endif\n"


_T_TOP = """#include <stdint.h>

namespace gdn_hsm90 {
"""
_T_TOP_NEW = """#include <stdint.h>

#ifndef GDN_CHAINS_TCGEN05
#define GDN_CHAINS_TCGEN05 0   // 1: the chunk chains run on tcgen05 (sm_100a), 0: on wgmma (sm_90a)
#endif
#if GDN_CHAINS_TCGEN05
#include "tc.cuh"
#endif

namespace gdn_hsm90 {
"""
_T_WG = "// ---------------------------------------------------------------------------- WGMMA (warpgroup MMA)\n"
_T_WG_NEW = """#if GDN_CHAINS_TCGEN05
// The chunk chains run on tcgen05 (tc.cuh): the same K16 steps in the same order on an fp32 accumulator that
// lives in tensor memory and moves to and from the register fragments the kernels are written for.
using namespace gdn_tc;
template <int N> __device__ __forceinline__ void wg_pin(float (&d)[N]) {
  #pragma unroll
  for (int e = 0; e < N; ++e) asm volatile("" : "+f"(d[e])::"memory");
}
#else
""" + _T_WG
_T_END = """      : "l"(adesc), "l"(bdesc), "r"(int(acc)), "n"(TB));
}

}  // namespace gdn_hsm90
"""
_T_END_NEW = """      : "l"(adesc), "l"(bdesc), "r"(int(acc)), "n"(TB));
}
#endif  // GDN_CHAINS_TCGEN05

}  // namespace gdn_hsm90
"""

_WY = """    wg_fence();
    #pragma unroll
    for (int s = 0; s < 4; ++s)
      wgmma_n128_ss<1>(acc, desc_kmajor(wg ? xut.base : xwt.base, 16 * s), desc_mnmajor(wg ? vt : kt, 16 * s), s > 0);
    wg_commit();
    wg_wait<0>();
"""
_WY_TC = """    const TcChain tc = tc_chain();   // seed: the literal +0, stored; every step accumulates
    #pragma unroll
    for (int e = 0; e < 64; ++e) acc[e] = 0.f;
    tc_seed(tc, 0, acc);
    tc_seeded(tc);
    if (tc.issuer)
      for (int s = 0; s < 4; ++s)
        tc_step(tc, 0, tc_desc_kmajor(wg ? xut.base : xwt.base, 16 * s), tc_desc_mnmajor((wg ? vt : kt).base, 64, 16 * s),
                tc_idesc<128, false, true>());
    tc_issued(tc);
    tc_finish(tc);
    tc_result(tc, 0, acc);
"""
_WYK_IN = "  if (p.seq_of[s] < 0) return;\n"
_WYK_OUT = """    bulk_wait_read<0>();   // the tiles have left shared memory: the next item may overwrite it
  }
}
"""
_WYK_OUT_NEW = """    bulk_wait_read<0>();   // the tiles have left shared memory: the next item may overwrite it
  }
""" + _only("  tc_cta_end(256);\n") + "}\n"

_SW_D = """      wg_fence();
      #pragma unroll
      for (int s = 0; s < 8; ++s)
        wgmma_ss<VR, 0>(acc, desc_kmajor(wt.half(s >> 2).base, 16 * (s & 3)), desc_kmajor(shat.half(s >> 2).base, 16 * (s & 3)),
                        s > 0);
      wg_commit();
"""
_SW_D_TC = """      const TcChain tc = tc_chain();   // seed: the literal +0, stored; every step accumulates
      #pragma unroll
      for (int e = 0; e < NA; ++e) acc[e] = 0.f;
      tc_seed(tc, 0, acc);
      tc_seeded(tc);
      if (tc.issuer)
        for (int s = 0; s < 8; ++s)
          tc_step(tc, 0, tc_desc_kmajor(wt.half(s >> 2).base, 16 * (s & 3)), tc_desc_kmajor(shat.half(s >> 2).base, 16 * (s & 3)),
                  tc_idesc<VR, false, false>());
      tc_issued(tc);
"""
_SW_DW = """      const float lam0 = st.gt.lam[16 * warp + gq], lam1 = st.gt.lam[16 * warp + gq + 8];
      wg_wait<0>();
"""
_SW_DW_NEW = """      const float lam0 = st.gt.lam[16 * warp + gq], lam1 = st.gt.lam[16 * warp + gq + 8];
""" + _alt("      tc_finish(tc);\n      tc_result(tc, 0, acc);\n", "      wg_wait<0>();\n")
_SW_S = """        wg_fence();
        #pragma unroll
        for (int s = 0; s < 4; ++s)   // k16 step s = chunk rows 16s..16s+15
          #pragma unroll
          for (int db = 0; db < 2; ++db)
            wgmma_ss<VR, 1>(ST[db], desc_mnmajor_a(kt.half(db).base, 16 * s), desc_kmajor(dtl.base, 16 * s), true);
        wg_commit();
        wg_wait<0>();
"""
_SW_S_TC = """        tc_seed(tc, 0, ST[0]);    // seeds: the computed S_c (*) e(G_63), stored; every step accumulates
        tc_seed(tc, VR, ST[1]);
        tc_seeded(tc);
        if (tc.issuer)
          for (int s = 0; s < 4; ++s)   // k16 step s = chunk rows 16s..16s+15
            for (int db = 0; db < 2; ++db)
              tc_step(tc, VR * db, tc_desc_mnmajor_a(kt.half(db).base, 16 * s), tc_desc_kmajor(dtl.base, 16 * s),
                      tc_idesc<VR, true, false>());
        tc_issued(tc);
        tc_finish(tc);
        tc_result(tc, 0, ST[0]);
        tc_result(tc, VR, ST[1]);
"""
_SW_O = """    wg_fence();
    #pragma unroll
    for (int k = 0; k < 8; ++k)
      wgmma_n64_ss(o, desc_kmajor(sht.half(k >> 2).base, 16 * (k & 3)), desc_kmajor(qt.half(k >> 2).base, 16 * (k & 3)), k > 0);
    wg_commit();
    wg_wait<0>();
"""
_SW_O_TC = """    const TcChain tc = tc_chain();   // seed: the literal +0, stored; every step accumulates
    #pragma unroll
    for (int e = 0; e < 32; ++e) o[e] = 0.f;
    tc_seed(tc, 0, o);
    tc_seeded(tc);
    if (tc.issuer)
      for (int k = 0; k < 8; ++k)
        tc_step(tc, 0, tc_desc_kmajor(sht.half(k >> 2).base, 16 * (k & 3)), tc_desc_kmajor(qt.half(k >> 2).base, 16 * (k & 3)),
                tc_idesc<64, false, false>());
    tc_issued(tc);
    tc_finish(tc);
    tc_result(tc, 0, o);
"""
_SW_M = """    wg_fence();
    #pragma unroll
    for (int k = 0; k < 4; ++k)   // k16 step k = chunk rows 16k..16k+15
      wgmma_n64_ss(o, desc_kmajor(ob.d, 16 * k), desc_kmajor(ob.m, 16 * k), true);
    wg_commit();
    wg_wait<0>();
"""
_SW_M_TC = """    tc_seed(tc, 0, o);   // seed: the computed CHAIN128(S^, q^_j) (*) e(G_j), stored; every step accumulates
    tc_seeded(tc);
    if (tc.issuer)
      for (int k = 0; k < 4; ++k)   // k16 step k = chunk rows 16k..16k+15
        tc_step(tc, 0, tc_desc_kmajor(ob.d, 16 * k), tc_desc_kmajor(ob.m, 16 * k), tc_idesc<64, false, false>());
    tc_issued(tc);
    tc_finish(tc);
    tc_result(tc, 0, o);
"""
_SW_K = """  constexpr int NVH = D / VR;
  sweep_cta<VR>(p, smem_raw, r / (p.hv * NVH), (r / NVH) % p.hv, r % NVH);
"""
_SW_K_NEW = ("  constexpr int NVH = D / VR;\n"
             + _only("  static_assert(sizeof(SwSmem<VR>) + 1024 <= 232448, \"room for the chain protocol\");\n"
                     "  tc_cta_begin(128);   // the consumer warpgroup's chains\n")
             + "  sweep_cta<VR>(p, smem_raw, r / (p.hv * NVH), (r / NVH) % p.hv, r % NVH);\n" + _only("  tc_cta_end(128);\n"))
_SW_OK = """  __syncthreads();
  if (tid == CONSUMERS) out_producer<VR>(p, sm);
  else if (tid < CONSUMERS) out_consumer(p, sm);
"""
_SW_OK_NEW = ("  __syncthreads();\n"
              + _only("  static_assert(sizeof(OutSmem) + 1024 <= 232448, \"room for the chain protocol\");\n"
                      "  tc_cta_begin(64);\n")
              + "  if (tid == CONSUMERS) out_producer<VR>(p, sm);\n  else if (tid < CONSUMERS) out_consumer(p, sm);\n"
              + _only("  tc_cta_end(64);\n"))

_FU_TOP = """  float acc[FNA];
  const bool zero_start = g.k == 0 && si < 0;
"""
_FU_D = """    wg_fence();
    #pragma unroll
    for (int s = 0; s < 8; ++s)
      wgmma_ss<FVR, 0>(acc, desc_kmajor(wt.half(s >> 2).base, 16 * (s & 3)), desc_kmajor(shat.half(s >> 2).base, 16 * (s & 3)),
                       s > 0);
    wg_commit();
"""
_FU_D_TC = """    #pragma unroll
    for (int e = 0; e < FNA; ++e) acc[e] = 0.f;   // seed: the literal +0, stored; every step accumulates
    tc_seed(tc, 0, acc);
    tc_seeded(tc);
    if (tc.issuer)
      for (int s = 0; s < 8; ++s)
        tc_step(tc, 0, tc_desc_kmajor(wt.half(s >> 2).base, 16 * (s & 3)), tc_desc_kmajor(shat.half(s >> 2).base, 16 * (s & 3)),
                tc_idesc<FVR, false, false>());
    tc_issued(tc);
"""
_FU_DW = """  const float lam0 = gt.lam[16 * warp + gq], lam1 = gt.lam[16 * warp + gq + 8];
  wg_wait<0>();
"""
_FU_DW_NEW = ("  const float lam0 = gt.lam[16 * warp + gq], lam1 = gt.lam[16 * warp + gq + 8];\n"
              + _alt("  if (!zero_start) {\n    tc_finish(tc);\n    tc_result(tc, 0, acc);\n  }\n", "  wg_wait<0>();\n"))
_FU_S = """    wg_fence();
    #pragma unroll
    for (int s = 0; s < 4; ++s)
      #pragma unroll
      for (int db = 0; db < 2; ++db)
        wgmma_ss<FVR, 1>(ST[db], desc_mnmajor_a(kt.half(db).base, 16 * s), desc_kmajor(dtl.base, 16 * s), true);
    wg_commit();
    wg_wait<0>();
"""
_FU_S_TC = """    tc_seed(tc, 0, ST[0]);    // seeds: the computed S_c (*) e(G_63), stored; every step accumulates
    tc_seed(tc, FVR, ST[1]);
    tc_seeded(tc);
    if (tc.issuer)
      for (int s = 0; s < 4; ++s)
        for (int db = 0; db < 2; ++db)
          tc_step(tc, FVR * db, tc_desc_mnmajor_a(kt.half(db).base, 16 * s), tc_desc_kmajor(dtl.base, 16 * s),
                  tc_idesc<FVR, true, false>());
    tc_issued(tc);
    tc_finish(tc);
    tc_result(tc, 0, ST[0]);
    tc_result(tc, FVR, ST[1]);
"""
_FU_O = """    wg_fence();
    #pragma unroll
    for (int s = 0; s < 8; ++s)
      wgmma_ss<FVR, 0>(o, desc_kmajor(qt.half(s >> 2).base, 16 * (s & 3)), desc_kmajor(shat.half(s >> 2).base, 16 * (s & 3)),
                       s > 0);
    wg_commit();
    wg_wait<0>();
"""
_FU_O_TC = """    #pragma unroll
    for (int e = 0; e < FNA; ++e) o[e] = 0.f;   // seed: the literal +0, stored; every step accumulates
    tc_seed(tc, 0, o);
    tc_seeded(tc);
    if (tc.issuer)
      for (int s = 0; s < 8; ++s)
        tc_step(tc, 0, tc_desc_kmajor(qt.half(s >> 2).base, 16 * (s & 3)), tc_desc_kmajor(shat.half(s >> 2).base, 16 * (s & 3)),
                tc_idesc<FVR, false, false>());
    tc_issued(tc);
    tc_finish(tc);
    tc_result(tc, 0, o);
"""
_FU_M = """  wg_fence();
  #pragma unroll
  for (int s = 0; s < 4; ++s) wgmma_ss<FVR, 0>(o, desc_kmajor(mt.base, 16 * s), desc_kmajor(dt.base, 16 * s), true);
  wg_commit();
"""
_FU_M_TC = """  tc_seed(tc, 0, o);   // seed: +0 or the computed CHAIN128(q^_j, S^) (*) e(G_j), stored; every step accumulates
  tc_seeded(tc);
  if (tc.issuer)
    for (int s = 0; s < 4; ++s)
      tc_step(tc, 0, tc_desc_kmajor(mt.base, 16 * s), tc_desc_kmajor(dt.base, 16 * s), tc_idesc<FVR, false, false>());
  tc_issued(tc);
"""
_FU_MW = """  wg_wait<0>();
  wg_pin(o);
  wg_sync(wg);   // every warp's chains and saves have read S^: its tile takes the outputs
"""
_FU_MW_NEW = (_alt("  tc_finish(tc);\n  tc_result(tc, 0, o);\n", "  wg_wait<0>();\n")
              + "  wg_pin(o);\n  wg_sync(wg);   // every warp's chains and saves have read S^: its tile takes the outputs\n")
_FU_K_IN = "    const int j0 = FULL ? 0 : p.pos_in(n) & (C - 1), nch = chunks_of(len, j0);\n"
_FU_K_OUT = "    if (so >= 0 && tid < NPOS) p.st.pos(so, h)[tid] = p.pos_in(n) + len;\n"

#: static shared memory of the chain protocol (TcCta), rounded to the dynamic array's alignment
_ROOM = "sizeof({0}) + 1024 <= 232448"
TC_EDITS = [
    ("tile.cuh", _T_TOP, _T_TOP_NEW),
    ("tile.cuh", _T_WG, _T_WG_NEW),
    ("tile.cuh", _T_END, _T_END_NEW),
    ("wy_chunk.cuh", _WY, _alt(_WY_TC, _WY)),
    ("wy.cu", _WYK_IN, _WYK_IN + _only("  static_assert(" + _ROOM.format("WySmem") + ", \"room for the chain protocol\");\n"
                                         "  tc_cta_begin(256);   // two warpgroups' chains\n")),
    ("wy.cu", _WYK_OUT, _WYK_OUT_NEW),
    ("sweep.cu", _SW_D, _alt(_SW_D_TC, _SW_D)),
    ("sweep.cu", _SW_DW, _SW_DW_NEW),
    ("sweep.cu", _SW_S, _alt(_SW_S_TC, _SW_S)),
    ("sweep.cu", _SW_O, _alt(_SW_O_TC, _SW_O)),
    ("sweep.cu", _SW_M, _alt(_SW_M_TC, _SW_M)),
    ("sweep.cu", _SW_K, _SW_K_NEW),
    ("sweep.cu", _SW_OK, _SW_OK_NEW),
    ("fused.cu", _FU_TOP, _FU_TOP + _only("  const TcChain tc = tc_chain();\n")),
    ("fused.cu", _FU_D, _alt(_FU_D_TC, _FU_D)),
    ("fused.cu", _FU_DW, _FU_DW_NEW),
    ("fused.cu", _FU_S, _alt(_FU_S_TC, _FU_S)),
    ("fused.cu", _FU_O, _alt(_FU_O_TC, _FU_O)),
    ("fused.cu", _FU_M, _alt(_FU_M_TC, _FU_M)),
    ("fused.cu", _FU_MW, _FU_MW_NEW),
    ("fused.cu", _FU_K_IN, _FU_K_IN + _only("    static_assert(" + _ROOM.format("Sm") + ", \"room for the chain protocol\");\n"
                                            "    tc_cta_begin(256);   // two warpgroups' chains\n")),
    ("fused.cu", _FU_K_OUT, _FU_K_OUT + _only("    tc_cta_end(256);\n")),
]
#: files of kernels/core_sm90 written here, not derived (the tcgen05 primitives)
HOPPER_AUTHORED = ("tc.cuh",)
#: kernels/core_sm100, written here: Blackwell-only executions of core_sm90's programs, built for sm_100a in place
#: of the core_sm90 file they name (_extension.TC_SOURCES); the Hopper build never reads them
BLACKWELL_AUTHORED = {"wy.cu": "core_sm90/wy.cu", "pass2.cu": "core_sm90/sweep.cu"}


EDITS = [
    "core/*: every `gdn_cpr_sm100` -> `gdn_hetero` (namespace and message prefixes); no other token changes",
    "core/recipe.cuh, core_sm90/recipe.cuh: C, NC and the k step come from -DGDN_HET_CHUNK / -DGDN_HET_L2_LANES / "
    "-DGDN_HET_K_STEP (#error without them; static_asserts pin the layout the source is built for); CE = D / NC",
    "core/bindings.cu: adds the `schedule()` readback",
    "core/decode.cu: the coefficients xu, xw past the row are stored as literal +0 (the design's kernel_next C2, "
    "as gdn_cpr_sm90 at 58731172); the origin's K-step skip of the u, w and o chains is kept (the schedule "
    "reference's proved step program prog.chain64.prune)",
    "core_sm90/*: `gdn_cpr_sm90` -> `gdn_hetero_sm90` (message prefixes), `gdn_cpr` -> `gdn_hsm90` (namespace and "
    "symbol prefix); core_sm90/prefill.cu + bindings.cpp: adds the `schedule()` readback; no other token changes",
    "conv/*: every `conv_sm90` -> `conv_hetero`; no other token changes",
    "core_sm90/{tile.cuh,wy_chunk.cuh,wy.cu,sweep.cu,fused.cu}: each wgmma chain site and the kernels' entry/exit "
    "gain an `#if GDN_CHAINS_TCGEN05` alternative (TC_EDITS: the tcgen05 realisation of the same K16 chains, built "
    "for sm_100a with -DGDN_CHAINS_TCGEN05=1); without the flag the origin's statements compile unchanged. "
    "core_sm90/tc.cuh is authored here (origin null)",
]


def _once(text: str, old: str, new: str, what: str, count: int = 1) -> str:
    if text.count(old) != count:
        raise RuntimeError(f"{what}: expected exactly {count} occurrence(s) of the text this edit replaces, found "
                           f"{text.count(old)}; the origin moved -- re-derive by hand and update EDITS")
    return text.replace(old, new)


def derive_core(name: str, text: str) -> str:
    if name == "recipe.cuh":
        text = _once(text, RECIPE_OLD, RECIPE_NEW.replace("gdn_hetero", "gdn_cpr_sm100"), "recipe.cuh constants")
    text = text.replace("gdn_cpr_sm100", "gdn_hetero")
    if name == "bindings.cu":
        text = _once(text, BIND_OLD, BIND_NEW, "bindings.cu module")
    if name == "decode.cu":
        text = _once(text, C2_OLD, C2_NEW, "decode.cu literal +0 coefficients")
    return text


def derive_hopper(name: str, text: str) -> str:
    text = text.replace("gdn_cpr_sm90", "gdn_hetero_sm90")
    text = re.sub(r"gdn_cpr(?!_sm100)", "gdn_hsm90", text)
    if name == "recipe.cuh":
        new = RECIPE_NEW.replace("gdn_hetero", "gdn_hsm90").replace("bindings.cu reads", "prefill.cu reads")
        text = _once(text, RECIPE_OLD.replace("gdn_cpr_sm100", "gdn_hsm90"), new, "core_sm90/recipe.cuh constants")
    if name == "prefill.cu":
        text = text.rstrip("\n") + "\n" + HOP_SCHEDULE_FN
    if name == "bindings.cpp":
        text = _once(text, HOP_BIND_DECL_OLD, HOP_BIND_DECL_NEW, "core_sm90/bindings.cpp declaration")
        text = _once(text, HOP_BIND_OLD, HOP_BIND_NEW, "core_sm90/bindings.cpp module")
    for i, (file, old, new) in enumerate(TC_EDITS):
        if file == name:
            text = _once(text, old, new, f"core_sm90/{name}: tcgen05 edit {i}")
    return text


def derive_conv(name: str, text: str) -> str:
    del name
    return text.replace("conv_sm90", "conv_hetero")


DERIVE = {"core": derive_core, "core_sm90": derive_hopper, "conv": derive_conv}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class OriginUnavailable(RuntimeError):
    """The recorded origin commit is not in this checkout's object store (or there is no git)."""


@lru_cache(None)
def origin(commit: str, path: str) -> bytes:
    """The bytes of ``path`` at ``commit``, from the object store."""
    try:
        out = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:{path}"], capture_output=True, check=False)
    except OSError as e:
        raise OriginUnavailable(str(e)) from e
    if out.returncode != 0:
        raise OriginUnavailable(f"{commit[:12]}:{path}: {out.stderr.decode(errors='replace').strip()[:200]}")
    return out.stdout


def derived() -> dict[str, tuple[bytes, str, str, bytes]]:
    """``{kernels-relative path: (derived bytes, origin path, origin commit, origin bytes)}``."""
    out = {}
    for sub, (base, commit, files) in ORIGINS.items():
        for name in files:
            src = origin(commit, f"{base}/{name}")
            out[f"{sub}/{name}"] = (DERIVE[sub](name, src.decode()).encode(), f"{base}/{name}", commit, src)
    return out


def manifest() -> dict:
    return json.loads((TREE / "SOURCES.json").read_text())


def check() -> dict:
    """``{"differs": [...], "origin_unavailable": [...], "checked": n}``: files whose bytes are not the derivation
    of their recorded origin. Where the origin commit cannot be read the file is listed under
    ``origin_unavailable`` and is not compared (the manifest's own SHA-256, which ``ops/_hetero_build`` enforces,
    still pins it)."""
    recorded = {rec["file"]: rec for rec in manifest()["files"]}
    differs, missing, checked = [], [], 0
    for sub, (base, commit, files) in ORIGINS.items():
        for name in files:
            rel = f"{sub}/{name}"
            rec = recorded.get(rel)
            if rec is None or not (K / rel).is_file() or rec.get("origin_commit") != commit:
                differs.append(rel)
                continue
            try:
                src = origin(commit, f"{base}/{name}")
            except OriginUnavailable:
                missing.append(rel)
                continue
            want = DERIVE[sub](name, src.decode()).encode()
            checked += 1
            if (K / rel).read_bytes() != want or rec["sha256"] != sha(want) or rec["origin_sha256"] != sha(src):
                differs.append(rel)
    return {"differs": differs, "origin_unavailable": missing, "checked": checked}


def write() -> int:
    files = []
    for rel, (data, src, commit, raw) in sorted(derived().items()):
        dst = K / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        files.append({"file": rel, "sha256": sha(data), "origin": src, "origin_commit": commit,
                      "origin_sha256": sha(raw)})
    for p in sorted((K / "reference").glob("*")) if (K / "reference").is_dir() else []:
        if p.is_file():
            files.append({"file": f"reference/{p.name}", "sha256": sha(p.read_bytes()), "origin": None,
                          "origin_commit": None, "origin_sha256": None})
    for name in HOPPER_AUTHORED:
        files.append({"file": f"core_sm90/{name}", "sha256": sha((K / "core_sm90" / name).read_bytes()), "origin": None,
                      "origin_commit": None, "origin_sha256": None})
    for name in sorted(BLACKWELL_AUTHORED):
        files.append({"file": f"core_sm100/{name}", "sha256": sha((K / "core_sm100" / name).read_bytes()), "origin": None,
                      "origin_commit": None, "origin_sha256": None})
    if (K / "RECIPE.md").is_file():      # the stated programs: part of the tree, so part of both digests
        files.append({"file": "RECIPE.md", "sha256": sha((K / "RECIPE.md").read_bytes()), "origin": None,
                      "origin_commit": None, "origin_sha256": None})
    data = {
        "_README": [
            "The heterogeneous op class's GDN sources, compiled by ops/_hetero_build: ONE numerical program per "
            "operator (kernels/RECIPE.md), bound by gdn_sm90_100 / conv_sm90_100 on Hopper and gdn_sm100_90 / "
            "conv_sm100_90 on Blackwell.",
            "core/ is the portable execution (mma.sync only; sm_90a and sm_100a), derived from "
            "ops/gdn/gdn_cpr_sm100/csrc. core_sm90/ is the Hopper-side execution of the same program (wgmma chunk "
            "form; sm_90a only), derived from ops/gdn/gdn_cpr_sm90/csrc. conv/ is derived from ops/gdn/conv_sm90/csrc "
            "(scalar; conv_sm100's source uses f32x2 PTX and does not assemble for sm_90a). Each by the mechanical "
            "edits listed in isoexec_edits (ops/gdn/hetero_gdn/_derive.py) from the file at origin_commit; "
            "origin_sha256 is that file. ops/gdn/tests/test_hetero_gdn_vendor_cpu.py re-derives every file where "
            "the commit is available.",
            "core_sm100/ is authored for the class (no origin): Blackwell-only executions of core_sm90's programs "
            "(pass 1 and the sequential sweep), compiled for sm_100a in place of core_sm90/wy.cu and sweep.cu; the "
            "sm_90a build does not read them.",
            "reference/ is this class's own literal reference and RECIPE.md the stated programs (no origin).",
            "A change to any file here is a recipe change on BOTH devices: the recipe digests cover this tree.",
        ],
        "origin": {"tree": "isoexec", "portable": {"branch": "hetero-sm90-100", "commit": PORTABLE_COMMIT},
                   "policy": {"branch": "sm90-policy-gdn", "commit": POLICY_COMMIT,
                              "changes": ["6ad605ce conv_sm90: tap chain seeded with +0",
                                          "d1c4892d gdn_cpr_sm90 decode: literal +0 coefficients past the row",
                                          "b3845bc1 gdn_cpr_sm90 prefill: the record's state moved as whole fragments "
                                          "(ownership; no atomics)",
                                          "58731172 gdn_cpr_sm90 decode: the K-step skip restored as a stated step "
                                          "program"]},
                   "captured": "2026-12-02"},
        "isoexec_edits": EDITS,
        "files": files,
    }
    (TREE / "SOURCES.json").write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {len(files)} files under {K}")
    return 0


def main(argv) -> int:
    if (argv[0] if argv else "check") == "write":
        return write()
    out = check()
    print(out)
    return 1 if out["differs"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
