"""Geometry of the replicated-input BF16 MegaMoE at every engine EP degree (no GPU).

The production engine is TP8/EP8 (36 experts per rank); the lanes that run on fewer cards measure EP2/EP4. These
checks mirror the kernel's compile-time constraints (``sm100_bf16_mega_moe.cuh``, replicated mode) for the GLM-5.3
geometry at EP 1..8, the host row partition and chunking, and, with ``ISOEXEC_MEGA_COMPILE_TEST=1`` and a CUDA
toolkit, compile the EP8 / EP4 / EP2 kernel instantiations offline so the static assertions themselves run.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from isoexec.ops.moe.deepgemm_sm100.mega_ep import home_slice
from isoexec.ops.moe.deepseek_v41_sm100 import mega

# GLM-5.3-Flash MoE layer
EXPERTS, TOP_K, HIDDEN, INTER = 288, 8, 4096, 2048
BLOCK_N = 128
LOCALITY_DOMAINS = 2                  # kNumDeviceLocalityDomains
LCM_BLOCK_M = 1920                    # kLCMCandidateBlockM: SymmBuffer aligns rows per rank to it
PARITY_RING_STRIDE = 1 << 18          # kIsoexecParityRingStride
PARITY_SHARED_STRIDE = 1 << 14        # kIsoexecParitySharedStride
PARITY_EXPERT_STRIDE = 512            # kIsoexecParityExpertStride (kNumMaxExpertsPerRank)
TRACE_OFFSET = 1 << 19                # ISOEXEC_MEGA_TRACE region in l1_full_count
MAX_RANKS = 72                        # layout::kNumMaxRanks


@pytest.mark.parametrize("world", [2, 4, 8])
def test_shared_expert_splits_into_whole_cluster_slices(world):
    experts_per_rank = EXPERTS // world
    assert EXPERTS % world == 0 and experts_per_rank <= PARITY_EXPERT_STRIDE
    for shape_n in (2 * INTER, HIDDEN):                       # shared L1 (gate|up) and L2 (down) N
        clusters = shape_n // (BLOCK_N * 2)
        assert clusters % world == 0, "one whole-cluster slice of the shared expert per rank"
        per_rank = clusters // world
        # the kernel keeps the device's two locality domains only when every slice splits evenly between them
        domains = LOCALITY_DOMAINS if shape_n % (BLOCK_N * 2 * LOCALITY_DOMAINS * world) == 0 else 1
        assert per_rank % domains == 0
    # TMA-aligned row chunks of the combine / push (1 KiB of BF16)
    assert (HIDDEN * 2) % 1024 == 0
    assert world <= 32 and world <= MAX_RANKS                 # peer flags / increments are one lane per rank


@pytest.mark.parametrize("world", [1, 2, 4, 8])
@pytest.mark.parametrize("engine_tokens", [512, 4096, 8192])
def test_signal_sets_fit_their_parity_strides(world, engine_tokens):
    cap = math.ceil(math.ceil(engine_tokens / world) / LCM_BLOCK_M) * LCM_BLOCK_M
    shared_blocks = math.ceil(world * cap / 8)                # smallest candidate BLOCK_M is 8
    assert shared_blocks <= PARITY_SHARED_STRIDE
    assert 2 * PARITY_SHARED_STRIDE <= 1 << 15                 # MegaMoESignals::kNumMaxSharedL2Blocks
    # ring blocks of the largest ring the host sizes (every candidate BLOCK_M), conservatively all rows routed
    max_pool_rows = world * cap * min(TOP_K, EXPERTS // world) + (EXPERTS // world) * 239
    assert math.ceil(max_pool_rows / 8) <= PARITY_RING_STRIDE < TRACE_OFFSET


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("rows", [1, 3, 7, 8, 33, 128, 4096, 7681])
def test_home_rows_partition_every_row_once(world, rows):
    covered = []
    for rank in range(world):
        lo, hi = home_slice(rows, world, rank)
        covered.extend(range(lo, hi))
    assert covered == list(range(rows))
    # the kernel's home_rank(row): largest q with rows * q / world <= row
    for row in range(min(rows, 512)):
        owner = max(q for q in range(world) if rows * q // world <= row)
        lo, hi = home_slice(rows, world, owner)
        assert lo <= row < hi


@pytest.mark.parametrize("rows,max_rows", [(1, 7680), (7680, 7680), (7681, 7680), (20000, 3840), (5, 2)])
def test_replicated_chunks_cover_the_call(rows, max_rows):
    parts = mega._replicated_chunks(rows, max_rows)
    assert sum(parts) == rows and all(0 < p <= max_rows for p in parts)


def test_replicated_mode_is_the_engine_default(monkeypatch):
    from isoexec.models.glm5_3_flash import bf16_mega

    monkeypatch.delenv(bf16_mega.REPLICATED_ENV, raising=False)
    assert bf16_mega.replicated_mode()
    monkeypatch.setenv(bf16_mega.REPLICATED_ENV, "0")
    assert not bf16_mega.replicated_mode()


def test_replicated_and_dispatch_workspaces_never_share_a_pool_key():
    common = (None, "cuda:0", EXPERTS, TOP_K, HIDDEN, INTER, 1024)
    assert mega.Workspace.pool_key(*common, replicated=True) != mega.Workspace.pool_key(*common)


_INSTANTIATION = """
#include <deep_gemm/impls/sm100_bf16_mega_moe.cuh>
using namespace deep_gemm;
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_bf16_mega_moe_impl<
        {cap}, {hidden}, {inter}, {experts}, 1, {top_k}, {block_m}, 128, 64, {store_m}, 3840, 6, 4096, 128, 128, 256, 148,
        {world}, 0x1.4p+3f, false, true, true, 2, true>);
}};
"""


@pytest.mark.skipif(os.environ.get("ISOEXEC_MEGA_COMPILE_TEST") != "1", reason="offline nvcc compile (ISOEXEC_MEGA_COMPILE_TEST=1)")
@pytest.mark.parametrize("world,block_m,store_m", [(8, 16, 8), (8, 128, 32), (4, 16, 8), (2, 240, 40)])
def test_replicated_kernel_compiles(world, block_m, store_m):
    cuda = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    nvcc = Path(cuda) / "bin" / "nvcc"
    if not nvcc.exists() and shutil.which("nvcc") is None:
        pytest.skip("no CUDA toolkit")
    include = Path(mega.__file__).resolve().parents[2] / "_vendor" / "deep_gemm" / "include"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "kernel.cu"
        src.write_text(_INSTANTIATION.format(cap=1920, hidden=HIDDEN, inter=INTER, experts=EXPERTS, top_k=TOP_K,
                                             block_m=block_m, store_m=store_m, world=world))
        out = subprocess.run([str(nvcc) if nvcc.exists() else "nvcc", str(src), "--cubin", "-o", str(Path(tmp) / "k.cubin"),
                              "--gpu-architecture=sm_100f", "-O3", "-std=c++20", "--expt-relaxed-constexpr",
                              "--expt-extended-lambda", "--diag-suppress=39,161,174,177,186,940",
                              "--compiler-options=-fPIC,-fconcepts,-Wno-deprecated-declarations,-Wno-abi",
                              "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true",
                              "--include-path", str(include), "-Xptxas", "-v"],
                             capture_output=True, text=True, timeout=900)
        assert out.returncode == 0, out.stderr[-4000:]


def test_broadcast_limit_fits_the_kernel_buffer():
    """Decode calls broadcast expert outputs into a [top-k + shared][kIsoexecBroadcastRows][hidden] buffer; the host
    limit never exceeds the rows it holds (the kernel also refuses broadcast above it)."""
    import re

    header = (Path(mega.__file__).resolve().parents[2] / "_vendor" / "deep_gemm" / "include" / "deep_gemm" / "layout"
              / "mega_moe.cuh").read_text()
    rows = int(re.search(r"kIsoexecBroadcastRows = (\d+);", header).group(1))
    assert 0 <= mega.REPLICATED_BROADCAST_ROWS <= rows
    assert 0 <= mega.REPLICATED_SHARED_EARLY_ROWS
    # bytes of the broadcast region at the engine's geometry (one buffer per rank, independent of EP)
    assert (TOP_K + 1) * rows * HIDDEN * 2 <= 16 << 20
