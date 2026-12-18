"""silu_fast + silu_fixup (csrc/common.cuh) equal div.rn(z, add.rn(1, expf(-z))) in fp32, on every bf16 gate.

The gated kernel's output test (test_gated_all_gates_gpu.py) compares bf16 outputs, where a one-ulp fp32
error in the quotient can vanish in the final rounding. This test compiles the kernel's own device functions
(the header itself, the build's numerics flags) and compares the fp32 quotient bit for bit with __fdiv_rn on
all 65536 gate patterns, NaN payloads included, and counts how many take the rare (div.rn) path.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires H100/SM90"
)

CSRC = Path(__file__).resolve().parents[1] / "csrc"

CUDA = r"""
#include "common.cuh"
#include <torch/extension.h>
using namespace norms_sm90;

__global__ void quotients(float *fast, float *ref, int *rare) {
  const unsigned u = blockIdx.x * blockDim.x + threadIdx.x;  // grid covers 65536 gates exactly
  float s[1] = {__uint_as_float(u << 16)}, z[1];
  const bool any = silu_fast<1>(s, z);
  silu_fixup<1>(s, z, any);                                    // whole warps: the vote is warp-wide
  fast[u] = s[0];
  ref[u] = __fdiv_rn(z[0], __fadd_rn(1.f, expf(-z[0])));
  rare[u] = any;
}

std::vector<torch::Tensor> run() {
  auto f = torch::empty({65536}, torch::dtype(torch::kFloat).device(torch::kCUDA));
  auto r = torch::empty_like(f);
  auto k = torch::empty({65536}, torch::dtype(torch::kInt).device(torch::kCUDA));
  quotients<<<256, 256>>>(f.data_ptr<float>(), r.data_ptr<float>(), k.data_ptr<int>());
  return {f, r, k};
}
"""


def test_quotient_equals_div_rn_on_every_gate():
    from torch.utils.cpp_extension import load_inline

    mod = load_inline(
        "norms_sm90_silu_quotient_check", cpp_sources="std::vector<torch::Tensor> run();", cuda_sources=CUDA,
        functions=["run"], extra_include_paths=[str(CSRC)],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--ftz=false", "--fmad=false",
                           "--expt-relaxed-constexpr", "-std=c++20"],
    )
    fast, ref, rare = mod.run()
    bad = (fast.view(torch.int32) != ref.view(torch.int32)).nonzero().flatten()
    assert bad.numel() == 0, [hex(int(i) << 16) for i in bad[:8]]
    # the fast path is the common one: the rare path covers z <= -87.5, -inf, +-0, +inf and NaN only
    z = (torch.arange(65536, device="cuda", dtype=torch.int32) << 16).view(torch.float32)
    expected_rare = (z <= -87.5) | (z == 0) | torch.isinf(z) | torch.isnan(z)
    assert torch.equal(rare.bool(), expected_rare)
