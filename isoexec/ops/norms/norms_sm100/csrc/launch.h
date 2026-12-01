// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/ATen.h>

struct __nv_bfloat16;

namespace norms_sm100 {

inline const __nv_bfloat16 *bf16_ptr(const at::Tensor &t) {
  return static_cast<const __nv_bfloat16 *>(t.data_ptr());
}
inline __nv_bfloat16 *bf16_mut(const at::Tensor &t) {
  return static_cast<__nv_bfloat16 *>(t.data_ptr());
}

void launch_rms_fwd(const at::Tensor &x, const at::Tensor &r, const at::Tensor &w,
                    const at::Tensor &hout, const at::Tensor &out, const at::Tensor &rstd,
                    double eps, int mode);
void launch_dual_rms(const at::Tensor (&x)[2], const at::Tensor (&w)[2], const at::Tensor (&y)[2],
                     const at::Tensor (&unit)[2], const at::Tensor (&rstd)[2], double eps, bool save);
void launch_gated_fwd(const at::Tensor &x, const at::Tensor &z, const at::Tensor &w,
                      const at::Tensor &out, const at::Tensor &rstd, double eps, int mode);

void launch_rms_bwd(const at::Tensor &dy, const at::Tensor &x, const at::Tensor &rstd,
                    const at::Tensor &w, const at::Tensor &dres, const at::Tensor &dx,
                    const at::Tensor &dwp, int mode, int64_t bands, int iters);
void launch_gated_bwd(const at::Tensor &dy, const at::Tensor &x, const at::Tensor &z,
                      const at::Tensor &rstd, const at::Tensor &w, const at::Tensor &dx,
                      const at::Tensor &dz, const at::Tensor &dwp, int mode, int64_t bands,
                      int iters);

void launch_dw_fold(const at::Tensor &partials, const at::Tensor &dw);

} // namespace norms_sm100
