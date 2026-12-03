"""Trainer core of the heterogeneous class's GDN: the class's deterministic forward with FLA's chunked backward.

Forward: ``ops.trainer_forward`` (``kernels/core``; output bits equal ``ops.prefill`` on the same rows).
Backward (NOT part of the recipe, not bitwise across devices): exactly what ``gdn_cpr_sm100`` runs --
``gdn_cpr_sm100.integration._fla_grads``, i.e. the vendored flash-linear-attention 0.5.2 chunked backward stages
(Triton, loaded by ``gdn_cpr_sm90.fla_backward``) on the forward's saved ``qn, kn, q_rstd, k_rstd, v, A`` (and
``w, h, v_new`` under ``save_states``), then the l2-norm backward in fp32. The saves have the layouts
``gdn_cpr_sm100``'s forward writes because the kernel source is the same; nothing is recomputed by the backward
except what ``_fla_grads`` already recomputes there.
"""

from __future__ import annotations

import torch

from isoexec.ops.gdn import hetero_recipe as recipe
from isoexec.ops.gdn.hetero_gdn import ops

#: The implementation identity of the class's trainer and engine core (arch-neutral).
IMPL = recipe.IMPL_ID
_OWNED = recipe.OWNED


def _fla_grads(*args, **kwargs):
    """``gdn_cpr_sm100``'s backward on this forward's saves (imports no kernel of that package)."""
    from isoexec.ops.gdn.gdn_cpr_sm100.integration import _fla_grads as fla_grads

    return fla_grads(*args, **kwargs)


class _Core(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, a, b, A_log, dt_bias, cu_seqlens, save_states, cu_seqlens_cpu):
        with torch.no_grad():
            o, saved = ops.trainer_forward(q, k, v, a, b, A_log, dt_bias, cu_seqlens, save_states=save_states,
                                           cu_seqlens_cpu=cu_seqlens_cpu)
        ctx.cu_seqlens_cpu = cu_seqlens_cpu
        ctx.names = tuple(saved)
        ctx.save_for_backward(a, b, A_log, dt_bias, cu_seqlens, *saved.values())
        ctx.dtypes = tuple(t.dtype for t in (q, k, v, a, b, A_log, dt_bias))
        return o

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do):
        a, b, A_log, dt_bias, cu_seqlens, *rest = ctx.saved_tensors
        g = _fla_grads(dict(zip(ctx.names, rest)), a, b, A_log, dt_bias, cu_seqlens, do.to(torch.bfloat16),
                       ctx.cu_seqlens_cpu)
        return (*[gr.to(dt) for gr, dt in zip(g, ctx.dtypes)], None, None, None)


def gdn_core(q, k, v, a, b, A_log, dt_bias, cu_seqlens, *, max_seqlen=None, save_states=False,
             cu_seqlens_cpu=None):
    """Trainer forward (packed varlen, zero initial state) with gradients."""
    del max_seqlen
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (q, k, v, a, b, A_log, dt_bias)):
        return _Core.apply(q, k, v, a, b, A_log, dt_bias, cu_seqlens, save_states, cu_seqlens_cpu)
    with torch.no_grad():
        return ops.prefill(q, k, v, a, b, A_log, dt_bias, cu_seqlens)
