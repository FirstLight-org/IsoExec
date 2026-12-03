"""The ``gqa`` seam of the heterogeneous op class, shared by ``gqa_sm90_100`` and ``gqa_sm100_90``.

``Seam(op_class)`` gives a side its two host cores (the entry points ``ops/attention/resolve.py`` and the vLLM
binding call), its install receipt and its backward. Forward: ``cores.packed_fwd`` / ``cores.paged_fwd`` on the
side's kernels. Backward (outside the recipe, not a cross-device twin): the side's arch family's own GQA
backward on the saved packed ``(q, k, v, out, lse)``.

A geometry the recipe has no kernel for (a head dim outside ``recipe.HEAD_DIMS``, an ``Hq/Hkv`` outside
``recipe.GROUP_RATIOS``) refuses.
With ``ISOEXEC_OP_CLASS_INCOMPLETE=1`` it runs the arch family's core instead: logged once per geometry and
recorded as a fallback of ``attention.core.gqa`` (``ops/_op_class.fell_back()``).
"""

from __future__ import annotations

import importlib
import math
from typing import Any

import torch

from isoexec.core import op_class_env as env
from isoexec.ops.attention import hetero_recipe as recipe
from isoexec.ops.attention.hetero_attn import binding, cores

#: op class -> its arch family's GQA package (the backward's owner, and the incomplete-switch fallback).
NATIVE = {env.HOPPER_SIDE: "isoexec.ops.attention.gqa_sm90", env.BLACKWELL_SIDE: "isoexec.ops.attention.gqa_sm100"}


class HeteroGqaRefusal(RuntimeError):
    """The class's GQA core was asked for a geometry the recipe has no kernel for."""


class Seam:
    def __init__(self, op_class: str):
        if op_class not in env.CLASSES:
            raise ValueError(f"unknown op class {op_class!r}")
        self.op_class = op_class
        self.arch = env.DEVICE_ARCH[op_class]
        self._fn = None
        self._fallbacks: set[tuple] = set()

    # ------------------------------------------------------------------ plumbing
    @property
    def side(self) -> binding.Side:
        return binding.side(self.arch)

    def native(self, module: str):
        return importlib.import_module(f"{NATIVE[self.op_class]}.{module}")

    def _unserved(self, q, hk: int, dk: int, dv: int, where: str) -> bool:
        """False when the recipe serves the geometry. Otherwise refuse, or (development switch) announce the
        arch-family fallback and return True."""
        why = recipe.refuse_reason(q.shape[-1], q.shape[1], hk, dv) if dk == q.shape[-1] else \
            f"K head dim {dk} differs from Q head dim {q.shape[-1]}"
        if why is None:
            return False
        if not env.incomplete_allowed():
            raise HeteroGqaRefusal(
                f"{where} ({env.CLASS_ENV}={self.op_class}): {why}. Refusing rather than running "
                f"{NATIVE[self.op_class].rsplit('.', 1)[1]}: it has no twin on "
                f"{env.DEVICE_ARCH[env.TWIN[self.op_class]]}. Development only: {env.INCOMPLETE_ENV}=1 runs the "
                f"arch family's core for this geometry, logged and recorded.")
        key = (q.shape[-1], q.shape[1], hk, dv)
        if key not in self._fallbacks:
            self._fallbacks.add(key)
            from isoexec.ops import _op_class

            _op_class._fall_back(f"attention.core.gqa[D={key[0]},Hq={key[1]},Hkv={key[2]}]",
                                 NATIVE[self.op_class].split("isoexec.", 1)[1], site=where)
        return True

    # ------------------------------------------------------------------ backward (arch family's)
    def backward(self, dout, q, k, v, out, lse_t, cu, max_seqlen: int, scale: float):
        """``(dq, dk, dv)`` from the arch family's varlen backward. ``lse_t`` is ``[T, Hq]`` natural log."""
        ops = self.native("ops")
        if self.op_class == env.HOPPER_SIDE:   # FA3: head-major LSE, separate q/k boundaries
            return ops.varlen_bwd(dout, q, k, v, out, lse_t.t().contiguous(), cu, cu, max_seqlen, max_seqlen, scale)
        return ops.varlen_bwd(dout, q, k, v, out, lse_t, cu, max_seqlen, scale)   # FA4 SM100: [T, Hq]

    def _function(self):
        if self._fn is not None:
            return self._fn
        seam = self

        class _HeteroPackedAttention(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q, k, v, cu_seqlens, max_seqlen, scale):
                out, lse_t = cores.packed_fwd(seam.side, q, k, v, cu_seqlens, scale, want_lse=True,
                                              max_seqlen=max_seqlen)
                ctx.save_for_backward(q, k, v, out, lse_t, cu_seqlens)
                ctx.args = (max_seqlen, scale)
                return out

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, dout):
                q, k, v, out, lse_t, cu = ctx.saved_tensors
                dq, dk, dv = seam.backward(dout, q, k, v, out, lse_t, cu, *ctx.args)
                return dq, dk, dv, None, None, None

        self._fn = _HeteroPackedAttention
        return self._fn

    # ------------------------------------------------------------------ the two cores
    def trainer_core(self, q, k, v, cu_seqlens, max_seqlen: int, scale: float) -> torch.Tensor:
        """Packed causal self-attention over ``cu_seqlens``: ``q`` [T, Hq, 128], ``k``/``v`` [T, Hk, 128] -> [T, Hq, 128]."""
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("hetero GQA: softmax scale must be finite and positive")
        if self._unserved(q, k.shape[1], k.shape[-1], v.shape[-1], "attention.core.gqa (trainer core)"):
            return self.native("integration").trainer_core(q, k, v, cu_seqlens, max_seqlen, scale)
        cu = cu_seqlens.to(device=q.device, dtype=torch.int32)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            return self._function().apply(q, k, v, cu, int(max_seqlen), float(scale))
        return cores.packed_fwd(self.side, q, k, v, cu, float(scale), want_lse=False, max_seqlen=int(max_seqlen))[0]

    def paged_core(self, q, k_cache, v_cache, *, cu_seqlens_q, seqused_k, block_table, max_seqlen_q: int,
                   max_seqlen_k: int, scale: float, out: torch.Tensor) -> None:
        """Write causal attention of ``q`` [T, Hq, 128] over the paged cache into ``out`` [T, Hq, 128]."""
        if self._unserved(q, k_cache.shape[-2], k_cache.shape[-1], v_cache.shape[-1], "attention.core.gqa (paged core)"):
            return self.native("integration").paged_core(
                q, k_cache, v_cache, cu_seqlens_q=cu_seqlens_q, seqused_k=seqused_k, block_table=block_table,
                max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k, scale=scale, out=out)
        cores.paged_fwd(self.side, q, k_cache, v_cache, cu_seqlens_q, seqused_k, block_table, float(scale), out=out,
                        max_seqlen_q=int(max_seqlen_q), max_seqlen_k=int(max_seqlen_k))
        return None

    def reserve_paged_workspace(self, **kw) -> int:
        """The class's own paged core keeps no workspace. Under the development switch the arch family's core may
        serve a geometry, so its reservation (if it has one) is forwarded."""
        if env.incomplete_allowed():
            reserve = getattr(self.native("integration"), "reserve_paged_workspace", None)
            if reserve is not None:
                return int(reserve(**kw))
        return 0

    # ------------------------------------------------------------------ install
    def install(self, *, deterministic_backward: bool = False) -> dict[str, Any]:
        """Build/load this side's kernels (and the arch family's library, which owns the backward); the receipt."""
        self.side.require_device()
        built = {name: path for name, path in self.side.build_all().items() if name != "reference"}
        built.update({f"{name}_varlen": path for name, path in self.side.build_all_v2().items() if name != "reference"})
        native = self.native("integration").install(deterministic_backward=deterministic_backward)
        return {
            "package": f"attention.gqa_{self.op_class}",
            "op_class": self.op_class,
            "twin": f"attention.gqa_{env.TWIN[self.op_class]}",
            "impl": recipe.TRAINER_IMPL,
            "recipe": recipe.RECIPE_ID,
            "version": recipe.VERSION,
            "recipe_digest": recipe.digest(),
            "seg_keys": {d: recipe.segment_span(d) for d in recipe.HEAD_DIMS},
            "schedule": recipe.schedule(),
            "target_batch": recipe.TARGET_BATCH,
            "head_dims": recipe.HEAD_DIMS,
            "key_tiles": dict(recipe.KEY_TILES),
            "group_ratios": recipe.GROUP_RATIOS,
            "forward": f"{recipe.RECIPE_ID} (per-sequence lengths and paged K/V inside the kernels, "
                       f"ops/attention/hetero_attn/v2; dense rectangles for a page that is not a multiple of "
                       f"{recipe.PAGE_MULTIPLE})",
            "page_multiple": recipe.PAGE_MULTIPLE,
            "backward": {"owner": native.get("package"), "kernels": native.get("backward"),
                         "cross_device_twin": False},
            "extensions": built,
            "incomplete": env.incomplete_allowed(),
            "deterministic_backward_required": deterministic_backward,
        }


__all__ = ["HeteroGqaRefusal", "NATIVE", "Seam"]
