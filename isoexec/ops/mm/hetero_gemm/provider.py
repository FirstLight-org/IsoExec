"""Install the heterogeneous class's GEMM as the process-wide ``mm`` provider (either side).

Same seat as ``mm_sm90.integration.install_mm_sm90``: outermost on ``mm_batch_invariant.matmul_persistent``,
the callable the trainer's ``mm`` binding, ``logprobs.head`` and the engine's rebound entry points resolve at
call time. The difference is what happens to a shape the recipe does not express (bias, non-bf16, K % 8):
the arch family falls through to the Triton kernel beneath; here that would be a kernel with no twin on the
other device, so the call REFUSES -- unless ``ISOEXEC_OP_CLASS_INCOMPLETE=1``, where it falls through, is
logged once per reason and counted in ``stats()["declined"]``.
"""

from __future__ import annotations

import torch

from isoexec.core import op_class_env as env
from isoexec.ops.mm import hetero_recipe as recipe
from isoexec.ops.mm import mm_batch_invariant as V
from isoexec.ops.mm import mm_runtime_seam as seam
from isoexec.ops.mm.hetero_gemm import binding

__all__ = ["HeteroGemmRefusal", "install", "installed", "record", "stats", "uninstall_for_tests"]

_WRAPPER = None
_BELOW = None
_STATS = {"served": 0, "declined": 0}
_DECLINE_LOGGED: set[str] = set()


class HeteroGemmRefusal(RuntimeError):
    """A GEMM reached the class provider in a shape ``hetero_gemm_segtree_v1`` does not express."""


def record() -> dict:
    return recipe.record()


def stats() -> dict:
    return dict(_STATS)


def installed() -> bool:
    return _WRAPPER is not None and V.matmul_persistent is _WRAPPER


def _decline_reason(a, b, bias) -> str | None:
    if bias is not None:
        return "a fused bias (the recipe has no epilogue: alpha = 1, beta = 0, no bias)"
    if a.dim() != 2 or b.dim() != 2:
        return f"operands of rank {a.dim()}, {b.dim()}"
    return binding.unsupported_reason(a, b.t(), recipe.COLUMN_SEGMENTS)


def install(op_class: str) -> bool:
    """Wrap the current ``matmul_persistent`` with the class's GEMM for ``op_class``. Idempotent."""
    global _WRAPPER, _BELOW

    if op_class not in env.CLASSES:
        raise ValueError(f"unknown op class {op_class!r}")
    if installed():
        if getattr(_WRAPPER, "_isoexec_op_class", None) != op_class:
            raise RuntimeError(f"the mm provider of {_WRAPPER._isoexec_op_class} is installed; cannot install {op_class}")
        return True
    if getattr(V.matmul_persistent, "_isoexec_sm90_segtree", False) or getattr(V.matmul_persistent, "_isoexec_sm100", False):
        raise RuntimeError(
            f"an arch-family mm provider is already installed on matmul_persistent; {env.CLASS_ENV}={op_class} must "
            f"be set before the process installs its kernels, so one provider serves every GEMM")
    side = binding.side(env.DEVICE_ARCH[op_class])
    side.require_device()
    side.arch_ext()      # build + load now: a missing toolchain fails at install, not at the first token
    side.decode_ext()

    below = V.matmul_persistent
    stock = getattr(V, "_isoexec_stock_matmul_persistent", below)

    def matmul_persistent_hetero(a, b, bias=None):
        """``hetero_gemm_segtree_v1`` at S = 1 for every GEMM over an unsharded K axis; refuses the rest."""
        why = _decline_reason(a, b, bias)
        if why is None:
            _STATS["served"] += 1
            return side.mm(a, b)
        if not env.incomplete_allowed():
            raise HeteroGemmRefusal(
                f"mm ({env.CLASS_ENV}={op_class}): {recipe.RECIPE_ID} does not express a GEMM with {why} "
                f"(a={tuple(a.shape)}/{a.dtype}, b={tuple(b.shape)}/{b.dtype}). Refusing rather than running "
                f"{getattr(below, '__name__', below)}: it has no twin on {env.DEVICE_ARCH[env.TWIN[op_class]]}. "
                f"Development only: {env.INCOMPLETE_ENV}=1 lets it fall through, logged.")
        _STATS["declined"] += 1
        if why not in _DECLINE_LOGGED:
            _DECLINE_LOGGED.add(why)
            print(f"[ISOEXEC-OP-CLASS] INCOMPLETE FAMILY: mm with {why} falls through to "
                  f"{getattr(below, '__name__', below)} ({env.INCOMPLETE_ENV}=1); not a cross-device twin.", flush=True)
        return below(a, b, bias=bias)

    matmul_persistent_hetero._isoexec_op_class = op_class
    matmul_persistent_hetero._isoexec_hetero_impl = recipe.IMPL_ID
    V._isoexec_stock_matmul_persistent = stock
    V.matmul_persistent = matmul_persistent_hetero
    _WRAPPER, _BELOW = matmul_persistent_hetero, below
    seam.install_vendored_mm()
    print(
        f"[ISOEXEC-MM-HETERO] {recipe.IMPL_ID} installed for op class {op_class} (twin {env.TWIN[op_class]}): recipe "
        f"digest {recipe.digest()}, K schedule {recipe.SEGMENT_POLICY} on {recipe.schedule_inputs()} (digest "
        f"{recipe.schedule_digest()}): S = {recipe.COLUMN_SEGMENTS} for an unsharded K, S = the declared d_max for "
        f"row-parallel weights (default {recipe.DEFAULT_D_MAX}), bf16 in and out. Shapes outside "
        f"the recipe {'fall through (INCOMPLETE)' if env.incomplete_allowed() else 'refuse'}.",
        flush=True,
    )
    return True


def uninstall_for_tests() -> None:
    """Restore the provider that was beneath (tests only: a process installs one provider for its lifetime)."""
    global _WRAPPER, _BELOW
    if installed():
        V.matmul_persistent = _BELOW
    _WRAPPER = _BELOW = None
    _STATS.update(served=0, declined=0)
    _DECLINE_LOGGED.clear()
