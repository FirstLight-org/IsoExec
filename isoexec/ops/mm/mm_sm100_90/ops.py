"""Torch-facing surface of the Blackwell side: ``ops/mm/hetero_gemm/binding.Side("sm100")``."""

from __future__ import annotations

from isoexec.ops.mm import hetero_recipe as recipe
from isoexec.ops.mm.hetero_gemm.binding import DECODE_MAX_M, UnsupportedGemm, side, unsupported_reason

ARCH = "sm100"


def _side():
    return side(ARCH)


def gemm(a, w, out_dtype=None, *, segments: int, **kw):
    """``a[M, K] @ w[N, K]^T`` at S = ``segments`` on this side's fast kernels (bf16 unless ``out_dtype``)."""
    import torch

    return _side().gemm(a, w, torch.bfloat16 if out_dtype is None else out_dtype, segments=segments, **kw)


def reference(a, w, out_dtype=None, *, segments: int):
    """The mma.sync oracle built for this arch."""
    import torch

    return _side().reference(a, w, torch.bfloat16 if out_dtype is None else out_dtype, segments=segments)


def mm(a, b):
    """``matmul_persistent`` convention (``b = W.t()``), an unsharded K axis: S = recipe.COLUMN_SEGMENTS."""
    return _side().mm(a, b)


def row_parallel(x, w):
    """A row-parallel weight on one device (TP 1): S = recipe.ROW_LEAVES over the global K, bf16 root."""
    import torch

    return _side().gemm(x, w, torch.bfloat16, segments=recipe.row_segments(x.shape[1]))


def row_parallel_node(x, w, m: int, out):
    """One TP rank's subtree over its ``m`` adjacent segments (fp32 node; bf16 root only at m == ROW_LEAVES)."""
    return _side().row_parallel_node(x, w, m, out)


def build_all() -> dict:
    """Compile and load every extension of this side (no GPU needed); ``{name: shared object}``."""
    return _side().build_all()


def available() -> bool:
    """This side's device and loadable extensions. Never raises."""
    try:
        _side().require_device()
        _side().arch_ext()
        _side().decode_ext()
        return True
    except Exception:  # noqa: BLE001 -- unavailability is an answer here
        return False


__all__ = ["ARCH", "DECODE_MAX_M", "UnsupportedGemm", "available", "build_all", "gemm", "mm", "reference",
           "row_parallel", "row_parallel_node", "unsupported_reason"]
