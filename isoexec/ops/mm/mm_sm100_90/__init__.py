"""Blackwell side of the heterogeneous op class's GEMM (recipe ``hetero_gemm_segtree_v1``; twin: ``mm_sm90_100``).

``A[M,K] @ W[N,K]^T``, bf16 in and out: the vendored tcgen05 kernel plus the shared mma.sync decode and reference
kernels (``ops/mm/hetero_gemm``). The recipe, its constants and its digest live in ``ops/mm/hetero_recipe.py``,
which both sides bind. Importing this package builds nothing.
"""

from .spec import ARCH, IMPLS, IMPL_ID, OP_CLASS, RECIPE_ID, TWIN_OP_CLASS

__all__ = ["ARCH", "IMPLS", "IMPL_ID", "OP_CLASS", "RECIPE_ID", "TWIN_OP_CLASS"]
