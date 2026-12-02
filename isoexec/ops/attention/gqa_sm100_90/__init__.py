"""Blackwell side of the heterogeneous op class's GQA attention (recipe ``hetero_attn_segtree_v2``; twin:
``gqa_sm90_100``).

Causal GQA attention at head dim 128 over the vendored kernels of ``ops/attention/hetero_attn``: the trainer's
packed core and the engine's paged core. The recipe, its constants and its digest live in
``ops/attention/hetero_recipe.py``, which both sides bind. Importing this package builds nothing.
"""

from .spec import ARCH, IMPLS, OP_CLASS, PAGED_IMPL, RECIPE_ID, TRAINER_IMPL, TWIN_OP_CLASS

__all__ = ["ARCH", "IMPLS", "OP_CLASS", "PAGED_IMPL", "RECIPE_ID", "TRAINER_IMPL", "TWIN_OP_CLASS"]
