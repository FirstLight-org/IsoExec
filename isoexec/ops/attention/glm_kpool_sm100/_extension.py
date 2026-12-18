"""Build the glm_kpool_sm100 extensions lazily under the shared SM100 numerics profile.

Two extensions: ``selector`` (``csrc/selector.cu``) and ``abs`` (``csrc/absorb.cu``: head GEMMs, canonical lists,
weight gradients, the V4.1 FP8 latent quantizer). The profile is ``build_cache.sm100_cuda_flags`` -- ``compute_100a``,
``--ftz=false``, ``--fmad=false`` -- with nothing that overrides it (IEEE division, no FMA contraction, subnormals
preserved). Importing this module builds nothing.
"""

from functools import lru_cache
from pathlib import Path

from isoexec.ops.build_cache import build_sm100_extension, sm100_profile_digest

SOURCES = {"selector": ("selector.cu",), "abs": ("absorb.cu",)}
EXTRA_CUDA_FLAGS = ("-lineinfo", "--ptxas-options=-v,--warn-on-spills")


@lru_cache(None)
def extension(sub: str):
    """The loaded ``isoexec_glm_kpool_<sub>_sm100_cuda`` module; compiled on the first call."""
    return build_sm100_extension(f"glm_kpool_{sub}", __file__, SOURCES[sub], include_csrc=True,
                                 include_cutlass=sub == "abs", extra_cuda_flags=EXTRA_CUDA_FLAGS)


@lru_cache(None)
def profile_digest(sub: str) -> str:
    """Flags + sources: the identity of the compiled program (both sub-ops share csrc/)."""
    return sm100_profile_digest(f"glm_kpool_{sub}", Path(__file__).parent / "csrc",
                                extra_cuda_flags=EXTRA_CUDA_FLAGS)
