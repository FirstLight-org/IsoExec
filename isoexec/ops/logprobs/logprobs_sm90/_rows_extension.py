"""Build the SM90 engine token-gather / trainer sampled-path extension lazily (no build on import).

A further extension from ``csrc/`` (``rows.cu`` includes ``logprobs.cu``, so its leaf states and row merge are
that file's code; the build directory hashes the whole directory, so a change to ``logprobs.cu`` rebuilds it)."""

from functools import lru_cache

from isoexec.ops.build_cache import DIAGNOSTIC_FLAGS, build_sm90_extension

SOURCES = ("rows_bindings.cpp", "rows.cu")


@lru_cache(None)
def extension():
    """The loaded ``isoexec_logprobs_rows_sm90_cuda`` module; compiled on the first call."""
    return build_sm90_extension("logprobs_rows", __file__, SOURCES, include_cccl=True,
                                extra_cuda_flags=DIAGNOSTIC_FLAGS)
