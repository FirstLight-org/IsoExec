"""Bit-for-bit comparison of the engine's and the trainer's selected-token logprobs. CPU only (numpy).

Both sides are flat fp32 arrays in the bundle's layout (one value per generated token, sequences
concatenated; ``generated_offsets`` cuts them). Raw bit equality decides a mismatch (``-0.0`` and ``0.0``
differ, NaN payloads are compared as bits). ``max_abs_diff`` is over elements finite on both sides, in
float64; nonfinite trainer values are counted. An empty or partial comparison is never a pass.
"""

from __future__ import annotations

import numpy as np

FIRST = 16  # mismatches listed in the report


def compare(engine: np.ndarray, trainer: np.ndarray, offsets: np.ndarray, token_ids: np.ndarray,
            *, first: int = FIRST) -> dict:
    """Compare ``trainer`` with the first ``trainer.size`` values of ``engine`` (whole sequences)."""
    if engine.dtype != np.dtype("<f4") or trainer.dtype != np.dtype("<f4") or engine.ndim != 1 or trainer.ndim != 1:
        raise ValueError(f"both sides must be flat fp32 arrays, got {engine.dtype}{engine.shape} and "
                         f"{trainer.dtype}{trainer.shape}")
    n = int(trainer.size)
    if n == 0 or n > engine.size or n not in offsets:
        raise ValueError(f"the trainer scored {n} tokens: not a nonempty set of whole sequences of the bundle's "
                         f"{engine.size}")
    engine = engine[:n]
    bad = np.flatnonzero(engine.view("<u4") != trainer.view("<u4"))
    sequence = np.searchsorted(offsets, bad, side="right") - 1
    both = np.isfinite(engine) & np.isfinite(trainer)
    diff = np.abs(trainer[both].astype(np.float64) - engine[both].astype(np.float64))
    listed = [{"sequence": int(sequence[k]), "position": int(i - offsets[sequence[k]]), "token": int(token_ids[i]),
               "engine_bits": f"0x{int(engine.view('<u4')[i]):08x}", "trainer_bits": f"0x{int(trainer.view('<u4')[i]):08x}",
               "engine": float(engine[i]), "trainer": float(trainer[i])}
              for k, i in enumerate(bad[:first])]
    sequences = int(np.searchsorted(offsets, n, side="left"))
    complete = n == int(offsets[-1])
    return {
        "sequences_compared": sequences, "sequences_in_bundle": int(offsets.size - 1),
        "tokens_compared": n, "tokens_in_bundle": int(offsets[-1]), "complete": complete,
        "mismatches": int(bad.size), "mismatching_sequences": int(np.unique(sequence).size),
        "first_mismatches": listed,
        "max_abs_diff": float(diff.max()) if diff.size else 0.0,
        "nonfinite_trainer": int((~np.isfinite(trainer)).sum()),
        "bitwise_equal": bad.size == 0,
        "status": "pass" if bad.size == 0 and complete else ("partial_pass" if bad.size == 0 else "mismatch"),
    }
