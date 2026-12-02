"""Map IsoExec's variable-length attention calls onto the dense rectangles the vendored kernels take.

Ownership only. A kernel call is one rectangle: ``B`` sequences, ``Sq`` query rows, ``Sk`` keys, bottom-right
causal, so row ``r`` has border (number of valid keys, a prefix) ``r + (Sk - Sq) + 1``. An IsoExec sequence ``b``
has ``q_b`` query rows right-aligned to its ``k_b`` keys: its query ``i`` has border ``i + (k_b - q_b) + 1``.
Put sequence ``b`` at row offset

    row0_b = (k_b - q_b) - (Sk - Sq)

and every one of its rows has exactly its own border, whatever else shares the rectangle. That needs
``Sk - Sq <= k_b - q_b`` for every member and ``Sk >= k_b``; the tightest rectangle of a group is
``Sk = max k_b``, ``Sq = Sk - min (k_b - q_b)``. Rows of the rectangle that belong to no query are computed and
dropped. Prefill, chunked prefill, prefix-cache continuation and decode are all this one mapping.

The grouping (which sequences share a rectangle) trades launches against dropped rows. It never changes a bit
(the recipe makes a row's bits independent of the call's B, Sq and Sk), so the cost model below is free to be
retuned; nothing digests it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

#: Cost of one more kernel launch (and its gather/scatter), in the model's units: (32-row block) x keys.
CALL_COST = 1 << 17
#: Packed query rows (tokens x Hq/Hkv) the kernels process for the price of one K/V pass.
ROW_BLOCK = 32


@dataclass(frozen=True)
class Rect:
    """One kernel call: sequences ``seqs`` (indices into the call's batch) in a ``[len(seqs), Sq, Sk]`` rectangle."""

    seqs: tuple[int, ...]
    Sq: int
    Sk: int
    #: first rectangle row of each member's queries
    row0: tuple[int, ...]

    @property
    def batch(self) -> int:
        return len(self.seqs)


def _cost(n: int, sq: int, sk: int, ratio: int) -> int:
    return CALL_COST + n * (-(-sq * ratio // ROW_BLOCK)) * sk


def plan(q_lens: Sequence[int], k_lens: Sequence[int], *, ratio: int = 1, max_cells: int | None = None) -> list[Rect]:
    """Group the sequences of one call into rectangles.

    ``q_lens[b]`` query rows right-aligned to ``k_lens[b]`` keys (``k >= q``); sequences without queries are
    left out. ``ratio`` = Hq / Hkv (cost model only). ``max_cells`` bounds ``B * Sk`` of a rectangle (the dense
    K/V staging buffer); a single sequence longer than the bound still gets its own rectangle.
    Deterministic: a function of the lengths alone.
    """
    if len(q_lens) != len(k_lens):
        raise ValueError("plan: q_lens and k_lens differ in length")
    order = []
    for b, (q, k) in enumerate(zip(q_lens, k_lens)):
        q, k = int(q), int(k)
        if q < 0 or k < q:
            raise ValueError(f"plan: sequence {b} has {q} queries over {k} keys (queries are a suffix of the keys)")
        if q:
            order.append((k - q, k, b, q))
    order.sort()

    rects: list[Rect] = []
    group: list[tuple[int, int, int, int]] = []
    dmin = kmax = 0

    def close() -> None:
        if group:
            sq = kmax - dmin
            rects.append(Rect(seqs=tuple(g[2] for g in group), Sq=sq, Sk=kmax,
                              row0=tuple(g[0] - dmin for g in group)))

    for item in order:
        d, k, _, q = item
        if group:
            k2 = max(kmax, k)
            merged = _cost(len(group) + 1, k2 - dmin, k2, ratio)
            apart = _cost(len(group), kmax - dmin, kmax, ratio) + _cost(1, q, k, ratio)
            fits = max_cells is None or (len(group) + 1) * k2 <= max_cells
            if merged <= apart and fits:
                group.append(item)
                kmax = k2
                continue
            close()
        group = [item]
        dmin, kmax = d, k
    close()
    return rects


def check(rects: Sequence[Rect], q_lens: Sequence[int], k_lens: Sequence[int]) -> None:
    """Assert the mapping's invariants (tests; cheap enough to run in debug paths)."""
    seen = set()
    for r in rects:
        for b, row0 in zip(r.seqs, r.row0):
            q, k = int(q_lens[b]), int(k_lens[b])
            assert b not in seen, f"sequence {b} planned twice"
            seen.add(b)
            assert 0 <= row0 and row0 + q <= r.Sq and k <= r.Sk, (b, row0, q, k, r)
            # every query row has its own border: i + (k - q) + 1 == (row0 + i) + (Sk - Sq) + 1
            assert row0 + (r.Sk - r.Sq) == k - q, (b, row0, q, k, r)
    assert seen == {b for b, q in enumerate(q_lens) if int(q) > 0}


__all__ = ["CALL_COST", "ROW_BLOCK", "Rect", "check", "plan"]
