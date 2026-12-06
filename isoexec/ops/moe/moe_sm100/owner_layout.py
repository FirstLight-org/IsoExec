"""Physical tile and wave counts for scheduling a BF16 routed training owner."""
from dataclasses import dataclass


def _ceil(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Waves:
    separate: int
    grouped: int


def waves(counts, m, n, columns, sms):
    """Count the waves for independent expert launches and one shared CTA pool."""
    columns = _ceil(columns, n)
    blocks = [_ceil(rows, m) * columns for rows in counts if rows]
    return Waves(sum(_ceil(b, sms) for b in blocks), _ceil(sum(blocks), sms))


def projection_waves(counts, m, columns, sms):
    # swap_kernel schedules a (128-token tile, output-column tile) item to one persistent
    # CTA or CTA pair. A partial 128-row item executes its m-row subtiles sequentially.
    cluster = 2 if m == 128 else 1
    units = sms // cluster
    n = _ceil(columns, 256 * cluster)
    pieces = [_ceil(rows, m) for rows in counts if rows]
    chain = [min(128 // m, length) for length in pieces]
    separate = sum(max(longest, _ceil(length * n, units)) for length,longest in zip(pieces, chain))
    grouped = max(max(chain, default=0), _ceil(sum(pieces) * n, units))
    return Waves(separate, grouped)


def owner_tile(counts, columns, sms):
    """Minimize the critical-path lower bound of the existing persistent CTA and CTA-pair kernels."""
    costs = []
    for m in (32, 64, 128):
        work = projection_waves(counts, m, columns, sms)
        costs.append((work.grouped * m, -m, work))
    _, negative_m, work = min(costs, key=lambda cost: cost[:2])
    return -negative_m, work


@dataclass(frozen=True)
class ProjectionLayout:
    tile: int
    grouped: bool
    dx: bool
    dx_tma: bool


def projection_layout(counts, input_width, columns, fields, sms):
    tile, work = owner_tile(counts, columns, sms)
    active = sum(n > 0 for n in counts)
    grads = waves(counts, 32, 128, input_width, sms)
    pooled = (active > 1 and sum(counts) >= active * 16 and
              (work.separate > work.grouped or grads.separate > grads.grouped))
    dx = fields == 2 or 2 * grads.grouped <= grads.separate
    tma = fields == 2 and grads.grouped >= 1 + fields * len(counts)
    return ProjectionLayout(tile, pooled, dx, tma)
