"""K-grouped BF16 weight gradients over each expert's stable token order."""
import torch


def weight_grads(rows, dy, bounds, fields, width, needs, sinks, *, offsets=None, route_tiles=None):
    """Return the named weight gradients, or None when the usual per-weight sink must handle them."""
    active = [e for e, (lo, hi) in enumerate(zip(bounds, bounds[1:])) if lo < hi and any(needs[e*fields:(e+1)*fields])]
    if len(active) < 2 or any(sink is not None for e in active for sink in sinks[e*fields:(e+1)*fields]):
        return None
    from isoexec.ops._vendor.deep_gemm import load

    grad = dy.new_empty((len(active), dy.shape[1], rows.shape[1]))
    if rows.is_cuda:
        from .grouped_grad_pack import pack

        packed_dy, packed_x, layout = pack(rows, dy, bounds, active, offsets=offsets, route_tiles=route_tiles)
    else:
        packed_dy, packed_x, layout = _reference_pack(rows, dy, bounds, active)
    load().glm_bf16_grouped_wgrad(packed_dy, packed_x, grad, layout)
    result = [None] * len(needs)
    for batch, e in enumerate(active):
        for field in range(fields):
            i = e * fields + field
            if needs[i]:
                result[i] = grad[batch].narrow(0, field * width, width)
    return result


def _reference_pack(rows, dy, bounds, active):
    counts = [bounds[e + 1] - bounds[e] for e in active]
    starts, ends, actual, capacity = [], [], 0, 0
    for n in counts:
        starts.append(capacity)
        ends.append(actual + n)
        actual += n
        capacity += (n + 127) // 128 * 128
    def index(values, dtype=torch.int64):
        return torch.tensor(values, dtype=dtype, device=rows.device)
    axis = torch.arange(actual, device=rows.device)
    group = torch.bucketize(axis, index(ends[:-1]), right=True)
    first = [0, *ends[:-1]]
    dest = axis + index([a-b for a, b in zip(starts, first)])[group]
    source = None
    if actual != rows.size(0):
        source = axis + index([bounds[e]-b for e, b in zip(active, first)])[group]
    def pad(x):
        out = x.new_zeros((capacity, x.shape[1]))
        return out.index_copy_(0, dest, x if source is None else x.index_select(0, source))

    layout = index([a+n for a, n in zip(starts, counts)], torch.int32)
    return pad(dy), pad(rows), layout
