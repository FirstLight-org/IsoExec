"""Independent reference of the reducer ``mxchain32.e4m3_e4m3.ue8m0`` (see ``ue8m0.py``).

Nothing here runs on a tensor core or shares code with the kernel path: E4M3 values come from a table, the
quantizers are written in binary64 with explicit rounding, and the block-scaled tensor-core step
(``tcgen05.mma kind::mxf8f6f4.block_scale``) is the arithmetic below, a model of the instruction established against
a B200 (``tests/test_ue8m0_gpu.py`` compares the kernel with it on every output), vectorised in binary64 where every
intermediate is exact:

    one step, one output element, 32 positions:
        p_k  = a_k * b_k * 2^(ea + eb)                             exact
        E    = max(floor_log2 |D| if D != 0,
                   max over p_k != 0 of max(floor_log2 |a_k|, -6) + max(floor_log2 |b_k|, -6) + ea + eb);  0 if empty
        T(x) = x truncated toward zero to a multiple of 2^(E - 25)
        D    <- RZ32(T(D) + sum_k T(p_k))                          RZ32: truncation toward zero to binary32

Runs on any device (use the GPU's ordinary cores for full outputs).
"""
import torch


def _e4m3_table():
    values = []
    for code in range(128):
        exponent, mantissa = code >> 3, code & 7
        values.append(mantissa * 2.0 ** -9 if exponent == 0 else (8 + mantissa) * 2.0 ** (exponent - 10))
    return values                                  # code 0x7f (NaN) is never produced by a saturating quantizer


_POSITIVE = torch.tensor(_e4m3_table()[:127], dtype=torch.float64)       # 0x00 .. 0x7e ascending, 0x7e = 448


def e4m3_values(codes):
    """Signed binary64 values of E4M3 codes (uint8 view)."""
    c = codes.contiguous().view(torch.uint8).long()
    if bool(((c & 0x7f) == 0x7f).any()):
        raise ValueError("NaN code")
    magnitude = _POSITIVE.to(codes.device)[c & 0x7f]
    return torch.where(c >= 128, -magnitude, magnitude)


def e4m3_floor_log2(codes):
    """max(floor_log2 |value|, -6) of E4M3 codes; -inf for zero."""
    c = codes.contiguous().view(torch.uint8).long() & 0x7f
    exponent = torch.clamp((c >> 3) - 7, min=-6).double()
    return torch.where(c == 0, torch.full_like(exponent, float("-inf")), exponent)


def rn_e4m3(q):
    """binary64 -> E4M3 code (uint8), round to nearest, ties to the even code, saturating at +-448."""
    grid = _POSITIVE.to(q.device)
    mag = q.abs().clamp(max=448.0)
    hi = torch.searchsorted(grid, mag).clamp(max=126)                   # first grid value >= mag
    lo = (hi - 1).clamp(min=0)
    d_hi, d_lo = grid[hi] - mag, mag - grid[lo]
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0))
    code = torch.where(pick_hi, hi, lo)
    return (code | ((q < 0) | ((q == 0) & torch.signbit(q))).long() * 128).to(torch.uint8)


def _rn32(x):
    return x.float().double()


def _floor_log2(x):
    """floor(log2 |x|) of nonzero normal binary64 values (int64), from the exponent field."""
    return ((x.contiguous().view(torch.int64) >> 52) & 0x7ff) - 1023


def _pow2(e):
    """2^e as binary64 for int64 e in the normal range, from the exponent field (exact)."""
    return ((e + 1023) << 52).view(torch.float64)


def _scale(x, e):
    """x * 2^e (exact unless the result leaves the normal range)."""
    return x * _pow2(e.long().expand(x.shape).contiguous())


def _ceil_pow2_exponent(raw):
    """e with 2^e the smallest power of two >= raw (binary64 holding positive binary32 values)."""
    fraction = raw.contiguous().view(torch.int64) & ((1 << 52) - 1)
    return _floor_log2(raw) + (fraction != 0).long()


def quantize(x):
    """BF16 [M, K] -> (codes uint8 [M, K], exponents int32 [M, K / 128])."""
    m, k = x.shape
    v = x.double().view(m, k // 128, 128)
    amax = v.abs().amax(-1).clamp(min=float(torch.tensor(1e-4, dtype=torch.float32)))
    raw = _rn32(amax * float(torch.tensor(1.0 / 448.0, dtype=torch.float32)))
    e = _ceil_pow2_exponent(raw)
    codes = rn_e4m3(_scale(v, -e.unsqueeze(-1)))
    return codes.view(m, k), e.int()


def requantize(w, s):
    """Checkpoint codes [N, K] and FP32 block multipliers -> (codes uint8 [N, K], exponents int32 [N/128, K/128])."""
    n, k = w.shape
    d = _rn32(e4m3_values(w).view(n // 128, 128, k // 128, 128) * s.double().view(n // 128, 1, k // 128, 1))
    amax = d.abs().amax(dim=(1, 3), keepdim=True).clamp(min=float(torch.tensor(1e-4, dtype=torch.float32)))
    e = _ceil_pow2_exponent(_rn32(amax / 448.0))
    codes = rn_e4m3(_scale(d, -e))
    return codes.view(n, k), e.view(n // 128, k // 128).int()


def _rz32(x):
    """binary64 (exactly representable sums) -> binary32 truncated toward zero, returned as binary64."""
    f = x.float()
    over = f.double().abs() > x.abs()
    # one binary32 step toward zero: the magnitude's bit pattern minus one
    f = torch.where(over, (f.contiguous().view(torch.int32) - 1).view(torch.float32), f)
    if not bool(torch.isfinite(f).all()):
        raise ValueError("chain left the binary32 range")
    return f.double()


def tc05_step(d, a, b, se):
    """One block-scaled step. d [M, N] binary64 (binary32 values); a [M, 32], b [N, 32] codes; se [M, N] int64, the
    sum of the two scale exponents of the step's 128-group."""
    va, vb = e4m3_values(a), e4m3_values(b)
    fa, fb = e4m3_floor_log2(a), e4m3_floor_log2(b)
    products = va[:, None, :] * vb[None, :, :]                          # exact: 8 significant bits
    e_products = (fa[:, None, :] + fb[None, :, :]).amax(-1) + se.double()   # -inf when every product is zero
    e_d = torch.where(d == 0, torch.full_like(d, float("-inf")), _floor_log2(torch.where(d == 0, 1.0, d)).double())
    e = torch.maximum(e_products, e_d)
    e = torch.where(torch.isinf(e), torch.zeros_like(e), e).long()
    shift = 25 - e                                                      # terms in units of 2^(E - 25)
    total = torch.trunc(_scale(d, shift)) + torch.trunc(_scale(products, (shift + se)[:, :, None])).sum(-1)
    if bool((total.abs() >= 2.0 ** 52).any()):
        raise ValueError("step sum is not exact in binary64")
    return _rz32(_scale(total, -shift))


def segment(a, ea, b, eb):
    """The chain of one segment: a [M, S] codes, ea [M, S / 128]; b [N, S] codes, eb [N / 128, S / 128] -> FP32."""
    m, length = a.shape
    n = b.shape[0]
    d = torch.zeros((m, n), dtype=torch.float64, device=a.device)
    eb_rows = eb.repeat_interleave(128, dim=0)                          # [N, S / 128]
    for step in range(length // 32):
        g = step // 4
        se = ea[:, g].long()[:, None] + eb_rows[:, g].long()[None, :]
        d = tc05_step(d, a[:, step * 32:(step + 1) * 32], b[:, step * 32:(step + 1) * 32], se)
    return d.float()


def project_codes(a, ea, b, eb, segments, *, row_chunk=None):
    """All segments of this K range and their adjacent-pair FP32 tree: FP32 [M, N]."""
    m, k = a.shape
    length = k // segments
    if k % (segments * 128) or segments & (segments - 1):
        raise ValueError("a power-of-two number of segments of whole 128-groups")
    if row_chunk is None:
        row_chunk = max(1, (1 << 25) // (32 * b.shape[0]))
    outs = []
    for r0 in range(0, m, row_chunk):
        parts = [segment(a[r0:r0 + row_chunk, s * length:(s + 1) * length],
                         ea[r0:r0 + row_chunk, s * length // 128:(s + 1) * length // 128],
                         b[:, s * length:(s + 1) * length], eb[:, s * length // 128:(s + 1) * length // 128])
                 for s in range(segments)]
        while len(parts) > 1:
            parts = [parts[i] + parts[i + 1] for i in range(0, len(parts), 2)]
        outs.append(parts[0])
    return torch.cat(outs)


def project(x, w, s, segments):
    """BF16 rows x checkpoint weight (codes, FP32 block multipliers): the complete FP32 projection."""
    a, ea = quantize(x)
    b, eb = requantize(w, s)
    return project_codes(a, ea, b, eb, segments)
