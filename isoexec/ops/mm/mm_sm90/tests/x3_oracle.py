"""Independent oracle of the x3 router program: exact 3-way bf16 split (rz) of both FP32 operands, 9 tensor-core
K16 steps a block in X3_ORDER, 8 interleaved lanes of 64-term units, adjacent add.rn.f32 tree.

The K16 step follows the documented Hopper accumulation (alloy/ptx/hopper_mma.py, probes90): products exact; the
alignment exponent of a term is its nominal exponent (operand exponent fields summed; the accumulator's own field);
every term truncated toward zero to a multiple of 2^(emax - 25); the exact sum converted to binary32 toward zero;
an exact zero is +0. Finite operands only (NaN/Inf are not modelled here).

Validated against the Alloy Hopper model (project-x alloy.ptx.hopper_mma.step, itself fit to H100 on 5.48M words):
0 mismatches on 300 random single steps (fresh and accumulating), split exactness confirmed."""
import torch

ORDER = ((2, 2), (2, 1), (1, 2), (2, 0), (1, 1), (0, 2), (1, 0), (0, 1), (0, 0))
LANES, UNIT = 8, 64


def split3(x):
    """x (float32) -> (h, m, l) bf16 bit patterns as int32, h = rz(x), m = rz(x - h), l = rz(x - h - m)."""
    def rz(v):
        return (v.view(torch.int32) >> 16) & 0xFFFF

    def up(b):
        return (b << 16).view(torch.float32)
    h = rz(x)
    r = x - up(h)
    m = rz(r)
    l = rz(r - up(m))
    return h, m, l


def _fields16(b):
    """bf16 bits (int64) -> (signed integer significand, exponent of its unit, nominal exponent)."""
    e = (b >> 7) & 0xFF
    m = b & 0x7F
    sig = torch.where(e == 0, m, m | 0x80)
    sig = torch.where((b >> 15) & 1 == 1, -sig, sig)
    nom = torch.where(e == 0, torch.ones_like(e) - 127, e - 127)
    return sig, nom - 7, nom


def _fields32(f):
    b = f.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    e = (b >> 23) & 0xFF
    m = b & 0x7FFFFF
    sig = torch.where(e == 0, m, m | 0x800000)
    sig = torch.where((b >> 31) & 1 == 1, -sig, sig)
    nom = torch.where(e == 0, torch.ones_like(e) - 127, e - 127)
    return sig, nom - 23, nom


def _rz32(v):
    """float64 tensor (exact values) -> float32, rounding toward zero."""
    f = v.to(torch.float32)
    over = f.double().abs() > v.abs()
    toward = torch.nextafter(f, torch.zeros_like(f))
    return torch.where(over, toward, f)


def _pow2(e):
    """2^e as float64, built from its bits (exact; CUDA's pow is not exact for every integer exponent)."""
    return ((e.to(torch.int64) + 1023) << 52).view(torch.float64)


def step(acc, a, b, fresh):
    """acc [..] float32 (ignored when fresh); a, b [.., 16] bf16 bits (int64). Returns float32."""
    sa, ea, na = _fields16(a)
    sb, eb, nb = _fields16(b)
    pm, pe, pn = sa * sb, ea + eb, na + nb
    if not fresh:
        cm, ce, cn = _fields32(acc)
        pm = torch.cat([pm, cm[..., None]], -1)
        pe = torch.cat([pe, ce[..., None]], -1)
        pn = torch.cat([pn, cn[..., None]], -1)
    nz = pm != 0
    big = torch.full_like(pn, -(1 << 20))
    emax = torch.where(nz, pn, big).amax(-1, keepdim=True)
    q = emax - 25
    sh = pe - q
    up = sh.clamp(min=0)
    dn = (-sh).clamp(min=0, max=62)
    mag = pm.abs()
    t = torch.where(sh >= 0, mag << up, mag >> dn)
    t = torch.where(pm < 0, -t, t)
    t = torch.where(nz, t, torch.zeros_like(t))
    total = t.sum(-1)
    val = total.double() * _pow2(q[..., 0])
    return torch.where(total == 0, torch.zeros_like(val, dtype=torch.float32), _rz32(val))


def x3_mm(a, w):
    """a [M, K] float32, w [N, K] float32 (CUDA or CPU) -> [M, N] float32, the router program's bits."""
    M, K = a.shape
    N = w.shape[0]
    assert K % (LANES * UNIT) == 0
    pa = [p.to(torch.int64) for p in split3(a.float().contiguous())]
    pw = [p.to(torch.int64) for p in split3(w.float().contiguous())]
    lanes = []
    for ln in range(LANES):
        acc = None
        for u in range(ln, K // UNIT, LANES):
            for kb in range(u * UNIT, (u + 1) * UNIT, 16):
                for i, (x, y) in enumerate(ORDER):
                    A = pa[x][:, None, kb:kb + 16].expand(M, N, 16)
                    B = pw[y][None, :, kb:kb + 16].expand(M, N, 16)
                    acc = step(acc, A, B, fresh=acc is None)
        lanes.append(acc)
    while len(lanes) > 1:
        lanes = [lanes[i] + lanes[i + 1] for i in range(0, len(lanes), 2)]
    return lanes[0]
