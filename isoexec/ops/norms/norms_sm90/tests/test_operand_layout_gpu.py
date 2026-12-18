"""An operand's address or strides never change a norm's forward or backward bits, nor fault a kernel.

Two host-side defects, both present before the kernels' vector loads were touched:

- the gated norm's gate ``z`` was "copied" with ``contiguous()``, which returns a contiguous view on an odd
  element offset (``buf[1:].view(T, hv, N)``) unchanged; the kernel's 32-bit loads then faulted
  (``CUDA_ERROR_MISALIGNED_ADDRESS``). The copy is now a fresh allocation;
- the autograd backward handed the kernels the RAW saved weight while the forward had read its normalized
  (contiguous, 16-byte aligned) copy: a strided weight (``w[::2]``) gave the forward's ``y`` but a ``dx`` computed
  from the wrong elements, and a contiguous weight on an odd offset faulted the backward's 128-bit loads.
  Backward now reads the same normalized weight as forward.

Every layout must give the bits of the same values in fresh tensors: outputs and every gradient, for RMSNorm,
both add + RMSNorm entries and the gated out-norm. Each case runs in a child process, because a regression
here is a device-side fault that would poison this process's CUDA context.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.norms.norms_sm90 import ops as O
from isoexec.ops.norms.norms_sm90._extension import extension

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires H100/SM90"
)
EPS = 1e-6
RMS_WIDTHS = (128, 512, 2048, 5120)  # 16 / 64 / 128 / 128 forward lanes; 16 / 32 / 128 / 128 backward lanes
GATED_WIDTHS = (128, 384, 512)


def _offset_view(t: torch.Tensor, elements: int) -> torch.Tensor:
    """The same values as a contiguous view ``elements`` elements into a fresh buffer."""
    buf = torch.empty(t.numel() + elements, dtype=t.dtype, device=t.device)
    buf[elements:].copy_(t.reshape(-1))
    v = buf[elements:].view(t.shape)
    assert v.is_contiguous() and v.data_ptr() == buf.data_ptr() + elements * t.element_size()
    return v


def _strided_view(t: torch.Tensor) -> torch.Tensor:
    """The same values with a stride of 2 along the last dimension (not contiguous)."""
    buf = torch.zeros(t.shape[:-1] + (2 * t.shape[-1],), dtype=t.dtype, device=t.device)
    buf[..., ::2] = t
    return buf[..., ::2]


def _randn(g, *shape, scale=1.0, dtype=torch.bfloat16):
    return (torch.randn(*shape, device="cuda", generator=g) * scale).to(dtype)


def _grads(outs, leaves, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    cot = [_randn(g, *o.shape) for o in outs]
    got = torch.autograd.grad(outs, leaves, cot)
    torch.cuda.synchronize()
    return tuple(o.detach() for o in outs) + tuple(got)


def _rms(x, w, zc):
    with torch.no_grad():
        engine = O.rms_norm(x, w, EPS, zc)
    xl, wl = x.detach().requires_grad_(), w.detach().requires_grad_()
    y = O.rms_norm(xl, wl, EPS, zc)
    assert bitwise_equal(y.detach(), engine)
    return _grads([y], [xl, wl], 1)


def _add_rms(x, r, w, zc, fused):
    fn = O.add_rms_norm_fused if fused else O.add_rms_norm
    with torch.no_grad():
        ey, eh = fn(x, r, w, EPS, zc)
    xl, rl, wl = x.detach().requires_grad_(), r.detach().requires_grad_(), w.detach().requires_grad_()
    y, h = fn(xl, rl, wl, EPS, zc)
    assert bitwise_equal(y.detach(), ey) and bitwise_equal(h.detach(), eh)
    return _grads([y, h], [xl, rl, wl], 2)


def _gated(x, z, w, zc):
    with torch.no_grad():
        engine = O.gated_rms_norm(x, z, w, EPS, zc)
    if w is None:
        # The weightless form has no autograd entry (C++ autograd takes no undefined input); its backward is
        # reached through the raw kernels, as tests/test_sm90.py does.
        e = extension()
        y, rstd = e.raw_gated_fwd(x, z, None, EPS, zc)
        assert bitwise_equal(y, engine)
        dy = _randn(torch.Generator(device="cuda").manual_seed(3), *y.shape)
        dx, dz, dw = e.raw_gated_bwd(dy, x, z, rstd, None, zc, 0)
        torch.cuda.synchronize()
        assert dw is None
        return y, dx, dz
    leaves = [x.detach().requires_grad_(), z.detach().requires_grad_(), w.detach().requires_grad_()]
    y = O.gated_rms_norm(*leaves, EPS, zc)
    assert bitwise_equal(y.detach(), engine)
    return _grads([y], leaves, 3)


def _same(got, want, where):
    assert len(got) == len(want)
    for i, (a, b) in enumerate(zip(got, want)):
        assert bitwise_equal(a, b), (where, i)


def _weight_layouts(w):
    """A weight off the loads' alignment: strided (``w[::2]``), odd offsets, a [1, N] view."""
    out = {"stride 2": _strided_view(w), "+1el": _offset_view(w, 1), "+3el": _offset_view(w, 3),
           "[1, N]": w.clone().view(1, -1)}
    assert not out["stride 2"].is_contiguous() and out["+1el"].data_ptr() % 16 == w.element_size()
    return out


def case_rms_weight() -> int:
    n_cases = 0
    for n in RMS_WIDTHS:
        for wdtype in (torch.bfloat16, torch.float32):
            for m, zc in ((1, False), (37, True)):
                g = torch.Generator(device="cuda").manual_seed(n + m)
                x, r = _randn(g, m, n, scale=3), _randn(g, m, n, scale=4)
                w = _randn(g, n, scale=0.2, dtype=wdtype)
                want = _rms(x, w, zc), _add_rms(x, r, w, zc, False), _add_rms(x, r, w, zc, True)
                for name, wl in _weight_layouts(w).items():
                    where = (n, str(wdtype), m, name)
                    got = _rms(x, wl, zc)
                    assert got[-1].shape == wl.shape, where  # dw in the weight's own shape
                    _same([t.reshape(-1) for t in got], [t.reshape(-1) for t in want[0]], where + ("rms",))
                    for fused in (False, True):
                        got = _add_rms(x, r, wl, zc, fused)
                        assert got[-1].shape == wl.shape, where
                        _same([t.reshape(-1) for t in got], [t.reshape(-1) for t in want[1 + fused]],
                              where + ("add_rms", fused))
                    n_cases += 1
    return n_cases


def case_rms_rows() -> int:
    """x / residual rows off 16-byte alignment (contiguous on an odd offset, strided columns)."""
    n_cases = 0
    for n in RMS_WIDTHS:
        for m in (1, 37):
            g = torch.Generator(device="cuda").manual_seed(2 * n + m)
            x, r, w = _randn(g, m, n, scale=3), _randn(g, m, n, scale=4), _randn(g, n, scale=0.2)
            want = _rms(x, w, True), _add_rms(x, r, w, True, False), _add_rms(x, r, w, True, True)
            for name, (xl, rl) in {"x+1el": (_offset_view(x, 1), r), "r+3el": (x, _offset_view(r, 3)),
                                   "x,r stride 2": (_strided_view(x), _strided_view(r))}.items():
                _same(_rms(xl, w, True), want[0], (n, m, name, "rms"))
                _same(_add_rms(xl, rl, w, True, False), want[1], (n, m, name, "add_rms"))
                _same(_add_rms(xl, rl, w, True, True), want[2], (n, m, name, "add_rms_fused"))
                n_cases += 1
    return n_cases


def case_gated() -> int:
    n_cases = 0
    for n in GATED_WIDTHS:
        for t, hv in ((1, 4), (33, 3)):
            for wdtype in (torch.bfloat16, torch.float32, None):
                g = torch.Generator(device="cuda").manual_seed(n + t)
                x, z = _randn(g, t, hv, n, scale=3), _randn(g, t, hv, n, scale=4)
                w = None if wdtype is None else _randn(g, n, scale=0.2, dtype=wdtype)
                want = _gated(x, z, w, True)
                layouts = {
                    # a contiguous gate one bf16 element (2 bytes) into its buffer
                    "z+1el": (x, _offset_view(z, 1), w),
                    "z+2el": (x, _offset_view(z, 2), w),  # 4-byte aligned, short of 16: the 32-bit-load kernel
                    "z+3el": (x, _offset_view(z, 3), w),
                    "z stride 2": (x, _strided_view(z), w),
                    "x+1el": (_offset_view(x, 1), z, w),
                    "x+1el,z+1el": (_offset_view(x, 1), _offset_view(z, 1), w),
                }
                if w is not None:
                    layouts.update({"w " + k: (x, z, v) for k, v in _weight_layouts(w).items()})
                assert layouts["z+1el"][1].is_contiguous() and layouts["z+1el"][1].data_ptr() % 4 == 2
                for name, (xl, zl, wl) in layouts.items():
                    got = _gated(xl, zl, wl, True)
                    if wl is not None:
                        assert got[-1].shape == wl.shape, (n, t, hv, name)
                    _same([v.reshape(-1) for v in got], [v.reshape(-1) for v in want], (n, t, hv, str(wdtype), name))
                    n_cases += 1
    return n_cases


CASES = {"rms_weight": (case_rms_weight, 64), "rms_rows": (case_rms_rows, 24), "gated": (case_gated, 156)}

if __name__ == "__main__":
    print(f"layouts checked: {CASES[sys.argv[1]][0]()}")
    sys.exit(0)


@pytest.mark.parametrize("case", sorted(CASES))
def test_operand_layout_never_changes_the_bits(case):
    done = subprocess.run([sys.executable, __file__, case], capture_output=True, text=True)
    assert done.returncode == 0, (done.stdout[-2000:], done.stderr[-4000:])
    assert f"layouts checked: {CASES[case][1]}" in done.stdout, done.stdout[-2000:]
