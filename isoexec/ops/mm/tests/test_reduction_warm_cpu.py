"""``batch_invariant_install.warm`` compiles the installed reductions' Triton kernels before the trainer's ``train`` seal
point. Triton specializes a launch on its arguments (an integer as 1, a multiple of 16 or neither; a pointer as 16-byte
aligned or not; the dtype), so the warm's operands must reach every specialization the callers' operands reach. Here
both go through the reductions' own wrappers on CPU with the kernels replaced by a recorder of Triton's
specialization of each launch."""
import pytest
import torch

pytest.importorskip("triton")
try:
    from triton._C.libtriton import native_specialize_impl
    from triton.backends.compiler import BaseBackend
except ImportError:  # pragma: no cover - a Triton without the native specializer
    pytest.skip("this Triton has no native_specialize_impl", allow_module_level=True)

from isoexec.ops.mm import batch_invariant_install as installer
from isoexec.ops.mm import batch_invariant_reductions as R

SIZES = (0, 1, 2, 3, 4, 5, 16, 17, 48)


def _recorder(keys):
    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                keys.add(tuple(native_specialize_impl(BaseBackend, a, False, True, True) for a in args)
                         + tuple(sorted(kwargs.items())))
            return launch
    return Kernel()


def _at(shape, offset, dtype):
    numel = 1
    for s in shape:
        numel *= s
    return torch.zeros(numel + offset, dtype=dtype)[offset:].view(shape)


def test_the_mean_warm_reaches_every_specialization_of_a_contiguous_input(monkeypatch):
    warmed, seen = set(), set()
    monkeypatch.setattr(R, "mean_kernel", _recorder(warmed))
    for x in installer.mean_operands("cpu"):
        R.mean_batch_invariant(x, [1])
    monkeypatch.setattr(R, "mean_kernel", _recorder(seen))
    shapes = [(a,) for a in SIZES] + [(a, b) for a in SIZES for b in SIZES]
    shapes += [(a, b, c) for a in (0, 1, 3, 16) for b in SIZES for c in SIZES]
    for shape in shapes:
        for dtype in (torch.float32, torch.bfloat16):
            for offset in (0, 1, 3):
                x = _at(shape, offset, dtype)
                for dims in [[d] for d in range(x.ndim)] + [[]] + ([[0, x.ndim - 1]] if x.ndim > 1 else []):
                    for keepdim in (False, True):
                        R.mean_batch_invariant(x, dims, keepdim)
    assert seen and seen <= warmed, sorted(seen - warmed)[:5]


def test_the_log_softmax_warm_reaches_every_specialization(monkeypatch):
    warmed, seen = set(), set()
    monkeypatch.setattr(R, "_log_softmax_kernel", _recorder(warmed))
    for x in installer.log_softmax_operands("cpu"):
        R._log_softmax_batch_invariant(x, -1, False)
    monkeypatch.setattr(R, "_log_softmax_kernel", _recorder(seen))
    shapes = [(n,) for n in SIZES] + [(r, n) for r in (0, 1, 2, 5) for n in SIZES] + [(2, 3, n) for n in SIZES]
    for shape in shapes:
        for dtype in (torch.float32, torch.bfloat16):
            for offset in (0, 1, 3):
                x = _at(shape, offset, dtype)
                for y, half in ((x, False), (x.transpose(0, -1) if x.ndim > 1 else x, dtype == torch.bfloat16)):
                    if y.shape[-1] == 0:      # reshape(-1, 0) refuses an empty last dim before any launch
                        with pytest.raises(RuntimeError):
                            R._log_softmax_batch_invariant(y, -1, half)
                    else:
                        R._log_softmax_batch_invariant(y, -1, half)
    for n in SIZES[1:]:              # an empty input is contiguous whatever its strides: it keeps its row stride
        for stride in SIZES[1:]:
            for dtype in (torch.float32, torch.bfloat16):
                R._log_softmax_batch_invariant(torch.empty_strided((0, n), (stride, 1), dtype=dtype), -1, False)
                R._log_softmax_batch_invariant(torch.empty_strided((n, 0), (1, stride), dtype=dtype).t(), -1, False)
    assert seen and seen <= warmed, sorted(seen - warmed)[:5]


def test_warm_runs_only_once_the_reductions_are_installed(monkeypatch):
    monkeypatch.setattr(installer, "_library", None)
    monkeypatch.setattr(installer, "_WARMED", False)
    assert installer.warm() == 0
