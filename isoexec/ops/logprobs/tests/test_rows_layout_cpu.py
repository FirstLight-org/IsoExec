"""``_rows`` (both architectures) hands the kernels unit column stride for ONE row too.

The kernels address a row as ``x + row * stride(0) + column``. The host normalization used to test the column
stride only when ``rows > 1``, so a one-row view with ``stride(1) != 1`` was read as if it were contiguous and
silently scored the wrong columns (GPU side: logprobs_sm90/tests/test_row_layout_gpu.py). ``_rows``
reads only shapes, strides and the base address, so its decision is checked here without a device.
"""

from __future__ import annotations

import importlib

import pytest
import torch

ARCHS = ("logprobs_sm90", "logprobs_sm100")


def _ops(arch):
    return importlib.import_module(f"isoexec.ops.logprobs.{arch}.ops")


def _kernel_addressable(x: torch.Tensor) -> bool:
    return (x.dim() == 2 and (x.shape[1] <= 1 or x.stride(1) == 1) and x.data_ptr() % 16 == 0
            and (x.shape[0] <= 1 or (x.stride(0) * x.element_size()) % 16 == 0))


def _aligned(*shape, dtype=torch.float32):
    """A contiguous tensor on a 16-byte boundary (a CPU allocation is 64-byte aligned)."""
    t = torch.arange(int(torch.tensor(shape).prod()), dtype=dtype).reshape(shape)
    assert t.data_ptr() % 16 == 0
    return t


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_one_row_with_a_column_stride_is_copied(arch, dtype):
    rows = _ops(arch)._rows
    flat = _aligned(128, dtype=dtype)
    view = flat[::2].view(1, 64)  # one row, column stride 2
    assert view.shape == (1, 64) and view.stride(1) == 2 and view.data_ptr() % 16 == 0
    got = rows(view)
    assert _kernel_addressable(got) and torch.equal(got, view)
    assert got.data_ptr() != view.data_ptr()
    wide = _aligned(1, 128, dtype=dtype)
    got = rows(wide[:, ::2])
    assert _kernel_addressable(got) and torch.equal(got, wide[:, ::2])
    got = rows(_aligned(4, 128, dtype=dtype)[2, ::2])  # a 1-D strided row
    assert _kernel_addressable(got) and got.shape == (1, 64)


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_every_layout_comes_back_kernel_addressable_with_the_same_values(arch, dtype):
    rows = _ops(arch)._rows
    base = _aligned(6, 200, dtype=dtype)
    views = {
        "contiguous": _aligned(3, 64, dtype=dtype),
        "one row": _aligned(1, 64, dtype=dtype),
        "column stride 2": base[:, :128:2],
        "one row, column stride 3": base[1:2, :192:3],
        "column offset": base[:, 1:65],
        "one row, column offset": base[:1, 3:67],
        "odd row stride": _aligned(3, 67, dtype=dtype)[:, :64],
        "row stride 2": base[::2, :64],
        "3-D": _aligned(2, 3, 64, dtype=dtype),
        "expanded row": _aligned(1, 64, dtype=dtype).expand(4, 64),
    }
    for name, v in views.items():
        got = rows(v)
        assert _kernel_addressable(got), name
        assert torch.equal(got, v.reshape(-1, v.shape[-1])), name
    # no copy when the kernels can already address the rows
    for name in ("contiguous", "one row", "3-D", "expanded row"):
        assert rows(views[name]).data_ptr() == views[name].data_ptr(), name
