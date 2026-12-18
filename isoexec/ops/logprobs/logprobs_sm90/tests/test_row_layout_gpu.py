"""The layout of ``logits`` never changes a logprob: every entry point gives, for any view, the bits it gives for
the same values in a fresh contiguous tensor.

The kernels address a row as ``x + row * stride(0) + column`` with 16-byte loads, so the host must hand them unit
column stride and 16-byte-aligned rows. Two holes:

- a ONE-row view with ``stride(1) != 1`` (``logits[:, ::2]`` of one row, ``flat[::2].view(1, V)``) skipped the
  column-stride test, which was only applied to ``rows > 1``, and was read as if contiguous: every entry point
  silently scored the wrong columns (``arange(128.)[::2]``: token 63 -> -0.4587 instead of -0.1454), and the
  trainer's gradient went to the wrong columns too;
- the engine's full-row fast path did not test the ROW stride, so aligned rows a non-16-byte stride apart
  (``wide[:, :V]``) reached the 16-byte loads and faulted.

Runs in a child process: the second hole is a device-side fault, which would poison this process's CUDA context.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.logprobs.logprobs_sm90 import ops as O

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires H100/SM90"
)
DEV = "cuda"


def _views(x: torch.Tensor) -> dict:
    """``name -> view`` holding exactly ``x``'s values ([rows, V]) in a layout the kernels cannot address."""
    rows, V = x.shape
    out = {}
    wide = torch.full((rows, 2 * V), -77.0, dtype=x.dtype, device=x.device)
    wide[:, ::2] = x
    out["column stride 2"] = wide[:, ::2]
    if rows == 1:
        flat = torch.full((2 * V,), -77.0, dtype=x.dtype, device=x.device)
        flat[::2] = x[0]
        out["flat[::2].view(1, V)"] = flat[::2].view(1, V)  # one row, column stride 2
    for off in (1, 3):  # a contiguous view on an element offset: base not 16-byte aligned
        buf = torch.full((rows * V + off,), -77.0, dtype=x.dtype, device=x.device)
        buf[off:] = x.reshape(-1)
        out[f"offset {off}"] = buf[off:].view(rows, V)
    pad = torch.full((rows, V + 3), -77.0, dtype=x.dtype, device=x.device)  # aligned base, odd row stride
    pad[:, :V] = x
    out["row stride V + 3"] = pad[:, :V]
    tail = torch.full((rows, V + 3), -77.0, dtype=x.dtype, device=x.device)
    tail[:, 3:] = x
    out["column offset 3, row stride V + 3"] = tail[:, 3:]
    for name, v in out.items():
        assert v.shape == x.shape and torch.equal(v, x), name
    assert out["column stride 2"].stride(1) == 2 and out["row stride V + 3"].data_ptr() % 16 == 0
    return out


def _entry_points(x: torch.Tensor, seed: int) -> dict:
    """Every public entry point's outputs on ``x`` (bit-comparable tensors)."""
    rows, V = x.shape
    g = torch.Generator(device=DEV).manual_seed(seed)
    ids = torch.randint(0, V, (rows, 5), device=DEV, generator=g)
    ids[0, 0], ids[0, 1] = V - 1, V // 2
    target = ids[:, 0].clone()
    temp = torch.tensor(0.7, device=DEV)
    out = {
        "full": O.full_logprobs(x),
        "full temperature tensor": O.full_logprobs(x, temperature=temp),
        "full temperature float": O.full_logprobs(x, temperature=0.7),
        "full out=": O.full_logprobs(x, out=torch.empty(rows, V, device=DEV)),
        "full sharded world 1": O.full_logprobs_sharded(x, group=None),
        "token int64": O.token_logprobs(x, ids),
        "token int32": O.token_logprobs(x, ids.to(torch.int32)),
        "token temperature": O.token_logprobs(x, ids, temperature=0.7),
    }
    m, s, a = O.leaf_states(x, entropy=True)
    out.update({"leaf M": m, "leaf S": s, "leaf A": a})
    lp, ent = O.sampled_logprobs_entropy(x, target)
    out.update({"sampled+entropy lp": lp, "sampled+entropy ent": ent})
    # the trainer's entry: forward and the gradient with respect to the view itself (a leaf in x's layout)
    leaf = x.detach().requires_grad_()
    assert leaf.stride() == x.stride() and leaf.data_ptr() == x.data_ptr()
    y = O.sampled_logprobs(leaf, target)
    cot = torch.randn(rows, device=DEV, generator=g)
    (dleaf,) = torch.autograd.grad(y, leaf, cot)
    out.update({"sampled": y.detach(), "sampled grad": dleaf})
    req = torch.arange(rows, device=DEV, dtype=torch.int32)
    sampled, logprob, count = O.shard_sample(
        x, group=None, req_of_row=req, req_temperature=torch.full((rows,), 0.8, device=DEV),
        req_seed=torch.arange(rows, device=DEV) + 11, row_pos=torch.arange(rows, device=DEV), nan_col=0)
    out.update({"shard token": sampled, "shard logprob": logprob, "shard rank": count})
    torch.cuda.synchronize()
    return out


def _check_all() -> int:
    n = 0
    for dtype in (torch.float32, torch.bfloat16):
        for rows, V in ((1, 64), (1, 4096), (5, 64), (3, 4096)):
            g = torch.Generator(device=DEV).manual_seed(rows * 7 + V)
            x = (torch.randn(rows, V, device=DEV, generator=g) * 4).to(dtype)
            want = _entry_points(x, rows + V)
            # the contiguous result is the recipe's: fp32 log-softmax of the row, to rounding
            ref = x.float().log_softmax(-1)
            assert torch.allclose(want["full"], ref, atol=2e-5, rtol=0), (str(dtype), rows, V)
            for name, view in _views(x).items():
                got = _entry_points(view, rows + V)
                assert got.keys() == want.keys()
                for key in want:
                    assert bitwise_equal(got[key], want[key]), (str(dtype), rows, V, name, key)
                n += 1
    # by value: one strided row of arange(128.)[::2], tokens 63 and 32
    x = torch.arange(128, dtype=torch.float32, device=DEV)[::2].view(1, 64)
    ids = torch.tensor([[63, 32]], device=DEV)
    ref = x.log_softmax(-1).gather(-1, ids)
    assert torch.allclose(ref, torch.tensor([[-0.1454, -62.1454]], device=DEV), atol=1e-4)
    for got in (O.token_logprobs(x, ids), O.full_logprobs(x).gather(-1, ids), O.sampled_logprobs(x, ids[0, :1])[:, None]):
        assert torch.allclose(got, ref[:, : got.shape[1]], atol=2e-5, rtol=0), got
    return n


if __name__ == "__main__":
    print(f"layouts checked: {_check_all()}")
    sys.exit(0)


def test_row_layout_never_changes_a_logprob():
    done = subprocess.run([sys.executable, __file__], capture_output=True, text=True)
    assert done.returncode == 0, (done.stdout[-2000:], done.stderr[-4000:])
    assert "layouts checked: 44" in done.stdout, done.stdout[-2000:]
