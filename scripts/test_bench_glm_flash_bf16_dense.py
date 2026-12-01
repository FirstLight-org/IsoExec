"""Host checks of checkpoint slices, sequence ownership and independent dense validation."""

from types import SimpleNamespace

import pytest
import torch
from bench_glm_flash_bf16_dense import reference


@pytest.mark.parametrize("n", [4, 36, 124, 132])
def test_oracle_distributes_rows_and_uses_full_published_ffn(n):
    geom = SimpleNamespace(hidden=12, intermediate_size=20, rms_norm_eps=1e-6, swiglu_limit=10.0)
    gen = torch.Generator().manual_seed(17)
    weights = tuple(torch.randn(shape, generator=gen).bfloat16() for shape in ((20, 12), (20, 12), (12, 20), (12,)))
    whole_x, whole_dy, whole_grad = reference(12347, n, geom, weights, 0, 1, False, True, "cpu")
    assert len(whole_grad) == 6
    xs, dys = [], []
    for r in range(4):
        x, dy, grad = reference(12347, n, geom, weights, r, 4, True, True, "cpu")
        xs.append(x.detach())
        dys.append(dy)
        # The norm weight is replicated. The independently materialized target is its global gradient.
        rows = slice(r * (n // 4), (r + 1) * (n // 4))
        cols = slice(r * 5, (r + 1) * 5)
        expected = (
            whole_grad[0][rows],
            whole_grad[1][rows],
            whole_grad[2][cols],
            whole_grad[3][cols],
            whole_grad[4][:, cols],
            whole_grad[5],
        )
        assert all(torch.equal(g, ref) for g, ref in zip(grad, expected, strict=True))
        assert all(torch.isfinite(v).all() for v in grad)
    assert torch.equal(torch.cat(xs), whole_x)
    assert torch.equal(torch.cat(dys), whole_dy)


def test_held_out_seed_changes_inputs_without_changing_geometry():
    geom = SimpleNamespace(hidden=8, intermediate_size=16, rms_norm_eps=1e-6, swiglu_limit=10.0)
    g = torch.Generator().manual_seed(143)
    weights = [torch.randn(shape, generator=g).bfloat16() for shape in ((16, 8), (16, 8), (8, 16), (8,))]
    a, _, first = reference(17, 37, geom, weights, 0, 1, False, False, "cpu")
    b, _, second = reference(11887, 37, geom, weights, 0, 1, False, False, "cpu")
    assert a.shape == b.shape
    assert (a != b).any() and (first[0] != second[0]).any()
