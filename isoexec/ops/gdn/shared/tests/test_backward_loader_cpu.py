"""The CPR adapter propagates shared FLA loader admission failures."""

import pytest

from isoexec.ops.gdn.gdn_cpr_sm90 import fla_backward


def test_owned_loader_error_propagates_without_fallback_import(monkeypatch):
    import importlib

    failure = RuntimeError("FLA warmup failed")

    def load():
        raise failure

    def alternate_import(*args, **kwargs):
        raise AssertionError("the adapter must not bypass its shared loader")

    monkeypatch.setattr(fla_backward, "get_fla_chunk_backward", load)
    monkeypatch.setattr(importlib, "import_module", alternate_import)
    fla_backward.load.cache_clear()
    try:
        with pytest.raises(RuntimeError) as caught:
            fla_backward.load()
        assert caught.value is failure
    finally:
        fla_backward.load.cache_clear()


def test_exact_zero_reverse_scan_zeroes_only_rows_with_no_addend_after_them():
    """The wrapper the loader binds over the vendored backward's ``chunk_local_cumsum``: a reverse scan returns
    exactly zero where no nonzero addend is at or after the row; every other row, and every forward scan, is the
    wrapped function's result."""
    import inspect

    import torch

    from isoexec.ops.gdn.shared.gdn_fla_backward import exact_zero_reverse_scan

    calls = []

    def scan(g, chunk_size, reverse=False, scale=None, **kwargs):
        """One chunk of FLA's formula; the residue stands in for its two summation orders (small integers, like
        the 0/1 mask's counts, sum exactly in any order: no residue)."""
        calls.append((reverse, scale, kwargs.get("output_dtype")))
        running = g.cumsum(1)
        residue = 0.0 if bool((g == g.round()).all()) else 1e-7
        return running if not reverse else -running + g.sum(1, keepdim=True) + g + residue

    wrapped = exact_zero_reverse_scan(scan)
    assert inspect.unwrap(wrapped) is scan and wrapped.isoexec_exact_zero_reverse
    g = torch.tensor([[[1.5, 2.0], [0.0, -3.0], [2.5, 0.0], [0.0, 0.0], [-0.0, 4.0], [0.0, 0.0]]])
    want = scan(g, 64, reverse=True)
    calls.clear()
    got = wrapped(g, 64, reverse=True, scale=0.5, cu_seqlens=None)
    assert calls == [(True, 0.5, None), (True, None, torch.float32)]  # the scan, then the count of its 0/1 mask
    dead = torch.tensor([[[False, False], [False, False], [False, False], [True, False], [True, False], [True, True]]])
    assert torch.equal(got[~dead], want[~dead]) and bool((got[dead] == 0).all()) and bool((want[dead] != 0).all())
    calls.clear()
    assert torch.equal(wrapped(g, 64), scan(g, 64)) and calls == [(False, None, None)] * 2
    assert torch.equal(wrapped(g, 64, True), got * 0 + wrapped(g, 64, reverse=True))  # positional ``reverse``


def test_loader_binds_the_exact_zero_reverse_scan_once(monkeypatch):
    import inspect

    from isoexec.ops.gdn.shared import gdn_fla_backward as loader
    from isoexec.ops.gdn.shared.vendored_fla_bwd.ops.gated_delta_rule import chunk as vendored

    monkeypatch.setattr(vendored, "chunk_local_cumsum", vendored.chunk_local_cumsum)  # restored afterwards
    original = inspect.unwrap(vendored.chunk_local_cumsum)
    loader._install_exact_zero_reverse_scan()
    bound = vendored.chunk_local_cumsum
    loader._install_exact_zero_reverse_scan()
    assert vendored.chunk_local_cumsum is bound and bound.isoexec_exact_zero_reverse
    # the CPR cores read FLA's own kernel through the wrapper (gdn_cpr_sm90/fla_backward._reverse_kernel)
    assert inspect.unwrap(bound) is original
    assert "chunk_local_cumsum_scalar_kernel" in original.__globals__
