"""``mla_sm90_plan(host_lens=...)`` never yields a forward that returns only the rows that fit.

``host_lens`` (the caller's host copies of the lengths, so planning needs no device-to-host copy) sizes the plan;
the plan kernel reads the device lengths. They were checked by shape only, so understated lengths overflowed the
plan (counts[3] = 1) and the forward still returned normally with the unplanned rows holding whatever ``out`` held.
Now any disagreement with the device lengths is flagged on device, and a guarded plan's forward
poisons its whole output with NaN on that flag (no synchronization). Correct ``host_lens`` give the bits of the
device-planned forward.
"""

import math

import pytest
import torch

from isoexec.ops.attention.mla_sm90.tests._harness import cuda_ok

pytestmark = pytest.mark.skipif(not cuda_ok(), reason="requires an SM90 (H100) device")


def _setup(T, H=16):
    try:
        from isoexec.ops.attention.mla_sm90 import fwd

        fwd.extension()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"mla_sm90 forward kernels not importable: {exc}")
    g = torch.Generator().manual_seed(7)
    q = torch.randn(T, H, 576, generator=g).to("cuda", torch.bfloat16)
    kv = torch.randn(1, 64, 1, 576, generator=g).to("cuda", torch.bfloat16)
    return fwd, q, kv, torch.tensor([[0]], dtype=torch.int32, device="cuda")


def _run(fwd, q, kv, bt, cu, seq, plan):
    T, H = q.shape[:2]
    out = (torch.full((T, H, 512), 100.0, device="cuda", dtype=torch.bfloat16),
           torch.full((T, H), 100.0, device="cuda"))
    return fwd.mla_sm90_fwd(q, kv, bt, cu, seq, 0.04, fwd.segment_span(), T, plan=plan, out=out)


@pytest.mark.parametrize("q_dev,k_dev,q_host,k_host", [
    (9, 9, 4, 9),   # understated query length -> plan overflow
    (9, 4, 9, 9),   # overstated key length: rows without keys are not pre-filled (may_empty from the host)
    (9, 9, 9, 8),   # any other disagreement
])
def test_inconsistent_host_lens_never_return_partial_rows(q_dev, k_dev, q_host, k_host):
    fwd, q, kv, bt = _setup(q_dev)
    cu = torch.tensor([0, q_dev], dtype=torch.int32, device="cuda")
    seq = torch.tensor([k_dev], dtype=torch.int32, device="cuda")
    plan = fwd.mla_sm90_plan(cu, seq, fwd.segment_span(), q.shape[1], q_dev, host_lens=([q_host], [k_host]))
    o, lse = _run(fwd, q, kv, bt, cu, seq, plan)
    assert plan.counts[3].item() != 0
    assert torch.isnan(o).all() and torch.isnan(lse).all(), "a flagged plan returned (partial) finite rows"
    with pytest.raises(RuntimeError, match="overflow"):
        plan.check()


@pytest.mark.parametrize("q_len,k_len", [(9, 9), (9, 4), (1, 300), (64, 700)])
def test_consistent_host_lens_give_the_device_planned_bits(q_len, k_len):
    fwd, q, kv, bt = _setup(q_len)
    kv = kv.expand(math.ceil(k_len / 64), -1, -1, -1).contiguous()
    bt = torch.arange(kv.shape[0], dtype=torch.int32, device="cuda")[None]
    cu = torch.tensor([0, q_len], dtype=torch.int32, device="cuda")
    seq = torch.tensor([k_len], dtype=torch.int32, device="cuda")
    plan = fwd.mla_sm90_plan(cu, seq, fwd.segment_span(), q.shape[1], q_len, host_lens=([q_len], [k_len]))
    o, lse = _run(fwd, q, kv, bt, cu, seq, plan)
    ref_o, ref_lse = _run(fwd, q, kv, bt, cu, seq, None)
    assert plan.counts[3].item() == 0
    assert torch.equal(o, ref_o) and torch.equal(lse, ref_lse)
