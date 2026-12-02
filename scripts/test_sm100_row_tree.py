"""Host admission for the on-chip producer's explicit destination and for the declared local leaf counts."""

import pytest
import torch

from isoexec.ops.collectives.pik.plan import ReductionPlan
from isoexec.ops.mm.deepgemm_sm100 import segtree
from isoexec.ops.mm.mm_sm100 import segments


@pytest.mark.parametrize("degree", [1, 2, 4, 8])
def test_declared_root_destination(degree):
    k = 12288
    groups = segments.schedule(k, 8, segments.Region(4096, 128)).G
    plan = ReductionPlan(8 * groups, torch.float32)
    local = plan.leaves_per_rank(degree)
    local_k = k // degree
    dtype = torch.bfloat16 if degree == 1 else torch.float32
    assert segtree.serves(4096, local_k, local)
    assert local_k == local * plan.leaf_k(k) and plan.leaf_k(k) == 1536
    x = torch.empty(0, local_k, dtype=torch.bfloat16)
    w = torch.empty(16, local_k, dtype=torch.bfloat16)
    out = torch.empty(0, 16, dtype=dtype)
    assert segtree.leaf_linear(x, w, local, out_dtype=dtype, out=out) is out
    with pytest.raises(ValueError, match="destination"):
        segtree.leaf_linear(x, w, local, out_dtype=dtype, out=torch.empty(0, 8, dtype=dtype))
    incompatible = torch.float32 if dtype == torch.bfloat16 else torch.bfloat16
    with pytest.raises(ValueError, match="destination"):
        segtree.leaf_linear(x, w, local, out_dtype=dtype, out=torch.empty(0, 16, dtype=incompatible))

def test_prebuilt_sweep_preserves_mutable_weight_dependency(monkeypatch):
    from isoexec.ops.mm.deepgemm_sm100 import jit_warm

    signature = {}
    monkeypatch.setattr(jit_warm, "note", lambda kind, **fields: signature.update(kind=kind, **fields))
    w = torch.empty(16, 128, dtype=torch.bfloat16)
    empty = torch.empty(0, 128, dtype=torch.bfloat16)
    segtree.leaf_linear(empty, w, 2, out_dtype=torch.float32, mutable_weight=True)
    assert signature["mutable_weight"] is True
    calls = []
    def launch(x, weight, leaves, *, out_dtype, mutable_weight):
        calls.append((x.shape, weight.shape, leaves, out_dtype, mutable_weight))
    monkeypatch.setattr(segtree, "leaf_linear", launch)
    jit_warm._call(signature, 7, {}, "cpu")
    assert calls[-1] == ((7, 128), (16, 128), 2, torch.float32, True)
    signature.pop("mutable_weight")
    jit_warm._call(signature, 37, {}, "cpu")
    assert calls[-1] == ((37, 128), (16, 128), 2, torch.float32, False)
