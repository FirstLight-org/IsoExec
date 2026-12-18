"""The SM100 engine combine binds the owner exchange through nn's owner seam: with deferred fc2 trees (EP = 1,
ETP > 1) the engine's ``moe.combine`` exposes ``SEAM_OWNER_GROUP`` (what ``nn.MoE._combine_owns_reductions`` binds),
serves the owner exchange when ``ISOEXEC_MOE_AFTER_FC2_OWNER=1`` and the reference composition otherwise, both with
the trainer's own fold. The bits of those folds are ``ops/moe/moe_sm100/tests/test_combine_seed_cpu.py``'s."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from isoexec.nn import _seams
from isoexec.nn.moe import SEAM_OWNER_GROUP
from isoexec.ops.moe import sm100
from isoexec.ops.moe.carriers import ExpertOutputs, RoutingResult
from isoexec.ops.moe.moe_sm90 import moe_pik_combine_owner as OC


def _deferred():
    return ExpertOutputs(torch.ones(2, 8), "permuted_partial",
                         RoutingResult(torch.tensor([[2, 1]]), torch.ones(1, 2), None),
                         reduce=lambda rows: rows, weight_after_fc2=True)


@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_the_sm100_engine_combine_binds_the_owner_exchange(monkeypatch, flag):
    modes = []
    monkeypatch.setattr(OC, "_engine_reference", lambda routed, shared, eager_fn: ("reference", eager_fn))
    monkeypatch.setattr(OC, "_engine_owner_dispatch",
                        lambda routed, shared, group, eager_fn: ("exchange", eager_fn))
    monkeypatch.setattr(OC, "_negotiate_owner_mode", lambda mode, group, device: modes.append(mode))
    if flag is None:
        monkeypatch.delenv("ISOEXEC_MOE_AFTER_FC2_OWNER", raising=False)
    else:
        monkeypatch.setenv("ISOEXEC_MOE_AFTER_FC2_OWNER", flag)
    # the binder's choice only: the registry of a CPU process holds the sm90 records, not this arch's
    monkeypatch.setattr(sm100, "resolution", lambda op, impl, fn, **kw: SimpleNamespace(impl=impl, fn=fn))
    engine = sm100.resolve_sm100("moe.combine", site="test.moe", routing="softmax_renorm", side="engine",
                                 weight_after_fc2=True)
    trainer = sm100.resolve_sm100("moe.combine", site="test.moe", routing="softmax_renorm", side="trainer",
                                  weight_after_fc2=True)
    assert engine.impl == trainer.impl == "sm100_after_fc2_combine_v1"
    assert trainer.fn is sm100.combine_trainable
    # production engine ETP needs the seam (nn.MoE._combine_owns_reductions)
    assert _seams.accepts_kw(engine.fn, SEAM_OWNER_GROUP)
    # deferred pieces: the owner exchange when opted in, else the reference composition; either way the eager
    # fold handed down is the trainer's own callable, the native kernel
    group = object()
    path = "exchange" if flag == "1" else "reference"
    assert engine.fn(_deferred(), None, owner_group=group) == (path, sm100.combine_trainable)
    assert engine.fn(_deferred(), None, owner_group=group) == (path, sm100.combine_trainable)
    assert modes == [(flag == "1", True)]          # negotiated once per group: (opted in, weights after fc2)
    with pytest.raises(RuntimeError, match="half a seam"):
        engine.fn(_deferred(), None)
