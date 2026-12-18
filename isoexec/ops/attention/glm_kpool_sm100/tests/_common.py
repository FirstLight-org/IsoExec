"""Shared helpers of the glm_kpool_sm100 GPU batteries."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from isoexec.core.arch import live_device_arch

requires_sm100 = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100",
                                    reason="needs an SM100 device")

_TALLY: dict = {}


def tally(battery: str, relation: str, checks: int, mismatches: int) -> None:
    """Count relations / checks (compared values) / mismatches; written to ``$ISOEXEC_GLM_BATTERY_DIR/battery_<battery>.json``
    when that directory is set (nothing is written into the source tree)."""
    t = _TALLY.setdefault(battery, {}).setdefault(relation, [0, 0])
    t[0] += int(checks)
    t[1] += int(mismatches)
    per = _TALLY[battery]
    root = os.environ.get("ISOEXEC_GLM_BATTERY_DIR")
    if not root:
        return
    out = Path(root) / f"battery_{battery}.json"
    out.write_text(json.dumps({"relations": len(per), "checks": sum(v[0] for v in per.values()),
                               "mismatches": sum(v[1] for v in per.values()), "per_relation": per}, indent=1))


def selector_inputs(b, tq, tk, *, seed=0, device="cuda", pool=4, scale_gate=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(b, tq, 32, 128, generator=g).to(device, torch.bfloat16)
    k = torch.randn(b, tk, 128, generator=g).to(device, torch.bfloat16)
    gate = (torch.randn(b, tk, 128, generator=g) * scale_gate).to(device, torch.bfloat16)
    ape = (torch.randn(pool, 128, generator=g) * 0.5).to(device, torch.bfloat16)
    w = torch.randn(b, tq, 32, generator=g).to(device, torch.bfloat16)
    return q, k, gate, ape, w


def padded_mask(b, t, pads, device="cuda"):
    """``pads`` = [(left, right)] per row."""
    m = torch.ones(b, t, dtype=torch.bool, device=device)
    for r, (lft, rgt) in enumerate(pads):
        m[r, :lft] = False
        if rgt:
            m[r, t - rgt:] = False
    return m
