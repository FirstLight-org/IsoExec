"""The split leaf's rings under stress schedules (``hetero_attn/split_stress.py``). GPU-only: skips without an sm100
device.

The split leaf (decode/split.cuh) has no Hopper twin, so no cross-device comparison would ever see it hang: a ring
too small for how far its producer can run ahead completes a parity phase twice and the waiter never wakes, which
only some interleavings reach (the max-slot free once did at C = 16 only when the M warp ran faster than usual). The
stress build holds each warp role back by random delays at every tile, at every cluster size, with a watchdog on
every wait; it runs in a child process so that a trapped grid fails this test instead of the session, and the
timeout catches anything the watchdog would not."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the split leaf runs on sm100 (Blackwell) devices only",
)


def test_split_leaf_rings_survive_stress_schedules_at_every_cluster_size():
    r = subprocess.run([sys.executable, "-m", "isoexec.ops.attention.hetero_attn.split_stress"],
                       capture_output=True, text=True, timeout=3600)
    tail = (r.stdout[-3000:] + "\n" + r.stderr[-3000:]).strip()
    assert r.returncode == 0, f"split leaf stress run failed (rc {r.returncode}; a watchdog trap is a hang):\n{tail}"
    out = json.loads(r.stdout.strip().splitlines()[-1])
    print(f"\n[gqa_sm100_90] SPLIT STRESS: {out}")
    assert out["failing"] == 0 and out["calls"] == 3 * 4 * 6 * 4  # cases x C x modes x seeds
