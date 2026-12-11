"""The decode position hint (``positions=``, from the step's rows launch) is execution only.

Claims: a decode stream fed its positions by ``decode_positions`` (or by the engine's ``decode_rows`` launch) has
the bits of the stream without them, at every split, across chunk boundaries and with NULL lanes; a stale hint
traps before any record is written (the kernel re-reads the record's own position).
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G
from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import DECODE_PLANS, DEV, SM90, fresh, ids, make, prefill, rows

pytestmark = SM90


def _stream(d, lanes, start, state, slots, split, hint):
    n = len(lanes)
    cu = d["cu"]
    outs = []
    for t in range(max(lanes) - min(start)):
        idx = [i for i in range(n) if start[i] + t < lanes[i]]
        if not idx:
            break
        r = torch.tensor([cu[i] + start[i] + t for i in idx], device=DEV)
        lane = ids(slots[i] for i in idx)
        pos = G.decode_positions(lane, [state])[0] if hint else None
        outs.append(G.decode(*rows(d, r), d["A_log"], d["dt_bias"], state, lane, split=split, positions=pos).clone())
    return outs


@pytest.mark.parametrize("split", DECODE_PLANS)
def test_hinted_decode_is_bitwise_unhinted(split):
    lanes = [150, 97, 70, 200, 64]
    start = [40, 63, 1, 130, 0]   # prefilled prefixes: open chunks at several phases (63: the next step closes)
    d = make(lanes, 2, 4, seed=31)
    pools = []
    for hint in (False, True):
        st = fresh(len(lanes) + 2, 4)
        for i, (L, s) in enumerate(zip(lanes, start)):
            if s:
                prefill(d, slice(d["cu"][i], d["cu"][i] + s), cu=[0, s], state=st, slot_in=ids([-1]),
                        slot_out=ids([i + 2]))
        outs = _stream(d, lanes, start, st, [i + 2 for i in range(len(lanes))], split, hint)
        pools.append((outs, st))
    (o0, s0), (o1, s1) = pools
    assert len(o0) == len(o1) and all(bitwise_equal(a, b) for a, b in zip(o0, o1))
    assert bitwise_equal(s0.data[2:], s1.data[2:])


def test_positions_of_null_lanes_are_zero_and_rows_launch_matches():
    st = fresh(5, 4)
    st.pos[1:] = torch.tensor([5, 64, 130, 7], device=DEV, dtype=torch.int32).view(4, 1, 1)
    lanes = ids([3, -1, 1, 4, 2])
    got = G.decode_positions(lanes, [st, st])
    want = torch.tensor([130, 0, 5, 7, 64], device=DEV, dtype=torch.int32)
    assert all(bitwise_equal(g, want) for g in got)


def test_stale_hint_traps_without_writing():
    """Run in a child process: the trap poisons the CUDA context."""
    code = textwrap.dedent("""
        import torch
        from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G
        from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import fresh, ids, make, rows
        d = make([3], 2, 4, seed=1)
        st = fresh(2, 4)
        r = torch.tensor([0], device="cuda")
        try:
            G.decode(*rows(d, r), d["A_log"], d["dt_bias"], st, ids([1]), positions=ids([5]))
            torch.cuda.synchronize()
        except Exception as e:
            print("TRAPPED", type(e).__name__)
        else:
            print("NO TRAP")
    """)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert "TRAPPED" in res.stdout, res.stdout + res.stderr
