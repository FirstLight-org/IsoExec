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


# -- the hint's layout and the NULL-lane convention ------------------------------------------------------------------
# Standalone convention (ops.py): a slot is a record row, negative = NULL, row 0 is a row like any other. Only the
# engine's ``decode_rows`` turns its null row 0 into the NULL lane -1 (and its hint into 0) before decode sees it.


def _child(body):
    """Run ``body`` in a child process (a stale hint traps and poisons the CUDA context); return its stdout."""
    code = textwrap.dedent("""
        import torch
        from isoexec.ops._testing import bitwise_equal
        from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G
        from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import fresh, ids, make, prefill, rows
        try:
    """) + textwrap.indent(textwrap.dedent(body), "    ") + textwrap.dedent("""
            torch.cuda.synchronize()
        except Exception as e:
            print("FAILED", type(e).__name__, e)
    """)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    return res.stdout + res.stderr


def test_positions_of_row_zero_and_negative_lanes():
    st = fresh(4, 4)
    st.pos[:] = torch.tensor([11, 5, 64, 130], device=DEV, dtype=torch.int32).view(4, 1, 1)
    got = G.decode_positions(ids([0, -1, 3, -7, 0, 1]), [st])[0]
    assert bitwise_equal(got, torch.tensor([11, 0, 130, 0, 11, 5], device=DEV, dtype=torch.int32))


_ROW0 = """
    d = make([12], 2, 4, seed=7)
    outs = []
    for hint in (False, True):
        st = fresh(3, 4)
        prefill(d, slice(0, 11), cu=[0, 11], state=st, slot_in=ids([-1]), slot_out=ids([0]))
        lane = ids([0, -1])
        pos = G.decode_positions(lane, [st])[0] if hint else None
        r = torch.tensor([11, 0], device="cuda")
        outs.append((G.decode(*rows(d, r), d["A_log"], d["dt_bias"], st, lane, positions=pos).clone(), st.data.clone()))
    torch.cuda.synchronize()
    # the NULL lane's output row is not written by decode: compare the live lane's
    same_out, same_state = bitwise_equal(outs[0][0][:1], outs[1][0][:1]), bitwise_equal(outs[0][1], outs[1][1])
    assert same_out and same_state, f"out {same_out} state {same_state}"
    assert int(st.pos[0].max()) == 12, "the lane on row 0 did not advance"
    print("OK")
"""


def test_hinted_decode_of_row_zero_is_bitwise_unhinted():
    """decode_positions' hint for a lane on row 0 must be that row's position, not the NULL lane's 0."""
    out = _child(_ROW0)
    assert "OK" in out, out


_STRIDED = """
    d = make([12, 12], 2, 4, seed=9)
    outs = []
    for strided in (False, True):
        st = fresh(4, 4)
        prefill(d, slice(0, 24), cu=[0, 11, 24], state=st, slot_in=ids([-1, -1]), slot_out=ids([1, 2]))
        lane = ids([1, 2])
        pos = G.decode_positions(lane, [st])[0]
        if strided:   # the same values, every other element of a wider buffer
            wide = torch.full((4,), 999, device="cuda", dtype=torch.int32)
            wide[::2] = pos
            pos = wide[::2]
            assert not pos.is_contiguous()
        r = torch.tensor([11, 23], device="cuda")
        outs.append(G.decode(*rows(d, r), d["A_log"], d["dt_bias"], st, lane, positions=pos).clone())
    torch.cuda.synchronize()
    assert bitwise_equal(outs[0], outs[1])
    print("OK")
"""


def test_strided_position_hint_is_read_by_value():
    """A non-contiguous ``positions`` passes validation, so decode must hand the kernel its dense copy."""
    out = _child(_STRIDED)
    assert "OK" in out, out
