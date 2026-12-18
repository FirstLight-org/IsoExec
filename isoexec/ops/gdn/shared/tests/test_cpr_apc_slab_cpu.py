"""The boundary store in slab mode: fixed slots allocated up front, LRU eviction and retirement in slot units, the
same publish/retract hooks as the dynamic store, and every slot back after a clear."""
import pytest
import torch

from isoexec.ops.gdn.shared import gdn_cpr_state as cs


def _store(slots=3, retire=2):
    st = cs.CprBoundaryStore(10**9, evict=True, retire_steps=retire)
    st.attach_slab(torch.zeros(slots, 2, 4, dtype=torch.uint8), torch.zeros(slots, 2, 3, dtype=torch.bfloat16))
    return st


def _fill(st, key, val):
    slot, rec, conv = st.reserve()
    rec.fill_(val)
    conv.fill_(val)
    assert st.put(key, 64, rec, conv, slot=slot)
    return slot


@pytest.fixture(autouse=True)
def _hooks(monkeypatch):
    log = []
    monkeypatch.setattr(cs, "CPR_APC_ON_STORE", [lambda k: log.append(("+", k))])
    monkeypatch.setattr(cs, "CPR_APC_ON_RETRACT", [lambda k: log.append(("-", k))])
    monkeypatch.setattr(cs, "CPR_APC_ON_CLEAR", [lambda: log.append(("clear",))])
    return log


def test_budget_is_the_slab_and_entries_are_slot_views():
    st = _store()
    assert st.slots == 3 and st.budget == 3 * (2 * 4 + 2 * 3 * 2)
    s = _fill(st, b"a", 7)
    pos, rec, conv = st.get(b"a")
    assert pos == 64 and rec.data_ptr() == st._slab[0][s].data_ptr() and int(rec[0, 0]) == 7


def test_eviction_retires_in_slots_and_tick_releases(_hooks):
    st = _store(slots=3, retire=2)           # 2 live slots + 1 slot of retirement headroom
    assert st.live_slots == 2
    _fill(st, b"a", 1)
    _fill(st, b"b", 2)
    _fill(st, b"c", 3)                       # evicts a (LRU): a retires in the headroom slot
    assert ("-", b"a") in _hooks and b"a" not in st and int(st.get(b"a")[1][0, 0]) == 1  # readable in grace
    assert st.reserve() is None              # no free slot (a's retiree holds one): refused, b is NOT evicted
    assert st.full_refusals == 1 and len(st) == 2 and st.evictions == 1
    st.tick()
    st.tick()                                # the grace passes: the slot comes back
    assert st.get(b"a") is None and len(st._free_slots) == 1
    _fill(st, b"d", 4)
    assert int(st.get(b"d")[1][0, 0]) == 4 and int(st.get(b"c")[1][0, 0]) == 3


def test_without_retirement_every_slot_is_live():
    st = _store(slots=2, retire=0)
    _fill(st, b"a", 1)
    _fill(st, b"b", 2)
    _fill(st, b"c", 3)                       # a evicted and its slot reused at once
    assert st.get(b"a") is None and int(st.get(b"c")[1][0, 0]) == 3 and st.evictions == 1


def test_duplicate_put_returns_the_slot_and_clear_frees_everything():
    st = _store()
    _fill(st, b"a", 1)
    slot, rec, conv = st.reserve()
    assert not st.put(b"a", 64, rec, conv, slot=slot)
    assert len(st._free_slots) == 2
    _fill(st, b"b", 2)
    st.clear()
    assert len(st) == 0 and sorted(st._free_slots) == [0, 1, 2]


def test_modes_do_not_mix():
    st = _store()
    with pytest.raises(RuntimeError):
        st.put(b"x", 64, torch.zeros(2, 4, dtype=torch.uint8), torch.zeros(2, 3, dtype=torch.bfloat16))
    dyn = cs.CprBoundaryStore(10**6)
    with pytest.raises(RuntimeError):
        dyn.reserve()


# -- a batch reserves every slot before it puts any ------------------------------------------------------------------


def test_outstanding_reservations_count_against_live_slots():
    """8 slots keep 1 of retirement headroom (7 live). A step that reserves for 8 new keys before its first put
    must be refused the 8th: counting only stored checkpoints would let all 8 go live and leave no headroom."""
    st = _store(slots=8, retire=16)
    assert st.live_slots == 7
    got = [st.reserve() for _ in range(8)]
    assert [g is not None for g in got] == [True] * 7 + [False] and st.full_refusals == 1
    for i, (slot, rec, conv) in enumerate(got[:7]):
        assert st.put(bytes([i]), 64, rec, conv, slot=slot)
    assert len(st) == st.live_slots == 7 and len(st._free_slots) == 1 and not st._pending


def test_reservations_evict_only_what_the_batch_needs():
    st = _store(slots=8, retire=16)
    for i in range(7):
        _fill(st, bytes([i]), i)
    a = st.reserve()                           # 7 live + 1 pending > 7: evicts exactly one (LRU, key 0)
    assert a is not None and st.evictions == 1 and len(st) == 6
    assert st.reserve() is None                # no free slot: refused without losing another live checkpoint
    assert st.evictions == 1 and len(st) == 6 and st.full_refusals == 1
    st.unreserve(a[0])
    assert not st._pending and len(st._free_slots) == 1


def test_a_slot_is_put_or_unreserved_exactly_once():
    st = _store()
    slot, rec, conv = st.reserve()
    st.unreserve(slot)
    with pytest.raises(RuntimeError, match="not reserved"):
        st.unreserve(slot)                     # twice would list the slot free twice: two checkpoints, one slot
    with pytest.raises(RuntimeError, match="not reserved"):
        st.put(b"k", 64, rec, conv, slot=slot)
    slot, rec, conv = st.reserve()
    assert st.put(b"k", 64, rec, conv, slot=slot)
    with pytest.raises(RuntimeError, match="not reserved"):
        st.unreserve(slot)
    st.clear()
    assert not st._pending and sorted(st._free_slots) == [0, 1, 2]
