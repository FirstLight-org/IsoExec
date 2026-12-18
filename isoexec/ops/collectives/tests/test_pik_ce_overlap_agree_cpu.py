"""pik.ce_overlap: every rank reaches the same decision before the site's first communication.

The copy-engine overlap is a collective: a rank that leaves it alone while its peers enter (its agreement all-gather,
a symmetric setup, the flag barriers) stalls the group. So the per-rank facts (ISOEXEC_PIK_CE_MIN_M, the switch, the
architecture) are read only after the group agreed, a group whose ranks differ runs the next site on every rank, and a
symmetric setup refused for a skew (raised on every rank alike) declines instead of raising. The collectives are
stubbed here; the multi-rank behaviour is tests/pik_ce_overlap_gpu.py (legs min_m, skew, skew_grow).
"""

from __future__ import annotations

import importlib
import types

import pytest

torch = pytest.importorskip("torch")

PIK = importlib.import_module("isoexec.ops.collectives.pik_bootstrap").ensure_pik()
CE = importlib.import_module("pik.ce_overlap")
LANE = importlib.import_module("pik.lane")
AR = importlib.import_module("pik.allreduce")

BF16 = torch.bfloat16
KNOBS = (CE.ENV_ON, CE.ENV_MIN_M, CE.ENV_ROWS, CE.ENV_TAIL, CE.ENV_RESERVE)


class _Group:
    def __init__(self, ranks=(0, 1)):
        self.ranks = ranks


class _T:
    """The attributes row_parallel reads of an operand before the site launches."""

    def __init__(self, shape):
        self.shape, self.dtype, self.is_cuda = shape, BF16, True
        self.device = torch.device("cpu", 0)

    def stride(self, i):
        return 1


PLAN = types.SimpleNamespace(bf16_leaves=False, leaves_per_rank=lambda tp: 4)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in KNOBS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "8")
    for name in ("_AGREED", "_AGREED_ID", "_STATES"):
        monkeypatch.setattr(CE, name, {}, raising=False)
    monkeypatch.setattr(CE, "_MIN_M", [CE._DEFAULT_MIN_M])
    monkeypatch.setattr(CE, "COUNTS", {"sites": 0, "declined": 0})
    monkeypatch.setattr(LANE, "_group_key", lambda group: group.ranks)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(AR, "p2p_available", lambda group=None: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    monkeypatch.setattr(CE.dist, "get_world_size", lambda group=None: 2)


def _peer(monkeypatch, **other):
    """All-gather stub: the peer's record is this rank's with the fields of ``other`` replaced (index -> value)."""
    seen = []

    def gather(out, mine, group=None):
        seen.append(mine.tolist())
        row = mine.clone()
        for i, v in other.items():
            row[int(i[1:])] = v
        out[0], out[1] = mine, row

    monkeypatch.setattr(CE.dist, "all_gather_into_tensor", gather)
    return seen


def _call(group, M=4096):
    return CE.row_parallel(_T((M, 1024)), _T((2048, 1024)), plan=PLAN, tp_size=2, group=group, bias=None,
                           out_dtype=BF16)


@pytest.mark.parametrize("env, cap, M", [
    ({"ISOEXEC_PIK_CE_MIN_M": "8192"}, (9, 0), 4096),          # this rank's floor is above the call
    ({}, (9, 0), 64),                                           # below the default floor: a peer's may be lower
    ({"ISOEXEC_PIK_CE_OVERLAP": "0"}, (9, 0), 4096),
    ({}, (10, 0), 4096),
])
def test_no_local_fact_decides_before_the_group_agreed(monkeypatch, env, cap, M):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    CE._MIN_M[0] = CE._env_int(CE.ENV_MIN_M, CE._DEFAULT_MIN_M)      # as the import does
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cap)
    seen = []
    monkeypatch.setattr(CE, "_agreed", lambda group, device: seen.append(group) or False)
    g = _Group()
    assert _call(g, M) is None and seen == [g]


def test_the_linear_site_leaves_the_floor_to_the_overlap(monkeypatch):
    """linear.row_parallel_linear enters ce_overlap whatever M is: its floor is not the group's until agreed."""
    arch = importlib.import_module("pik.arch")
    with pytest.MonkeyPatch.context() as pin:                        # gemm asks for the architecture at import
        pin.setattr(arch, "current", lambda device=None: arch.HOPPER)
        linear = importlib.import_module("pik.linear")
    monkeypatch.setattr(linear._rc, "row_parallel", lambda *a, **k: None)
    monkeypatch.setattr(linear._ce, "row_parallel", lambda x2, w, **k: torch.full((x2.shape[0], w.shape[0]), 7.0))
    y = linear.row_parallel_linear(torch.zeros(2, 4, dtype=BF16), torch.zeros(8, 4, dtype=BF16), tp_size=2,
                                   group=_Group())
    assert y.shape == (2, 8) and bool((y == 7).all())


@pytest.mark.parametrize("mine, peer", [("2048", 8192), ("8192", 2048)])
def test_ranks_with_different_floors_all_leave_the_site(monkeypatch, capsys, mine, peer):
    """Seen from either rank: one all-gather, the site is off for the group, and the differing values are printed."""
    monkeypatch.setenv(CE.ENV_MIN_M, mine)
    seen = _peer(monkeypatch, _1=peer)
    g = _Group()
    assert _call(g) is None and _call(g) is None
    assert len(seen) == 1 and CE._AGREED == {(0, 1): False}
    out = capsys.readouterr().out
    assert CE.ENV_MIN_M in out and "8192" in out


def test_equal_settings_agree_and_one_unfit_rank_turns_the_group_off(monkeypatch):
    _peer(monkeypatch)
    assert CE._agreed(_Group((0, 1)), torch.device("cpu")) is True
    for i in ("_5", "_6"):                                           # the peer is not SM90 / has no P2P
        _peer(monkeypatch, **{i: 0})
        assert CE._agreed(_Group((0, int(i[1:]))), torch.device("cpu")) is False


def test_nothing_is_decided_inside_a_capture(monkeypatch):
    """Every rank captures the same graph, so every rank declines; the next eager call still asks the group."""
    seen = _peer(monkeypatch)
    g = _Group()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert _call(g) is None and seen == [] and CE._AGREED_ID == {} and CE._AGREED == {}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert _call(g, M=64) is None and len(seen) == 1 and CE._AGREED == {(0, 1): True}


def test_a_group_that_reuses_a_dead_groups_id_agrees_for_itself(monkeypatch):
    """The per-call lookup is keyed by id(group): an entry answers only for the group it was made for."""
    _peer(monkeypatch, _5=0)
    dead = _Group((0, 1))
    assert CE._agreed(dead, torch.device("cpu")) is False
    assert CE._AGREED_ID[id(dead)][0] is dead                       # held: the id cannot be reused meanwhile
    _peer(monkeypatch)
    new = _Group((2, 3))
    CE._AGREED_ID[id(new)] = (dead, False)                          # an entry left under this id by another group
    assert CE._agreed(new, torch.device("cpu")) is True
    CE._STATES[(id(new), 0)] = "state"
    CE.release_group(new)
    assert id(new) not in CE._AGREED_ID and CE._STATES == {}


def test_a_skewed_first_setup_turns_the_site_off(monkeypatch):
    from isoexec.ops.collectives.symm_setup import SymmetricSetupSkew

    tries = []

    def refuse(group, device):
        tries.append(group)
        raise SymmetricSetupSkew("pik.ce_overlap.flags")

    _peer(monkeypatch)
    monkeypatch.setattr(CE, "_State", refuse)
    g = _Group()
    assert _call(g) is None and _call(g) is None
    assert tries == [g] and CE._STATES == {}
    assert _call(_Group()) is None and tries == [g]                  # the same ranks in another group object


@pytest.mark.parametrize("skew_at", [0, 1])
def test_a_growth_refused_for_a_skew_keeps_the_old_buffers(monkeypatch, skew_at):
    from torch.distributed import _symmetric_memory as symm_mem

    from isoexec.ops.collectives import symm_setup

    at, calls = [None], []

    def rendezvous(t, group, *, site):
        calls.append(site)
        if len(calls) - 1 == at[0]:
            raise symm_setup.SymmetricSetupSkew(site)
        return types.SimpleNamespace(get_buffer=lambda p, shape, dtype: t, barrier=lambda: None)

    monkeypatch.setattr(symm_setup, "rendezvous", rendezvous)
    monkeypatch.setattr(symm_mem, "empty", lambda *s, dtype, device: torch.empty(*s, dtype=dtype))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    st = CE._State.__new__(CE._State)
    st.group, st.device, st.W, st.cap, st.refused = _Group(), "cpu", 2, 0, False
    assert st.ensure(4, 8)
    before = (st.R, st.T, st.S, st.Rp, st.Tp, st.R_ptr, st.T_ptr, st.cap)
    at[0] = len(calls) + skew_at
    assert st.ensure(16, 8) is False
    n = len(calls)
    assert st.ensure(16, 8) is False and len(calls) == n             # refused for good, no other setup
    assert all(a is b for a, b in zip((st.R, st.T, st.S, st.Rp, st.Tp, st.R_ptr, st.T_ptr, st.cap), before))
    assert st.ensure(4, 8) is True                                   # what fits is still served
