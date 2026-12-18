"""pik.rp_chunk: every rank reaches the same decision before the site's first communication; bounded caches.

The fused row-parallel site is a collective: a rank that leaves it alone (its peers enter K2 and wait for its
pushes) hangs the group or sends it down different paths. So no rank-local fact may decide before the group agreed:

  * the knobs (ISOEXEC_PIK_CHUNK auto / force / off, the TP list, the M floor, ISOEXEC_PIK_CHUNK_CONFIG, ...) are
    read locally only AFTER ``_agreed`` compared every rank's resolved configuration;
  * the agreement is exact: an all-gather of every rank's canonical value of every knob and shape table, compared
    key by key (not a character sum that "1,2" and "2,1" share, not on / off alone). A knob or table that differs
    on one rank is a hard error on every rank that names the key and the ranks (``ConfigDiverged``);
  * a strided operand never makes a rank decline (it is copied when the site launches).

The collectives are stubbed here; the multi-rank behaviour is tests/pik_rp_chunk_graph_gpu.py (legs layout, config,
mode, diverge). Also: the per-shape caches and the reduce-scatter plan memo are bounded and release their group.
"""

from __future__ import annotations

import importlib
import types

import pytest

torch = pytest.importorskip("torch")

PIK = importlib.import_module("isoexec.ops.collectives.pik_bootstrap").ensure_pik()
RC = importlib.import_module("pik.rp_chunk")
AR = importlib.import_module("pik.allreduce")
LANE = importlib.import_module("pik.lane")
CE = importlib.import_module("pik.ce_overlap")
OWNER = importlib.import_module("pik.owner")

BF16 = torch.bfloat16
KNOBS = ("ISOEXEC_PIK_CHUNK", "ISOEXEC_PIK_CHUNK_TP", "ISOEXEC_PIK_CHUNK_MIN_M", "ISOEXEC_PIK_CHUNK_R",
         "ISOEXEC_PIK_CHUNK_ROWS", "ISOEXEC_PIK_CHUNK_THREADS", "ISOEXEC_PIK_CHUNK_LAG", "ISOEXEC_PIK_CHUNK_SERIAL",
         "ISOEXEC_PIK_CHUNK_SERIAL_R", "ISOEXEC_PIK_CHUNK_ROLES", "ISOEXEC_PIK_CHUNK_CONFIG")


class _T:
    """The attributes row_parallel reads of an operand before the site launches."""

    def __init__(self, shape, contiguous=True, cuda=True):
        self.shape, self.dtype, self.is_cuda = shape, BF16, cuda
        self.device = types.SimpleNamespace(index=0, type="cuda")
        self._contiguous = contiguous

    def is_contiguous(self):
        return self._contiguous

    def stride(self, i):
        return 1 if self._contiguous else 2


class _Plan:
    bf16_leaves = False

    def leaves_per_rank(self, tp):
        return 2


def _reset():
    for name in ("_AGREED", "_AGREED_ID", "_STATES", "_FAST", "_POISON", "_DECLINE_SEEN"):
        d = getattr(RC, name, None)
        if d is not None:
            d.clear()
    for d in (CE._AGREED_ID, CE._STATES, LANE._KEYS):
        d.clear()
    RC.COUNTS["declined"] = 0


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in KNOBS:
        monkeypatch.delenv(k, raising=False)
    _reset()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device=None: types.SimpleNamespace(multi_processor_count=132))
    yield
    _reset()


def _call(group, x=None, w=None, rs=True, **kw):
    x = x if x is not None else _T((8192, 1024))
    w = w if w is not None else _T((2048, 1024))
    return RC.row_parallel(x, w, plan=_Plan(), tp_size=4, group=group, bias=None, out_dtype=BF16, rs=rs, **kw)


# ---------------------------------------------------------------------------------------------------- agreement
@pytest.mark.parametrize("env", [
    {"ISOEXEC_PIK_CHUNK": "0"},                       # this rank has the site switched off
    {"ISOEXEC_PIK_CHUNK_TP": "8"},                    # this rank's TP list excludes the group's size
    {"ISOEXEC_PIK_CHUNK_MIN_M": str(1 << 30)},        # this rank's M floor is above the call
    {},                                                # auto on a shape the WINS table does not hold
])
def test_no_local_knob_decides_before_the_group_agreed(monkeypatch, env):
    """Whatever this rank's own environment says, the call consults the group agreement first: a rank that
    returned on its own knobs would skip the agreement collective its peers enter."""
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    seen = []
    monkeypatch.setattr(RC, "_agreed", lambda group, device: seen.append(group) or False)
    group = object()
    x = _T((8192, 1024)) if env else _T((8192, 96))
    assert _call(group, x=x) is None
    assert seen == [group]


def test_call_arguments_alone_may_decline_without_a_collective(monkeypatch):
    """bias / root dtype / bf16 leaves / device type are the same on every rank by the caller's contract: declining
    on them needs no agreement (and must not start one on groups the site can never serve)."""
    monkeypatch.setattr(RC, "_agreed", lambda group, device: pytest.fail("no collective for an inapplicable call"))
    g = object()
    assert RC.row_parallel(_T((8192, 1024)), _T((2048, 1024)), plan=_Plan(), tp_size=4, group=g, bias=object(),
                           out_dtype=BF16) is None
    assert RC.row_parallel(_T((8192, 1024)), _T((2048, 1024)), plan=_Plan(), tp_size=4, group=g, bias=None,
                           out_dtype=torch.float32) is None
    assert _call(g, x=_T((8192, 1024), cuda=False)) is None
    plan = _Plan()
    plan.bf16_leaves = True
    assert RC.row_parallel(_T((8192, 1024)), _T((2048, 1024)), plan=plan, tp_size=4, group=g, bias=None,
                           out_dtype=BF16) is None


def test_a_strided_operand_does_not_decline(monkeypatch):
    """Layout is a rank-local fact: the decision for a strided x / w is the decision for a contiguous one (the copy
    happens at the launch). Otherwise a rank with a strided operand would leave the site after its peers entered it."""
    monkeypatch.setenv("ISOEXEC_PIK_CHUNK", "1")
    monkeypatch.setattr(RC, "_agreed", lambda group, device: True)
    launched = []

    class _St:
        W, poisoned, prep = 4, None, RC._LRU(8)

        def fits(self, need):
            return True

    st = _St()
    monkeypatch.setattr(RC, "_State", types.SimpleNamespace(sizes=lambda *a, **k: {}))
    monkeypatch.setattr(RC, "_prepare", lambda *a, **k: dict(natural=1, n_chunks=1, R=2, CR=512))
    monkeypatch.setattr(RC, "_launch", lambda st, prep, x2, w, rs, mode: launched.append((x2, w)) or "out")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    g = object()
    RC._STATES[(id(g), 0, True)] = st
    assert _call(g, x=_T((8192, 1024), contiguous=False)) == "out"
    RC._FAST.clear()
    assert _call(g, w=_T((2048, 1024), contiguous=False)) == "out"
    assert len(launched) == 2 and RC.COUNTS["declined"] == 0


def _config(monkeypatch, **env):
    for k in KNOBS:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return RC._resolved_config(torch.device("cpu"), True)


#: one divergent setting per knob (against the defaults), and the key the agreement must name for it
DIVERGE = [
    ("ISOEXEC_PIK_CHUNK", "1"),                                   # force != auto
    ("ISOEXEC_PIK_CHUNK", "0"),
    ("ISOEXEC_PIK_CHUNK_CONFIG", "co_128x128_t1_f32"),           # the forced node config
    ("ISOEXEC_PIK_CHUNK_TP", "2,4"),
    ("ISOEXEC_PIK_CHUNK_MIN_M", "4096"),
    ("ISOEXEC_PIK_CHUNK_R", "36"),
    ("ISOEXEC_PIK_CHUNK_ROWS", "256"),
    ("ISOEXEC_PIK_CHUNK_THREADS", "256"),
    ("ISOEXEC_PIK_CHUNK_ROLES", "0"),
    ("ISOEXEC_PIK_CHUNK_SERIAL", "1"),
    ("ISOEXEC_PIK_CHUNK_SERIAL_R", "96"),
    ("ISOEXEC_PIK_CHUNK_LAG", "2,1"),                             # the characters of the default "1,2", reordered
    ("ISOEXEC_PIK_CHUNK_LAG", "2,2"),
    ("ISOEXEC_PIK_CHUNK_TP", "4,x"),                              # malformed on one rank: compared, not raised there
]


def test_the_agreed_configuration_covers_every_knob(monkeypatch):
    base = _config(monkeypatch)
    assert base == _config(monkeypatch)
    assert set(RC._CANON) == set(RC._KNOBS) == set(KNOBS)
    assert set(RC._KNOBS) < set(base) and {"table:WINS", "table:WINS_RS", "table:SERIAL_RS", "device:capability",
                                           "device:sm_count", "transport:p2p"} < set(base)
    for key, value in DIVERGE:
        got = _config(monkeypatch, **{key: value})
        assert {k for k in base if got[k] != base[k]} == {key}, (key, value)
    for k in KNOBS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setitem(RC.WINS_RS, (4, 2048, 4096), 8192)                   # a rank with another table
    got = RC._resolved_config(torch.device("cpu"), True)
    assert {k for k in base if got[k] != base[k]} == {"table:WINS_RS"}
    assert RC._resolved_config(torch.device("cpu"), False)["transport:p2p"] != base["transport:p2p"]


@pytest.mark.parametrize("a, b", [
    ({"ISOEXEC_PIK_CHUNK": "1"}, {"ISOEXEC_PIK_CHUNK": "force"}),            # spellings of one mode
    ({"ISOEXEC_PIK_CHUNK": "auto"}, {}),
    ({"ISOEXEC_PIK_CHUNK_TP": "4,8"}, {"ISOEXEC_PIK_CHUNK_TP": " 8, 4"}),    # a membership test: order-free
    ({"ISOEXEC_PIK_CHUNK_LAG": "1,2"}, {"ISOEXEC_PIK_CHUNK_LAG": " 1 , 2 "}),
    ({"ISOEXEC_PIK_CHUNK_MIN_M": "2048"}, {}),                               # the default, spelled out
    ({"ISOEXEC_PIK_CHUNK_SERIAL": "0"}, {}),
])
def test_settings_the_site_reads_alike_agree(monkeypatch, a, b):
    assert _config(monkeypatch, **a) == _config(monkeypatch, **b)


def test_the_wire_record_is_exact_and_bounded(monkeypatch):
    long = "x" * 5000
    cfg = _config(monkeypatch, ISOEXEC_PIK_CHUNK_CONFIG=long)
    assert cfg["ISOEXEC_PIK_CHUNK_CONFIG"].startswith("sha256:")             # bounded, still exact
    assert cfg["ISOEXEC_PIK_CHUNK_CONFIG"] != _config(monkeypatch, ISOEXEC_PIK_CHUNK_CONFIG=long + "y")[
        "ISOEXEC_PIK_CHUNK_CONFIG"]
    worst = {k: "y" * RC._WIRE_VALUE for k in cfg}
    wire = RC._encode_config(worst)
    assert wire.dtype == torch.uint8 and wire.numel() == RC._WIRE_BYTES and RC._decode_config(wire) == worst
    assert RC._decode_config(RC._encode_config(cfg)) == cfg


def _agree(monkeypatch, others=({},), p2p=None, world=None, tables=None, devices=None):
    """Run ``_agreed`` on rank 0 with the group's all-gather stubbed: rank r + 1 runs under ``others[r]`` (environment
    on top of rank 0's), ``tables[r]`` (WINS_RS entries), ``devices[r]`` (SM count) and ``p2p[r]``."""
    world = world or len(others) + 1
    monkeypatch.setattr(LANE, "_group_key", lambda group: tuple(range(world)))
    monkeypatch.setattr(LANE, "_capturing", lambda: False)
    monkeypatch.setattr(AR, "p2p_available", lambda group=None: True)
    monkeypatch.setattr(RC.dist, "get_world_size", lambda group=None: world)
    calls = []

    def gather(out, mine, group=None):
        calls.append(1)
        assert mine.dtype == torch.uint8 and mine.numel() == RC._WIRE_BYTES
        rows = [mine]
        for r, env in enumerate(others):
            with monkeypatch.context() as m:
                for k, v in env.items():
                    m.setenv(k, v)
                for k, v in ((tables or {}).get(r) or {}).items():
                    m.setitem(RC.WINS_RS, k, v)
                if devices and devices.get(r):
                    m.setattr(torch.cuda, "get_device_properties",
                              lambda device=None, n=devices[r]: types.SimpleNamespace(multi_processor_count=n))
                rows.append(RC._encode_config(RC._resolved_config(torch.device("cpu"),
                                                                  True if p2p is None else p2p[r])))
        out.copy_(torch.stack(rows))

    monkeypatch.setattr(RC.dist, "all_gather_into_tensor", gather)
    g = object()
    return g, calls


@pytest.mark.parametrize("key, value", DIVERGE)
def test_a_rank_that_diverges_in_one_knob_is_a_hard_error_naming_key_and_ranks(monkeypatch, key, value):
    """Per knob: rank 2 of 3 runs with another value. Every rank raises (here rank 0), the message names the key,
    the ranks on each side and their values; the error is decided once (no second collective) and the site never
    answers for that group."""
    g, calls = _agree(monkeypatch, others=({}, {key: value}))
    with pytest.raises(RC.ConfigDiverged) as e:
        RC._agreed(g, torch.device("cpu"))
    msg = str(e.value)
    assert f"\n  {key}: " in msg and "ranks [0, 1] = " in msg and "ranks [2] = " in msg, msg
    assert sum(ln.startswith("  ISOEXEC_") or ln.startswith("  table:") for ln in msg.splitlines()) == 1, msg
    with pytest.raises(RC.ConfigDiverged):
        _call(g)                                                            # the site's entry raises it too
    with pytest.raises(RC.ConfigDiverged):
        RC._agreed(g, torch.device("cpu"))
    assert len(calls) == 1 and id(g) not in RC._AGREED_ID


def test_a_rank_with_another_shape_table_is_a_hard_error(monkeypatch):
    g, calls = _agree(monkeypatch, others=({},), tables={0: {(4, 2048, 4096): 8192}})
    with pytest.raises(RC.ConfigDiverged, match="table:WINS_RS: ranks \\[0\\] = .*; ranks \\[1\\] = "):
        RC._agreed(g, torch.device("cpu"))


def test_every_diverging_key_is_named(monkeypatch):
    g, _ = _agree(monkeypatch, others=({"ISOEXEC_PIK_CHUNK_LAG": "2,1", "ISOEXEC_PIK_CHUNK_R": "36"},))
    with pytest.raises(RC.ConfigDiverged) as e:
        RC._agreed(g, torch.device("cpu"))
    assert "ISOEXEC_PIK_CHUNK_LAG: ranks [0] = (1, 2); ranks [1] = (2, 1)" in str(e.value)
    assert "ISOEXEC_PIK_CHUNK_R: ranks [0] = 0; ranks [1] = 36" in str(e.value)


def test_agreement_is_on_only_when_every_rank_matches_and_can(monkeypatch, capsys):
    monkeypatch.setenv("ISOEXEC_PIK_CHUNK", "1")
    g, calls = _agree(monkeypatch, others=({"ISOEXEC_PIK_CHUNK": "force"}, {}))
    assert RC._agreed(g, torch.device("cpu")) is True
    assert RC._agreed(g, torch.device("cpu")) is True and len(calls) == 1          # decided once per group
    _reset()
    g, calls = _agree(monkeypatch, others=({},), p2p=[False])                       # a rank without P2P
    assert RC._agreed(g, torch.device("cpu")) is False and len(calls) == 1
    assert "transport:p2p: ranks [0] = True, ranks [1] = False" in capsys.readouterr().out
    assert RC._agreed(g, torch.device("cpu")) is False and len(calls) == 1
    _reset()
    g, _ = _agree(monkeypatch, others=({},), devices={0: 144})                      # hardware: off, not an error
    assert RC._agreed(g, torch.device("cpu")) is False
    assert "device:sm_count: ranks [0] = 132, ranks [1] = 144" in capsys.readouterr().out
    _reset()
    monkeypatch.setenv("ISOEXEC_PIK_CHUNK", "0")                                    # off everywhere: off, silently
    g, _ = _agree(monkeypatch, others=({},))
    assert RC._agreed(g, torch.device("cpu")) is False and capsys.readouterr().out == ""


def test_no_collective_inside_a_capture(monkeypatch):
    monkeypatch.setattr(LANE, "_group_key", lambda group: (0, 1))
    monkeypatch.setattr(LANE, "_capturing", lambda: True)
    monkeypatch.setattr(RC.dist, "all_gather_into_tensor", lambda *a, **k: pytest.fail("collective in a capture"))
    g = object()
    assert RC._agreed(g, torch.device("cpu")) is None
    assert not RC._AGREED and not RC._AGREED_ID                                     # the eager call decides
    monkeypatch.setenv("ISOEXEC_PIK_CHUNK", "1")
    assert _call(g) is None


# -------------------------------------------------------------------------------------------------------- forms
def test_a_poisoned_form_poisons_the_group(monkeypatch):
    """The two forms keep separate protocol states (buffers, flags, counters, epoch) but ONE poison record."""
    monkeypatch.setenv("ISOEXEC_PIK_CHUNK", "1")
    monkeypatch.setattr(RC, "_agreed", lambda group, device: True)
    g = object()
    RC._POISON[(id(g), 0)] = ["K2 launch failed"]
    for rs in (True, False):
        with pytest.raises(RC.ProtocolPoisoned):
            _call(g, rs=rs)


@pytest.mark.parametrize("env", [{}, {"ISOEXEC_PIK_CHUNK": "1"}, {"ISOEXEC_PIK_CHUNK_SERIAL": "1"}])
def test_one_state_never_changes_its_push_flag_layout(monkeypatch, env):
    """Every call of one state (one W, one of rs / ar) must split its push flags alike: the flag index is
    (q W + p) R + b and a fold accepts any epoch >= its own, so a state that alternates between the serial (R 64) and
    the fused form (R 24) by M takes one peer's flag for another's: wrong values, then a hang. The shape tables must
    therefore never admit both forms on one (W, rs)."""
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    tables = {True: (RC.WINS_RS, RC.SERIAL_RS), False: (RC.WINS,)}
    for rs, tabs in tables.items():
        layouts: dict = {}
        for W, N, K in {shape for t in tabs for shape in t}:
            for M in range(2048, 20481, 512):
                if RC.wins(W, M, N, K, rs):
                    k = RC._knobs(W, N, 128, rs, RC._serial(W, M, N, K, rs))
                    layouts.setdefault(W, {}).setdefault((k["R"], k["role_ctas"]), []).append((M, N, K))
        assert layouts                                                          # the tables admit something
        for W, by in layouts.items():
            assert len(by) == 1, f"W {W} rs {rs}: " + "; ".join(f"(R, role CTAs) {r}: {c[:3]}" for r, c in by.items())


# ------------------------------------------------------------------------------------------------------ setup skew
def _symm_stubs(monkeypatch, skew_at):
    """Symmetric memory on the CPU; the ``skew_at``-th rendezvous from now on (None: never) is refused as a skew."""
    from torch.distributed import _symmetric_memory as symm_mem

    from isoexec.ops.collectives import symm_setup

    calls = []

    def rendezvous(t, group, *, site):
        calls.append(site)
        if len(calls) - 1 == skew_at[0]:
            raise symm_setup.SymmetricSetupSkew(site)
        return types.SimpleNamespace(get_buffer=lambda p, shape, dtype: t, barrier=lambda: None)

    monkeypatch.setattr(symm_setup, "rendezvous", rendezvous)
    monkeypatch.setattr(symm_mem, "empty", lambda *s, dtype, device: torch.empty(*s, dtype=dtype))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(RC.dist, "all_reduce", lambda *a, **k: None)
    return calls


def _cpu_state(group):
    st = RC._State.__new__(RC._State)
    st.group, st.device, st.rs, st.W, st.rank = group, "cpu", True, 2, 0
    st.cap, st.retired, st.captured, st.grows, st.refused = {}, [], False, 0, False
    st.prep, st._poison = RC._LRU(8), [None]
    return st


def test_a_setup_skew_declines_instead_of_raising(monkeypatch):
    """``SymmetricSetupSkew`` is raised on every rank of the group alike, so every rank declines the call (the next site
    runs) and keeps declining without another setup, which only its rank-uniform inputs decide."""
    monkeypatch.setattr(RC, "_agreed", lambda group, device: True)
    monkeypatch.setattr(RC, "wins", lambda *a: True)
    monkeypatch.setattr(RC, "_prepare", lambda *a, **k: dict(natural=1, n_chunks=16, R=2, CR=512))
    monkeypatch.setattr(RC, "_launch", lambda *a: pytest.fail("launched on a group with no buffers"))
    calls = _symm_stubs(monkeypatch, [0])
    g = object()
    st = RC._STATES[(id(g), 0, True)] = _cpu_state(g)
    assert _call(g) is None and _call(g) is None
    assert calls == ["pik.rp_chunk.recv"] and st.refused and RC.COUNTS["declined"] == 2
    assert not RC._FAST         # the refusal lives on the group's state, not in the per-shape cache


def test_only_the_agreed_knobs_and_tables_settle_a_shape_as_declined(monkeypatch):
    """``_FAST`` holds False only for a decline every rank derives from the agreed configuration and the shape. One that
    depends on the group (no agreement yet, the site off) or on the capture is decided again at the next call."""
    g, answer = object(), [None]
    monkeypatch.setattr(RC, "_agreed", lambda group, device: answer[0])
    for answer[0] in (None, False):
        assert _call(g) is None and not RC._FAST
    answer[0] = True
    monkeypatch.setattr(RC, "wins", lambda *a: False)
    assert _call(g) is None and list(RC._FAST.values()) == [False]
    monkeypatch.setattr(RC, "_agreed", lambda group, device: pytest.fail("a settled shape asks nothing again"))
    assert _call(g) is None
    RC.release_group(g)
    assert not RC._FAST


@pytest.mark.parametrize("skew_at", [0, 2])
@pytest.mark.parametrize("captured", [False, True])
def test_a_growth_refused_for_a_skew_keeps_the_old_buffers(monkeypatch, skew_at, captured):
    """A refused growth must not leave new local areas beside the peers' old ones: shapes that fit keep the old set."""
    from isoexec.ops.collectives.symm_setup import SymmetricSetupSkew

    at = [None]
    calls = _symm_stubs(monkeypatch, at)
    st = _cpu_state(object())
    small = dict(node=8, cnt=2, recv=8, T=4, pf=4, gf=2)
    st.ensure(small)
    st.captured = captured
    before, cap = st._buffers(), dict(st.cap)
    at[0] = len(calls) + skew_at
    with pytest.raises(SymmetricSetupSkew):
        st.ensure({k: 4 * v for k, v in small.items()})
    assert all(a is b for a, b in zip(st._buffers(), before))
    assert st.cap == cap and st.fits(small) and st.retired == [] and st.captured is captured
    at[0] = None
    st.ensure({k: 4 * v for k, v in small.items()})                 # and a growth that succeeds replaces all of them
    assert not any(a is b for a, b in zip(st._buffers(), before)) and len(st.retired) == int(captured)


# ------------------------------------------------------------------------------------------------------- caches
def test_per_shape_caches_are_bounded():
    c = RC._LRU(4)
    for i in range(10):
        c.put(i, i)
    assert list(c) == [6, 7, 8, 9]
    c.put(6, "again")                                  # refreshed: now the newest
    c.put(10, 10)
    assert list(c) == [8, 9, 6, 10]
    assert isinstance(RC._FAST, RC._LRU) and RC._FAST.cap >= 64


def test_release_group_drops_states_caches_and_references():
    g, other = object(), object()
    for grp in (g, other):
        RC._STATES[(id(grp), 0, True)] = "state"
        RC._FAST.put((id(grp), 0, 4096), ("state", "prep"))
        RC._POISON[(id(grp), 0)] = [None]
        for d in (RC._AGREED_ID, CE._AGREED_ID, LANE._KEYS):
            d[id(grp)] = (grp, True)
        CE._STATES[(id(grp), 0)] = "state"
    RC.release_group(g)
    for d in (RC._STATES, RC._FAST, RC._POISON, CE._STATES):
        assert [k for k in d if k[0] == id(g)] == [] and len(d) == 1
    for d in (RC._AGREED_ID, CE._AGREED_ID, LANE._KEYS):
        assert id(g) not in d and id(other) in d


def test_a_rebuilt_group_reads_nothing_kept_for_the_old_handle(monkeypatch):
    """A new group may get the id of one that is gone: every table keyed by the id compares the handle too."""
    old, new = object(), object()
    monkeypatch.setattr(LANE.dist, "get_process_group_ranks", lambda group: [2, 3] if group is new else [0, 1])
    LANE._KEYS[id(new)] = (old, (0, 1))
    assert LANE._group_key(new) == (2, 3) == OWNER._group_key(new)
    for mod in (RC, CE):
        mod._AGREED_ID[id(new)] = (old, False)
        monkeypatch.setitem(mod._AGREED, (0, 1), False)
        monkeypatch.setitem(mod._AGREED, (2, 3), True)
        assert mod._agreed(new, "cuda") is True and mod._AGREED_ID[id(new)] == (new, True)


class _FakePlan:
    def __init__(self, pool):
        self.pool, self.peers = pool, ["views", "views"]


def test_the_reduce_scatter_plan_memo_is_bounded_and_unbinds_replaced_pools(monkeypatch):
    monkeypatch.setattr(AR, "_RS_PLANS", {})
    monkeypatch.setattr(AR, "_RS_PLAN_CAP", 3)
    old, new = object(), object()
    g = object()
    for i in range(5):
        AR._remember_plan((id(g), (i, 8)), _FakePlan(old if i < 4 else new))
    assert [k[1][0] for k in AR._RS_PLANS] == [2, 3, 4]                              # oldest first out
    AR._unbind_plans(old)                                                           # growth replaced ``old``
    plans = list(AR._RS_PLANS.values())
    assert [p.pool for p in plans] == [None, None, new]
    assert plans[0].peers == [None, None] and plans[2].peers == ["views", "views"]
    AR._remember_plan((id(object()), (9, 8)), _FakePlan(new))
    AR.release_group(g)
    assert len(AR._RS_PLANS) == 1 and all(k[0] != id(g) for k in AR._RS_PLANS)


def test_pool_growth_unbinds_the_plans_of_the_replaced_pool(monkeypatch):
    """_get_sym_pool is where growth replaces a pool: plans of shapes that are not called again would otherwise
    keep the replaced pool (symmetric memory, plus the peers' views) alive for the life of the process."""
    monkeypatch.setattr(AR, "_RS_PLANS", {})
    monkeypatch.setattr(AR, "_capturing", lambda: False)

    class _Pool:
        def __init__(self, cap, device, group, dtype):
            self.cap = cap

    registry: dict = {}
    first = AR._get_sym_pool(registry, "k", 100, "dev", None, torch.float32, _Pool)
    AR._RS_PLANS["a"] = _FakePlan(first)
    AR._RS_PLANS["b"] = _FakePlan(first)
    second = AR._get_sym_pool(registry, "k", 1000, "dev", None, torch.float32, _Pool)
    assert second is not first and registry["k"] is second
    assert all(p.pool is None and p.peers == [None, None] for p in AR._RS_PLANS.values())
    # the next call of such a plan re-binds it to the new pool, and that is still counted as a re-bind
    assert all(p.replaced for p in AR._RS_PLANS.values())


def test_every_site_knob_is_declared_and_agreed():
    """A knob of the site is in the agreement digest AND declared in core/flags as side-local (same bits, agreed in
    the TP group): one read from the environment without both is a switch nothing accounts for."""
    import ast
    import inspect

    from isoexec.core import flags

    read = set()
    for node in ast.walk(ast.parse(inspect.getsource(RC))):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("ISOEXEC_PIK_CHUNK"):
            read.add(node.value)
    assert read == set(RC._KNOBS), (read ^ set(RC._KNOBS))
    missing = [k for k in RC._KNOBS if k not in flags.SIDE_LOCAL_SWITCHES]
    assert not missing, missing
    assert not set(RC._KNOBS) & set(flags.NUMERICS_SWITCHES)
    assert AR.ENV_PLAN_MEMO in flags.SIDE_LOCAL_SWITCHES


@pytest.mark.parametrize("lag, roles, rs, ok", [
    ("1,2", "1", False, True), ("1,2", "0", False, True), ("4096,4097", "0", False, True),
    ("4096,2", "0", True, True),       # reduce-scatter: no gather, any fold lag
    ("4096,2", "1", False, True),      # role split: the lags are not used
    ("4096,2", "0", False, False),     # unified all-reduce walk, gather before fold: every rank waits for a peer
    ("-1,2", "0", True, False),
])
def test_a_lag_that_would_deadlock_the_all_reduce_walk_is_refused(monkeypatch, lag, roles, rs, ok):
    """ISOEXEC_PIK_CHUNK_ROLES=0 with a gather lag below the fold lag hangs the all-reduce form in K2 (each rank's
    gather waits for a root its peer folds at a later step). The host refuses it before any launch."""
    monkeypatch.setenv("ISOEXEC_PIK_CHUNK_LAG", lag)
    monkeypatch.setenv("ISOEXEC_PIK_CHUNK_ROLES", roles)
    if ok:
        k = RC._knobs(2, 5120, 128, rs)
        assert (k["lag_fold"], k["lag_gather"]) == tuple(int(v) for v in lag.split(","))
    else:
        with pytest.raises(ValueError, match="ISOEXEC_PIK_CHUNK_LAG"):
            RC._knobs(2, 5120, 128, rs)
