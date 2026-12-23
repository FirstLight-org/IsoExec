"""Class verdicts of the owner and legacy paths are scoped to the group that agreed them.

A verdict is the outcome of a group collective (legacy reference + trial run + ``_agree``). Keyed by the class
alone, a rank in two groups of the same size (overlapping groups, or a group rebuilt with another membership)
skips the admission that its peers in the second group enter: a hang, or ranks of one group on different paths.
Here the collectives are stubbed: what is checked is that a class admitted for group A is NOT a hit for group B
(same class, same world) on the same rank, and that it IS a hit for A again.
"""

from __future__ import annotations

import importlib

import pytest

torch = pytest.importorskip("torch")

PIK = importlib.import_module("isoexec.ops.collectives.pik_bootstrap").ensure_pik()
OWNER = importlib.import_module("pik.owner")
AR = importlib.import_module("pik.allreduce")

A = ((0, 1), "cuda:1")
B = ((1, 2), "cuda:1")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    OWNER._ADMIT.clear()
    monkeypatch.setattr(AR, "_agree", lambda ok, group, device: ok)
    monkeypatch.setattr(OWNER, "_say", lambda *a, **k: None)
    monkeypatch.setattr(OWNER, "_capturing", lambda: False)
    yield
    OWNER._ADMIT.clear()


class _Bufs:
    world = 2


@pytest.mark.parametrize("path", ["vec", "fused", "root_cast"])
def test_legacy_admission_enters_each_group_once(monkeypatch, path):
    """Rank 1 has already used A. On B it must still enter exactly the same collectives as rank 2."""
    from types import SimpleNamespace

    entered = []
    a, b = A[0], B[0]
    monkeypatch.setattr(AR, "dist", SimpleNamespace(
        is_initialized=lambda: True, get_world_size=len, get_process_group_ranks=list))
    monkeypatch.setattr(AR, "_capturing", lambda: False)
    monkeypatch.setattr(AR, "_fused_group_on", lambda group, device: True)
    monkeypatch.setattr(AR, "_ROOT_CAST_ON", True)
    monkeypatch.setattr(AR, "_ar_vec", lambda: 4)
    monkeypatch.setattr(AR, "_p2p_unfused", lambda x, *args, **kw: x)
    monkeypatch.setattr(AR, "_p2p_fused", lambda x, *args: x)
    monkeypatch.setattr(AR, "tree_all_reduce", lambda x, group, root_dtype=None: x.to(root_dtype or x.dtype))
    for prefix in ("_VEC", "_FUSED", "_ROOT_CAST"):
        monkeypatch.setattr(AR, prefix + "_ADMIT", {})
        monkeypatch.setattr(AR, prefix + "_COUNTS", getattr(AR, prefix + "_COUNTS").copy())

    def agree(ok, group, device):
        assert ok
        entered.append(group)
        return True

    monkeypatch.setattr(AR, "_agree", agree)
    x = torch.arange(8, dtype=torch.float32)
    for group in (a, b, a, b):
        if path == "vec":
            assert AR._vec_resolved(2, x.numel(), x.dtype, x.dtype, False, x, group, None) == 4
        elif path == "fused":
            assert torch.equal(AR._tree_all_reduce_p2p(x, group, None), x)
        else:
            assert torch.equal(AR.tree_all_reduce_rounded(x, group), x.bfloat16())
    assert entered == [a, b]


def test_fused_barrier_uses_the_current_groups_peers(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(AR, "_FLAGS", {})
    monkeypatch.setattr(AR, "_capturing", lambda: False)
    monkeypatch.setattr(AR, "dist", SimpleNamespace(
        is_initialized=lambda: True, get_world_size=len, get_process_group_ranks=list))
    monkeypatch.setattr(AR, "_FlagPool", lambda nb, device, group: SimpleNamespace(nb=nb, peers=group))
    first = AR._flag_pool(8, "cuda:1", A[0])
    assert AR._flag_pool(8, "cuda:1", B[0]).peers == B[0]
    assert AR._flag_pool(8, "cuda:1", A[0]) is first


def _flat_cfg(scope):
    cfg = OWNER._FlatCfg(True, 1 << 20, 1 << 14, 8, 512, 0, True, _Bufs())
    cfg.scope = scope
    return cfg


def test_flat_verdict_is_per_group():
    entered = []

    def run():
        entered.append("run")
        return torch.zeros(8)

    def ref():
        entered.append("ref")
        return torch.zeros(8)

    for scope in (A, B, A):
        cfg = _flat_cfg(scope)
        key = OWNER._flat_key(cfg, 2, 1, torch.float32, torch.bfloat16, 2, False)
        assert OWNER._flat_verdict(key, run, ref, None, "cpu") is True
    # A admitted (ref + run), B admitted on its own (ref + run), A again: a hit, no collective
    assert entered == ["ref", "run", "ref", "run"], entered


def test_owner_class_key_is_per_group():
    sa = OWNER._State(True, "p2p", 1 << 18, 32, p2p=object())
    sb = OWNER._State(True, "p2p", 1 << 18, 32, p2p=object())
    sa.scope, sb.scope = A, B
    ka = OWNER._class_key(sa, 2, 1, torch.float32, torch.bfloat16, 2, 4)
    kb = OWNER._class_key(sb, 2, 1, torch.float32, torch.bfloat16, 2, 4)
    assert ka != kb
    OWNER._ADMIT[ka] = True
    assert OWNER._ADMIT.get(kb) is None


def test_lamport_key_is_per_group():
    class _LB:
        world = 2

    keys = []
    for scope in (A, B):
        cfg = OWNER._LamportCfg(True, False, 1 << 20, 8, 1 << 14, True, _LB())
        cfg.scope = scope
        keys.append(OWNER._lamport_key(cfg, torch.zeros(1, 4, 8), torch.bfloat16, 1, None, None))
    assert keys[0] != keys[1]


def test_nccl_shadow_keeps_scope():
    pipe = importlib.import_module("pik.pipeline")
    st = OWNER._State(True, "p2p", 1 << 18, 32, p2p=object())
    st.scope, st.p2p_max_bytes = A, 1024
    sh = pipe.pick_state(st, 1 << 20)
    assert sh is not st and sh.scope == A and sh.transport == "nccl"


def test_a_state_without_scope_is_refused_not_aliased():
    """A None prefix would silently put every group back into one class-keyed table."""
    st = OWNER._State(True, "p2p", 1 << 18, 32, p2p=object())
    with pytest.raises(RuntimeError, match="no group scope"):
        OWNER._class_key(st, 2, 1, torch.float32, torch.bfloat16, 2, 4)
    with pytest.raises(RuntimeError, match="no group scope"):
        OWNER._flat_key(OWNER._FlatCfg(True, 1 << 20, 1 << 14, 8, 512, 0, True, _Bufs()), 2, 1, torch.float32,
                        torch.bfloat16, 2, False)


def test_state_sets_the_scope_from_the_group_and_device(monkeypatch):
    """owner.state(): the scope is the (group ranks, device) key the state is stored under, on every transport."""
    import types

    fake = types.SimpleNamespace(
        is_initialized=lambda: True, get_world_size=lambda group=None: 2, get_rank=lambda group=None: 1,
        all_gather_into_tensor=lambda out, t, group=None: out.copy_(t.expand_as(out)),
        get_process_group_ranks=lambda g: list(g))
    monkeypatch.setattr(OWNER, "dist", fake)
    monkeypatch.setattr(AR, "p2p_available", lambda group: False)
    monkeypatch.setattr(torch, "tensor", lambda data, dtype=None, device=None, _t=torch.tensor: _t(data, dtype=dtype))
    monkeypatch.setattr(torch, "empty", lambda shape, dtype=None, device=None, _e=torch.empty: _e(shape, dtype=dtype))
    saved = dict(OWNER._STATES)
    OWNER._STATES.clear()
    try:
        sa = OWNER.state((0, 1), "cuda:1")
        sb = OWNER.state((1, 2), "cuda:1")
        assert sa is not None and sb is not None and sa is not sb
        assert sa.scope == ((0, 1), "cuda:1") and sb.scope == ((1, 2), "cuda:1")
        assert OWNER.state((0, 1), "cuda:1") is sa
        ka = OWNER._class_key(sa, 2, 1, torch.float32, torch.bfloat16, 2, 4)
        assert ka != OWNER._class_key(sb, 2, 1, torch.float32, torch.bfloat16, 2, 4)
    finally:
        OWNER._STATES.clear()
        OWNER._STATES.update(saved)
