"""The flat owner kernel's generation buffers (2 x 3 x 16 MiB symmetric by default) are allocated on the first call
the kernel actually serves, not when the group's flat configuration is agreed: a reduce-scatter above the agreed
ceiling (every SP reduce-scatter of a large-M trainer) never allocates them. Collectives are stubbed (CPU)."""

from __future__ import annotations

import importlib
import types

import pytest

torch = pytest.importorskip("torch")

PIK = importlib.import_module("isoexec.ops.collectives.pik_bootstrap").ensure_pik()
OWNER = importlib.import_module("pik.owner")
AR = importlib.import_module("pik.allreduce")

WORLD = 4


class _Bufs:
    allocated = 0

    def __init__(self, group, device, gen):
        type(self).allocated += 1
        self.gen1 = self.gen2 = -(-int(gen) // 16) * 16
        self.world, self.rank, self.mc1, self.mc2 = WORLD, 1, 0, 0

    def connect(self):
        pass


class _Partial:
    """What flat_reduce_scatter reads of a CUDA partial [M, N] fp32."""

    def __init__(self, M, N):
        self.shape, self.is_cuda, self.device, self.dtype = (M, N), True, "cpu", torch.float32

    def dim(self):
        return 2

    def is_contiguous(self):
        return True

    def numel(self):
        return self.shape[0] * self.shape[1]

    def data_ptr(self):
        return 1 << 20

    def element_size(self):
        return 4


@pytest.fixture
def flat(monkeypatch):
    fake = types.SimpleNamespace(
        get_world_size=lambda group=None: WORLD,
        get_rank=lambda group=None: 1,
        all_gather_into_tensor=lambda out, t, group=None: out.copy_(t.expand_as(out)),
        get_process_group_ranks=lambda g: list(range(WORLD)),
    )
    monkeypatch.setattr(OWNER, "dist", fake)
    monkeypatch.setattr(OWNER, "_capturing", lambda: False)
    monkeypatch.setattr(OWNER, "_say", lambda *a, **k: None)
    monkeypatch.setattr(OWNER, "_sm_count", lambda d: 132)
    monkeypatch.setattr(OWNER, "_fext", lambda: object())
    monkeypatch.setattr(OWNER, "_FlatBuffers", _Bufs)
    monkeypatch.setattr(OWNER, "flat_enabled", lambda: True)
    monkeypatch.setattr(AR, "_agree", lambda ok, group, device: ok)
    seen = []
    monkeypatch.setattr(OWNER, "_flat_verdict", lambda key, run, ref, group, device: seen.append(key) or False)
    _Bufs.allocated = 0
    st = OWNER._State(True, "p2p", 1 << 18, 32, p2p=object())
    st.scope = (tuple(range(WORLD)), "cpu")
    return st, seen


def test_agreeing_the_config_allocates_nothing(flat):
    st, _ = flat
    cfg = OWNER.flat_state(st, None, "cpu")
    assert cfg is not None and cfg.on and cfg.bufs is None
    assert _Bufs.allocated == 0


def test_reduce_scatter_above_ceiling_allocates_nothing(flat):
    st, seen = flat
    cfg = OWNER.flat_state(st, None, "cpu")
    big = _Partial(4096, 5120)  # 80 MiB fp32 >= the TP4 ceiling (4 MiB)
    assert big.numel() * 4 >= cfg.rs_max
    assert OWNER.flat_reduce_scatter(big, None, torch.bfloat16, st=st) is None
    assert _Bufs.allocated == 0 and not seen


def test_first_served_call_allocates_once(flat):
    st, seen = flat
    cfg = OWNER.flat_state(st, None, "cpu")
    small = _Partial(64, 1024)
    OWNER.flat_reduce_scatter(small, None, torch.bfloat16, st=st)
    OWNER.flat_reduce_scatter(small, None, torch.bfloat16, st=st)
    assert _Bufs.allocated == 1 and cfg.bufs is not None and len(seen) == 2


def test_capture_before_allocation_declines(flat, monkeypatch):
    st, seen = flat
    OWNER.flat_state(st, None, "cpu")
    monkeypatch.setattr(OWNER, "_capturing", lambda: True)
    assert OWNER.flat_reduce_scatter(_Partial(64, 1024), None, torch.bfloat16, st=st) is None
    assert _Bufs.allocated == 0 and not seen


class _Skewed(_Partial):
    """One rank's operand with a rank-local layout: non-contiguous and / or not 16-byte aligned."""

    def __init__(self, M, N, contiguous, ptr):
        super().__init__(M, N)
        self._c, self._p, self.clones = contiguous, ptr, 0

    def is_contiguous(self):
        return self._c

    def data_ptr(self):
        return self._p

    def clone(self, memory_format=None):
        assert memory_format is torch.contiguous_format
        self.clones += 1
        return _Partial(*self.shape)


@pytest.mark.parametrize("contiguous,ptr", [(False, 1 << 20), (True, (1 << 20) + 4), (False, (1 << 20) + 8)])
def test_a_rank_local_layout_does_not_decline_alone(flat, contiguous, ptr):
    """Serving is collective (buffers, admission, the kernel's protocol): a rank whose operand is non-contiguous or
    misaligned copies it and stays in the call. Returning None alone would skip the collectives its peers enter."""
    st, seen = flat
    OWNER.FLAT_COUNTS["copied"] = 0
    skew = _Skewed(64, 1024, contiguous, ptr)
    OWNER.flat_reduce_scatter(skew, None, torch.bfloat16, st=st)
    assert _Bufs.allocated == 1 and len(seen) == 1, "the rank left the collective on a rank-local layout"
    assert skew.clones == 1 and OWNER.FLAT_COUNTS["copied"] == 1


def test_a_declined_call_copies_nothing(flat):
    st, seen = flat
    skew = _Skewed(4096, 5120, False, (1 << 20) + 4)          # above the ceiling: declined on the shape alone
    assert OWNER.flat_reduce_scatter(skew, None, torch.bfloat16, st=st) is None
    assert skew.clones == 0 and _Bufs.allocated == 0 and not seen


def test_all_reduce_layout_does_not_decline_alone(flat, monkeypatch):
    st, seen = flat
    monkeypatch.setattr(OWNER, "_flat_operand", lambda t: seen.append("operand") or t)
    staged = types.SimpleNamespace(shape=(1, 64, 1024), device="cpu",
                                   reshape=lambda *a: _Skewed(1, 64 * 1024, True, (1 << 20) + 4))
    OWNER.flat_all_reduce(staged, None, torch.bfloat16, st=st)
    assert seen[0] == "operand" and len(seen) == 2 and _Bufs.allocated == 1


def test_lamport_non_contiguous_planes_stay_in_the_call(monkeypatch):
    class _LB:
        world = 2

    cfg = OWNER._LamportCfg(True, False, 1 << 20, 8, 1 << 14, True, _LB())
    st = OWNER._State(True, "p2p", 1 << 18, 32, p2p=object())
    st.lamport = cfg
    ran = []
    monkeypatch.setattr(OWNER, "_lamport_mode", lambda *a: 1)
    monkeypatch.setattr(OWNER, "_lamport_verdict", lambda cfg, st, staged, *a, **k: staged.is_contiguous())
    monkeypatch.setattr(OWNER, "_run_lamport", lambda cfg, staged, *a, **k: (ran.append(staged) or staged, None))
    planes = torch.arange(2 * 4 * 16, dtype=torch.float32).view(2, 4, 16)[:, :, ::2]
    assert not planes.is_contiguous()
    got = OWNER.lamport_all_reduce(planes, None, torch.bfloat16, st=st)
    assert got is not None and ran and ran[0].is_contiguous() and torch.equal(ran[0], planes)


@pytest.mark.parametrize("who", ["this rank", "a peer"])
def test_a_failed_allocation_turns_flat_off_for_the_group_once(flat, monkeypatch, who):
    """One attempt, agreed across the group: afterwards flat_state() is None (no collective, no retry per call)."""
    st, seen = flat
    attempts, agrees = [], []

    class _Failing(_Bufs):
        def __init__(self, group, device, gen):
            attempts.append(1)
            if who == "this rank":
                raise RuntimeError("out of memory")
            super().__init__(group, device, gen)

    peer_fails = []

    def agree(ok, group, device):
        agrees.append(ok)
        return ok and not peer_fails           # a peer's failure arrives through the agreement

    monkeypatch.setattr(OWNER, "_FlatBuffers", _Failing)
    monkeypatch.setattr(AR, "_agree", agree)
    cfg = OWNER.flat_state(st, None, "cpu")
    assert cfg is not None
    n_agree = len(agrees)
    if who == "a peer":
        peer_fails.append(1)                   # the peer's buffer allocation fails, not its configuration
    small = _Partial(64, 1024)
    assert OWNER.flat_reduce_scatter(small, None, torch.bfloat16, st=st) is None
    assert len(attempts) == 1 and len(agrees) == n_agree + 1 and not seen
    assert cfg.on is False and cfg.bufs is None and OWNER.flat_state(st, None, "cpu") is None
    for _ in range(3):
        assert OWNER.flat_reduce_scatter(small, None, torch.bfloat16, st=st) is None
    assert len(attempts) == 1 and len(agrees) == n_agree + 1, "retried / re-agreed on a later call"
