"""CPU contract of the low-bit fixed-order exchange (``ep_lowbit``), without the kernel:

* ``combine`` (on the host: ``combine_statement``) is MegaMoE's canonical combine as ``lowbit_reference.combine``
  states it, bit for bit, including slot orders, skipped slots, subnormal products and sums (FTZ), signed zeros and
  FP32 midpoints of the FMA (the device kernel ``moe_sm100.combine_lowbit``: ``test_lowbit_combine_gpu.py``);
* the exchange (dynamic host-counted routes and static-capacity routes) delivers every route's row to its expert's
  owner and every expert output back to its (token, slot): with a stand-in expert program (``routed_outputs`` /
  ``shared_outputs`` replaced by a row-local function of (row, global expert id)), every rank's output is the
  single-rank combine of the same values, at EP 2 and 3, with ragged, empty and skewed homes and padding rows routed
  nowhere; ``with_slots`` returns each slot's expert output.
The GPU gate (``_lowbit_fixed_order_child.py``) runs the real kernel."""
from __future__ import annotations

import threading
from types import SimpleNamespace as NS

import pytest
import torch

from isoexec.ops.moe import ep_fixed_order as epf
from isoexec.ops.moe.deepseek_v41_sm100 import ep_lowbit
from isoexec.ops.moe.deepseek_v41_sm100 import lowbit_reference as ref
from isoexec.ops.moe.deepseek_v41_sm100 import mega_lowbit as ml

H = 64


def _bits(t):
    return t.contiguous().view(torch.int16)


# ---------------------------------------------------------------------------------------------------------- combine
def test_combine_is_the_reference_statement():
    g = torch.Generator().manual_seed(3)
    T, k = 37, 6
    ids = torch.stack([torch.randperm(40, generator=g)[:k] for _ in range(T)])
    ids[3, :] = -1                                          # a padding row: shared only
    ids[5, 2] = ids[5, 4] = -1
    w = (torch.rand(T, k, generator=g) * 1.5 + 0.05)
    y = (torch.randn(T, k, H, generator=g) * 4).bfloat16()
    shared = (torch.randn(T, H, generator=g)).bfloat16()
    # adversarial values: subnormal BF16 inputs and products, signed zeros, cancellation to zero, large magnitudes
    y[0, :, :8] = torch.tensor([1e-39, -1e-39, 0.0, -0.0, 3e38, -3e38, 1e-38, 2.0 ** -126]).bfloat16()
    w[0, :] = torch.tensor([0.5, 1e-3, 1.0, 1.0, 1e-30, 1.25])
    y[1, 1] = -y[1, 0]
    w[1, 1] = w[1, 0]
    shared[2, :4] = torch.tensor([-0.0, 0.0, -0.0, 1e-40]).bfloat16()
    rows = y.reshape(T * k, H)
    index = torch.arange(T * k, dtype=torch.int32).view(T, k)
    got = ep_lowbit.combine_statement(ids, w, rows, index, shared, block=8)
    want = ref.combine(ids, w, y.float(), shared.float()).bfloat16()
    assert torch.equal(_bits(got), _bits(want))
    perm = torch.argsort(torch.rand(T, k, generator=g), dim=1)          # slot order never orders sums
    got2 = ep_lowbit.combine(ids.gather(1, perm), w.gather(1, perm), rows, index.gather(1, perm), shared)
    assert torch.equal(_bits(got2), _bits(want))


def test_combine_fma_is_one_rounding():
    """A routed sum whose exact value sits above an FP32 midpoint by less than FP64 resolves: the kernel's single
    rounding (``fma.rn.ftz``) and the double-rounded FP64 sum differ, visibly after BF16. Slot 0: acc = 1 + 2^-8;
    slot 1: w * y = 2^-24 + 2^-54 exactly (an FP32 weight times a BF16 value: 5237765 * 205 = 2^30 + 1)."""
    w = torch.tensor([[1.0 + 2.0 ** -8, 5237765 * 2.0 ** -22]])
    rows = torch.zeros(2, H)
    rows[0, 0], rows[1, 0] = 1.0, 205 * 2.0 ** -32
    assert rows.bfloat16().float().equal(rows) and w.double().float().equal(w)
    double = (w[0, 1].double() * rows[1, 0].double() + (1.0 + 2.0 ** -8)).float()
    assert double.bfloat16().item() == 1.0                                       # ties twice, to even
    got = ep_lowbit.combine(torch.tensor([[0, 1]]), w, rows.bfloat16(), torch.tensor([[0, 1]], dtype=torch.int32),
                            torch.zeros(1, H).bfloat16())
    assert got[0, 0].item() == 1.0 + 2.0 ** -7


# ---------------------------------------------------------------------------------------------- simulated EP world
class _CpuComm(epf.SimComm):
    def _exchange(self, parts):
        w = self.world
        w.slots[self.rank] = parts
        w.barrier.wait()
        got = [w.slots[src][self.rank] for src in range(self.size)]
        w.barrier.wait()
        return got


def _run(size, fn):
    world = epf.SimWorld(size)
    out, err = [None] * size, [None] * size

    def body(r):
        try:
            out[r] = fn(_CpuComm(world, r))
        except BaseException as exc:  # noqa: BLE001
            err[r] = exc
            world.barrier.abort()

    threads = [threading.Thread(target=body, args=(r,)) for r in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for e in err:
        if e is not None and not isinstance(e, threading.BrokenBarrierError):
            raise e
    for e in err:
        if e is not None:
            raise e
    return out


def _expert(x, e):
    """Stand-in routed expert program: row-local, a function of (row, global expert id); id < 0 -> NaN (must never be
    read)."""
    e = e.view(-1, 1)
    y = x.float() * (1.0 + 0.03 * e.float()) + 0.001 * e.float()
    return torch.where(e >= 0, y, torch.full_like(y, float("nan"))).bfloat16()


def _shared(x):
    return (x.float() * 0.5 - 0.25).bfloat16()


@pytest.fixture
def stand_in(monkeypatch):
    def routed(ws, x, lids, packed, *, limit, routed_act="native"):
        return _expert(x, torch.where(lids >= 0, lids.long() + ws.first, lids.long()))

    def shared(ws, x, packed, *, limit, routed_act="native"):
        return _shared(x)

    monkeypatch.setattr(ep_lowbit, "routed_outputs", routed)
    monkeypatch.setattr(ep_lowbit, "shared_outputs", shared)


def _reference(x, ids, w, k):
    T = x.shape[0]
    y = torch.zeros(T, k, H)
    for s in range(k):
        y[:, s] = _expert(x, ids[:, s].long()).float()
    return ref.combine(ids[:, :k].long(), w[:, :k], torch.nan_to_num(y), _shared(x).float()).bfloat16()


def _fixed_order(comm, E, k):
    emap = epf.ExpertMap.contiguous(E, comm.size)
    n = E // comm.size
    ws = NS(E=n, hidden=H, first=comm.rank * n)
    return ep_lowbit.FixedOrder(comm, emap, k, ws, ws)


PACKED = ml.Packed(None, None, None, None)


@pytest.mark.parametrize("world", [2, 3])
@pytest.mark.parametrize("static", [False, True])
def test_exchange_delivers_every_route_and_returns_every_output(stand_in, world, static):
    E, k = 24, 6
    g = torch.Generator().manual_seed(world * 10 + static)
    homes = [5, 0, 17][:world] if world == 3 else [9, 0]           # ragged homes, a rank with no tokens
    xs = [(torch.randn(T, H, generator=g) * 2).bfloat16() for T in homes]
    tables = []
    for r, T in enumerate(homes):
        ids = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)]).to(torch.int32) if T else \
            torch.empty((0, k + 1), dtype=torch.int32)
        if T:
            if r == 0:
                ids[:, :] = torch.arange(E - k, E, dtype=torch.int32)    # skewed: every route to the last rank
            ids = torch.cat((ids, torch.full((T, 1), E, dtype=torch.int32)), 1)    # the shared column, as the router
            ids[T - 1, :k] = -1                                    # a padding row: routed nowhere
        w = (torch.rand(ids.shape[0], k + 1, generator=g) + 0.1)
        tables.append((ids, w))
    cap = max(homes)

    def fn(comm):
        r = comm.rank
        x, (ids, w) = xs[r], tables[r]
        comm.static_routes = static
        fo = _fixed_order(comm, E, k)
        T = x.shape[0]
        if static:                                                 # the bucket's padded rows, routed nowhere
            pad = cap - T
            x = torch.cat((x, torch.zeros(pad, H, dtype=x.dtype)), 0)
            ids = torch.cat((ids, torch.full((pad, k + 1), -1, dtype=torch.int32)), 0)
            w = torch.cat((w, torch.zeros(pad, k + 1)), 0)
        y, ye = ep_lowbit.experts(fo, x, ids if ids.shape[0] else None, w if w.shape[0] else None, PACKED, limit=10.0,
                                  with_slots=True)
        return y[:T], ye[:, :T]

    out = _run(world, fn)
    for r in range(world):
        y, ye = out[r]
        ids, w = tables[r]
        want = _reference(xs[r], ids, w, k) if homes[r] else torch.empty(0, H, dtype=torch.bfloat16)
        assert torch.equal(_bits(y), _bits(want)), r
        for s in range(k):
            live = ids[:, s] >= 0 if homes[r] else torch.zeros(0, dtype=torch.bool)
            assert torch.equal(_bits(ye[s][live]), _bits(_expert(xs[r][live], ids[live, s].long()))), (r, s)


def test_transport_checks_its_group():
    comm = NS(rank=0, size=2)
    emap = epf.ExpertMap.contiguous(24, 2)
    ws = NS(E=12, hidden=H)
    fo = ep_lowbit.FixedOrder(comm, emap, 6, ws, ws)
    assert (fo.world, fo.rank, fo.hidden) == (2, 0, H)
    with pytest.raises(ValueError, match="BF16 rows"):
        ep_lowbit.experts(fo, torch.zeros(2, H), None, None, PACKED, limit=10.0)
    with pytest.raises(TypeError, match="Packed"):
        ep_lowbit.experts(fo, torch.zeros(2, H, dtype=torch.bfloat16), None, None, object(), limit=10.0)
    bad = ep_lowbit.FixedOrder(comm, epf.ExpertMap.contiguous(24, 3), 6, ws, ws)
    with pytest.raises(ValueError, match="EP group"):
        ep_lowbit.experts(bad, torch.zeros(2, H, dtype=torch.bfloat16), None, None, PACKED, limit=10.0)
