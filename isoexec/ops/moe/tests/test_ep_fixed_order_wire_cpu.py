"""The fixed-order exchange's packed wire (``ep_fixed_order``): several per-route payloads in one all-to-all come back
with the bytes, dtypes and shapes each would have alone, for any route count (none, one, many), and the route plan's
peer counts (computed without a host sync) are the bincount of the owners."""
from __future__ import annotations

import pytest
import torch

from isoexec.ops.moe import ep_fixed_order as epf


def _bytes(t):
    return t.contiguous().reshape(-1).view(torch.uint8)


@pytest.mark.parametrize("n", [0, 1, 2, 7])
def test_wire_round_trip_keeps_every_payload_byte(n):
    g = torch.Generator().manual_seed(n)
    parts = [torch.randn(n, 6, generator=g).bfloat16(), torch.randint(-5, 9, (n,), generator=g),
             torch.randn(n, generator=g), torch.randint(0, 9, (n, 3), generator=g, dtype=torch.int32)]
    wire = epf._wire(parts)
    assert wire.dtype == torch.uint8 and wire.shape == (n, 12 + 8 + 4 + 12)
    for sent, got in zip(parts, epf._unwire(wire, parts)):
        assert got.dtype == sent.dtype and got.shape == sent.shape and got.is_contiguous()
        assert torch.equal(_bytes(got), _bytes(sent))
    one = [parts[0]]
    assert epf._wire(one) is parts[0] and epf._unwire(parts[0], one)[0] is parts[0]


def test_dispatch_all_and_ret_all_equal_separate_exchanges():
    W, T, S, H = 3, 5, 3, 4

    def body(comm):
        g = torch.Generator().manual_seed(comm.rank)
        ids = torch.randint(0, 6, (T, S), generator=g)
        ids[comm.rank % T] = 0                                 # several routes to one owner
        owner_tab = torch.tensor([0, 0, 1, 2, 2, 1])
        rt = epf._plan_routes(ids, owner_tab, comm)
        assert rt.send == torch.bincount(owner_tab[ids.reshape(-1)], minlength=W).tolist()
        x, lid, w = torch.randn(T, H, generator=g).bfloat16(), ids.reshape(-1).int(), torch.rand(T * S, generator=g)
        rows, lids, ws = epf.dispatch_all(rt, comm, x, lid, w)
        alone = [epf.dispatch_rows(rt, comm, x), *epf.dispatch(rt, comm, lid, w)]
        back = epf.ret_all(rt, comm, rows, ws)
        return [rows, lids, ws], alone, back, [epf.ret(rt, comm, rows), epf.ret(rt, comm, ws)]

    for packed, alone, back, back_alone in _run_cpu(W, body):
        for a, b in zip(packed + back, alone + back_alone):
            assert a.dtype == b.dtype and torch.equal(_bytes(a), _bytes(b))


def _run_cpu(size, fn):
    """``run_sim`` without a GPU: the same SimComm threads, no CUDA synchronization."""
    import threading

    world = epf.SimWorld(size)
    out, err = [None] * size, [None] * size

    class CpuComm(epf.SimComm):
        def _exchange(self, parts):
            w = self.world
            w.slots[self.rank] = parts
            w.barrier.wait()
            got = [w.slots[src][self.rank] for src in range(self.size)]
            w.barrier.wait()
            return got

    def body(r):
        try:
            out[r] = fn(CpuComm(world, r))
        except BaseException as exc:  # noqa: BLE001 -- re-raised below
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
    return out
