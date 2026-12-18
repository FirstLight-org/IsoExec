"""The deterministic head-dim-256 backward's side streams belong to the process, not to a host thread.

``run_iso_bwd`` runs its dK/dV and dQ passes on three side streams joined back into the caller's stream. They were
``thread_local``: every host thread that ever ran a backward created three streams and four events per device that
nothing destroyed, and a creation that failed half-way left a half-built set in use. Now one set per device is
created once, all or nothing, shared under a lock for each call's fork -> launches -> join sequence, and the
library counts the streams it has created (``iso_side_streams``).
"""

from __future__ import annotations

import threading

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires an SM90 GPU")

D = 256
SCALE = D ** -0.5


@pytest.fixture
def ops():
    from isoexec.ops.attention.gqa_sm90 import ops

    ops.require_deterministic_backward(True)
    yield ops
    ops.require_deterministic_backward(False)


def _case(lens, hq=6, hk=1, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    T = sum(lens)
    r = lambda h: torch.randn(T, h, D, device="cuda", generator=g).to(torch.bfloat16)  # noqa: E731
    cu = torch.zeros(len(lens) + 1, dtype=torch.int32, device="cuda")
    cu[1:] = torch.tensor(lens, device="cuda").cumsum(0)
    return r(hq), r(hk), r(hk), r(hq), cu, max(lens)


def _backward(ops, case):
    q, k, v, do, cu, m = case
    o, lse = ops.varlen_fwd(q, k, v, cu, cu, m, m, SCALE)
    return ops.varlen_bwd(do, q, k, v, o, lse, cu, cu, m, m, SCALE)


def _created(like):
    from isoexec.ops.attention.gqa_sm90._extension import extension

    return int(extension().iso_side_streams(like))


def test_new_host_threads_create_no_streams(ops):
    case = _case((300, 77, 513))
    ref = _backward(ops, case)
    created = _created(case[0])
    assert created >= 3 and created % 3 == 0  # three per device that has run the backward
    results = []
    for _ in range(12):  # twelve short-lived host threads, each running the backward once
        t = threading.Thread(target=lambda: results.append(_backward(ops, case)))
        t.start()
        t.join()
    torch.cuda.synchronize()
    assert _created(case[0]) == created, "a host thread created its own side streams"
    assert len(results) == 12
    for got in results:
        assert all(torch.equal(x, y) for x, y in zip(got, ref))


def test_concurrent_host_threads_share_the_streams_and_keep_the_bits(ops):
    shapes = [(6, (300, 77, 513)), (4, (1000,)), (6, (64, 65, 2000)), (12, (129, 4096))]
    cases = [_case(lens, hq, seed=i) for i, (hq, lens) in enumerate(shapes)]
    refs = [_backward(ops, c) for c in cases]
    created = _created(cases[0][0])
    errors, start = [], threading.Barrier(len(cases))

    def worker(i):
        try:
            start.wait()
            for _ in range(25):
                got = _backward(ops, cases[i])
                if not all(torch.equal(x, y) for x, y in zip(got, refs[i])):
                    errors.append(f"thread {i}: a concurrent backward changed bits")
                    return
        except Exception as exc:  # noqa: BLE001
            errors.append(f"thread {i}: {exc!r}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(cases))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    torch.cuda.synchronize()
    assert not errors, errors
    assert _created(cases[0][0]) == created
