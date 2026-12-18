"""GPU regression legs for pik.rp_chunk's state lifetime and group agreement.

    lifetime  A captured graph keeps its buffers: capture a small M, grow the state with a larger eager M, then
              replay the small graph (its output must still equal the TP1 root, and tensors allocated after the
              growth -- which reuse the freed blocks when the old buffers were freed -- must stay untouched); then
              capture the large M and interleave both graphs with eager calls. Both forms (reduce-scatter and
              all-reduce), every output compared bit for bit against the TP1 root. When the captured buffers did
              NOT survive the growth the leg fails without replaying (a replay would write freed memory).
    forms     The all-reduce and the reduce-scatter form never share protocol state on one group (separate buffers,
              flags, counters and epoch), and back-to-back RS -> AR with a skewed (slow) owner gives the TP1 bits
              at both epoch parities of the reduce-scatter (on one shared recv the all-reduce's pushes land in the
              half the slow owner still folds when the reduce-scatter's epoch is even). A failed launch of one
              form poisons the other too.
    layout    One rank passes a non-contiguous activation, the others contiguous: every rank must still take the
              site (no rank-local decline, no hang) and produce the TP1 bits.
    config    One rank's ISOEXEC_PIK_CHUNK_MIN_M differs from process start: every rank raises ConfigDiverged naming
              the key and that rank (no hang, no launch), and again on the next call without another collective.
    mode      One rank runs auto, the others force (ISOEXEC_PIK_CHUNK unset / 1): the same, for the mode.
    diverge   Every knob of the site in turn (and a shape table): the last rank resolves another value, the group
              agreement (a real all-gather) raises ConfigDiverged on EVERY rank naming exactly that key and that
              rank; equal settings spelled differently agree. Afterwards, with one configuration again, the site
              runs and gives the TP1 bits.
    caches    Many distinct M: the per-shape caches stay bounded (evicted entries are re-derived, same bits);
              release_group drops the group's states and caches.
    plans     allreduce.tree_reduce_scatter's plan memo over many growing shapes: bounded, no plan keeps a staging
              pool that growth replaced alive, release_group drops the group's plans; bits equal the NCCL path's.

    skew      The last rank has made one symmetric setup its peers were not in. The growth of a live state and the
              other form's first setup are then refused on every rank: every rank declines those calls together, the
              row-parallel site still gives the TP1 bits, and the shapes that fit the old buffers stay fused.

    python isoexec/ops/collectives/tests/pik_rp_chunk_graph_gpu.py --world 2 --leg lifetime
"""
from __future__ import annotations

import argparse
import os
import socket
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, *[".."] * 4))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

BF16, FP32 = torch.bfloat16, torch.float32
LEGS = ("lifetime", "forms", "layout", "config", "mode", "diverge", "caches", "plans", "skew")


def _bits(t):
    return t.contiguous().view(torch.int16)


def _operands(M, N, K, dev, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    w = torch.randn(N, K, device=dev, generator=g).to(BF16)
    x = torch.randn(M, K, device=dev, generator=g)
    x *= torch.exp2(torch.randint(-6, 7, (M, 1), generator=g, device=dev).float())
    return x.to(BF16), w


class _Case:
    """One row-parallel call: this rank's K slice of x and w, the plan and this rank's expected TP1 rows."""

    def __init__(self, pik, tp_tree, row_parallel_linear, M, N, K, rank, world, dev, seed, rs):
        x, w = _operands(M, N, K, dev, seed)
        kl = K // world
        self.xs = x[:, rank * kl:(rank + 1) * kl].contiguous()
        self.ws = w[:, rank * kl:(rank + 1) * kl].contiguous()
        self.plan = tp_tree.site_plan(pik.ReductionPlan(num_leaves=8, leaf_dtype=FP32), K, N)
        ref = row_parallel_linear(x, w, plan=self.plan, tp_size=1, tp_rank=0, k_full=K, out_dtype=BF16)
        self.ref = (ref[rank * (M // world):(rank + 1) * (M // world)] if rs else ref).clone()
        self.M, self.N, self.K, self.rs = M, N, K, rs


def _call(ce, c, world, group, mode=0, x=None):
    x = c.xs if x is None else x
    if c.rs:
        return ce.row_parallel_rs(x, c.ws, plan=c.plan, tp_size=world, group=group, out_dtype=BF16, mode=mode)
    return ce.row_parallel(x, c.ws, plan=c.plan, tp_size=world, group=group, bias=None, out_dtype=BF16, mode=mode)


def _check(fails, what, got, c):
    if got is None:
        fails.append(f"{what}: the site declined")
        return
    d = int((_bits(got) != _bits(c.ref)).sum())
    if d:
        fails.append(f"{what}: {d} elements differ from the TP1 root")


def _state(ce, group, dev, rs):
    return ce._STATES.get((id(group), dev.index, rs)) or ce._STATES.get((id(group), dev.index))


def _leg_lifetime(ce, mk, world, group, dev, fails):
    import weakref

    N, K = 2048, 4096
    for rs in (True, False):
        tag = "rs" if rs else "ar"
        small, big = mk(4096, N, K, 100, rs), mk(8192, N, K, 101, rs)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                _check(fails, f"{tag} warm small", _call(ce, small, world, group), small)
            g1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g1, stream=s):
                o1 = _call(ce, small, world, group)
            g1.replay()
        torch.cuda.synchronize()
        _check(fails, f"{tag} small graph, first replay", o1, small)
        st = _state(ce, group, dev, rs)
        names = ("node", "cnt", "recv", "T", "pf", "gf")
        held = {n: weakref.ref(getattr(st, n)) for n in names}          # the buffers the graph captured
        old = [(n, getattr(st, n).numel(), getattr(st, n).dtype) for n in ("node", "cnt")]
        with torch.cuda.stream(s):
            _check(fails, f"{tag} big eager (grows)", _call(ce, big, world, group), big)
        torch.cuda.synchronize()
        import gc

        gc.collect()
        dead = [n for n in names if held[n]() is None]
        # every rank decides the same way whether the replay is safe (a replay is a collective of K2 kernels)
        flag = torch.tensor([len(dead)], device=dev)
        dist.all_reduce(flag, group=group)
        if dead:
            fails.append(f"{tag}: the growth freed buffers a live graph captured ({', '.join(dead)}); not replaying")
        if int(flag.item()):
            del g1
            continue
        # allocations after the growth: with the old local buffers freed they would reuse those blocks
        fill = [torch.full((n,), 7, dtype=dt, device=dev) for _, n, dt in old]
        torch.cuda.synchronize()
        dist.barrier()
        with torch.cuda.stream(s):
            g1.replay()
        torch.cuda.synchronize()
        _check(fails, f"{tag} small graph replayed after the growth", o1, small)
        for (name, _, _), f in zip(old, fill):
            if not bool((f == 7).all()):
                fails.append(f"{tag}: the small graph's replay wrote into memory freed at the growth ({name})")
        if len(st.retired) != 1:
            fails.append(f"{tag}: {len(st.retired)} retired buffer sets after one growth past a capture (want 1)")
        with torch.cuda.stream(s):
            g2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g2, stream=s):
                o2 = _call(ce, big, world, group)
        torch.cuda.synchronize()
        # interleave both graphs with eager calls of both sizes
        for step, what in enumerate(("g1", "g2", "e-small", "g1", "g1", "e-big", "g2", "g2", "g1", "e-small", "g2")):
            with torch.cuda.stream(s):
                if what == "g1":
                    g1.replay()
                    got, c = o1, small
                elif what == "g2":
                    g2.replay()
                    got, c = o2, big
                else:
                    c = small if what == "e-small" else big
                    got = _call(ce, c, world, group)
            torch.cuda.synchronize()
            _check(fails, f"{tag} interleave step {step} ({what})", got, c)
        # a third size past the second capture: one more retired set, both graphs still exact
        huge = mk(12288, N, K, 102, rs)
        with torch.cuda.stream(s):
            _check(fails, f"{tag} huge eager (grows past the second capture)", _call(ce, huge, world, group), huge)
            g1.replay()
            g2.replay()
        torch.cuda.synchronize()
        _check(fails, f"{tag} small graph after the second growth", o1, small)
        _check(fails, f"{tag} big graph after the second growth", o2, big)
        if len(st.retired) != 2:
            fails.append(f"{tag}: {len(st.retired)} retired buffer sets after two growths past captures (want 2)")
        # growth with no capture in between frees as before (nothing retired)
        huger = mk(14336, N, K, 103, rs)
        with torch.cuda.stream(s):
            _check(fails, f"{tag} eager growth with no capture since the last one", _call(ce, huger, world, group),
                   huger)
        torch.cuda.synchronize()
        if len(st.retired) != 2:
            fails.append(f"{tag}: an uncaptured buffer set was retired ({len(st.retired)} sets)")
        del g1, g2


def _leg_forms(ce, mk, world, group, dev, fails, sleep_cycles=4_000_000, rounds=4):
    rs_big = mk(16384, 5120, 6144, 200, True)
    ar_small = mk(2048, 5120, 6144, 201, False)
    _check(fails, "forms warm rs", _call(ce, rs_big, world, group), rs_big)
    _check(fails, "forms warm ar", _call(ce, ar_small, world, group), ar_small)
    torch.cuda.synchronize()
    st_rs = ce._STATES.get((id(group), dev.index, True))
    st_ar = ce._STATES.get((id(group), dev.index, False))
    if st_rs is None or st_ar is None or st_rs is st_ar:
        fails.append("forms: the all-reduce and reduce-scatter forms share one protocol state")
    else:
        def span(t):
            return t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()

        for name in ("recv", "pf", "gf", "ctl", "cnt", "node", "T"):
            a, b = span(getattr(st_rs, name)), span(getattr(st_ar, name))
            if a[0] < b[1] and b[0] < a[1]:
                fails.append(f"forms: {name} of the two forms overlap")
    slow = dist.get_rank(group) == world - 1
    dist.barrier()
    # both parities of the reduce-scatter's epoch on a shared state (RS, AR alternate: the parity is fixed within a
    # block; one extra RS between the blocks flips it). Shared recv: the AR's pushes start at offset 0, the half an
    # even-epoch RS folds from.
    for parity in (0, 1):
        for r in range(rounds):
            if slow:     # the slow rank's RS K2 (its pushes, then its folds) starts late; the others run straight
                a = _call(ce, rs_big, world, group, mode=1)                  # into the AR after it
                torch.cuda._sleep(sleep_cycles)
                o_rs = _call(ce, rs_big, world, group, mode=2)
            else:
                o_rs = _call(ce, rs_big, world, group)
            o_ar = _call(ce, ar_small, world, group)                       # back to back: no host sync in between
            torch.cuda.synchronize()
            _check(fails, f"forms parity block {parity} round {r} rs", o_rs, rs_big)
            _check(fails, f"forms parity block {parity} round {r} ar", o_ar, ar_small)
            dist.barrier()
        _check(fails, "forms parity flip rs", _call(ce, rs_big, world, group), rs_big)
        torch.cuda.synchronize()
        dist.barrier()
    # a failed launch of one form is fatal for both (one poison record per group)
    if st_rs is not None and st_ar is not None and st_rs is not st_ar:
        st_rs.poisoned = "test"
        try:
            _call(ce, ar_small, world, group)
            fails.append("forms: the all-reduce form ran on a group whose reduce-scatter form is poisoned")
        except ce.ProtocolPoisoned:
            pass
        st_rs.poisoned = None


def _leg_layout(ce, mk, world, group, dev, fails):
    c = mk(4096, 2048, 4096, 300, True)
    _check(fails, "layout warm", _call(ce, c, world, group), c)
    torch.cuda.synchronize()
    x = c.xs
    if dist.get_rank(group) == 0:      # same values, column-major storage: non-contiguous on this rank only
        x = c.xs.t().contiguous().t()
        assert not x.is_contiguous()
    n0 = ce.COUNTS["sites"]
    got = _call(ce, c, world, group, x=x)
    torch.cuda.synchronize()
    _check(fails, "layout: rank 0 non-contiguous", got, c)
    used = torch.tensor([ce.COUNTS["sites"] - n0], device=dev)
    allu = [torch.zeros_like(used) for _ in range(world)]
    dist.all_gather(allu, used, group=group)
    if len({int(u) for u in allu}) != 1:
        fails.append(f"layout: ranks took the site differently {[int(u) for u in allu]}")


def _expect_diverged(ce, c, world, group, fails, what, key, odd):
    """The call must raise ConfigDiverged on this rank, naming ``key`` alone, with rank ``odd`` alone on one side."""
    from pik.linear import row_parallel_linear_rs

    try:
        row_parallel_linear_rs(c.xs, c.ws, plan=c.plan, tp_size=world, tp_rank=dist.get_rank(group), k_full=c.K,
                               group=group, out_dtype=BF16)
    except ce.ConfigDiverged as e:
        msg = str(e)
        named = [ln.split(":")[0].strip() if not ln.startswith("  table:") else ln.split(": ")[0].strip()
                 for ln in msg.splitlines()[1:]]
        if named != [key] or f"ranks [{odd}] = " not in msg:
            fails.append(f"{what}: the error names {named}, expected [{key!r}] with rank {odd} alone: {msg[-300:]}")
        return
    except Exception as e:  # noqa: BLE001
        fails.append(f"{what}: {type(e).__name__} instead of ConfigDiverged: {str(e)[:200]}")
        return
    fails.append(f"{what}: no error, the call returned")


def _leg_config(ce, mk, world, group, dev, fails, K=4096, key="ISOEXEC_PIK_CHUNK_MIN_M"):
    c = mk(4096, 2048, K, 400, True)
    for again in (0, 1):                  # the second call raises the cached error: no second collective, no hang
        _expect_diverged(ce, c, world, group, fails, f"config ({key}, call {again})", key, 0)
    if ce.COUNTS["sites"]:
        fails.append(f"config: the site launched {ce.COUNTS['sites']} times with a configuration that differs")


def _leg_mode(ce, mk, world, group, dev, fails):
    _leg_config(ce, mk, world, group, dev, fails, K=2048, key="ISOEXEC_PIK_CHUNK")


#: (key, the group's value or None for unset, the last rank's value): one divergence per knob of the site
DIVERGE = (
    ("ISOEXEC_PIK_CHUNK", "1", "auto"), ("ISOEXEC_PIK_CHUNK", "1", "0"),
    ("ISOEXEC_PIK_CHUNK_TP", "W", "W,16"), ("ISOEXEC_PIK_CHUNK_TP", "W", "W,x"),
    ("ISOEXEC_PIK_CHUNK_MIN_M", None, "4096"), ("ISOEXEC_PIK_CHUNK_R", None, "36"),
    ("ISOEXEC_PIK_CHUNK_ROWS", None, "256"), ("ISOEXEC_PIK_CHUNK_THREADS", None, "256"),
    ("ISOEXEC_PIK_CHUNK_ROLES", None, "0"), ("ISOEXEC_PIK_CHUNK_SERIAL", None, "1"),
    ("ISOEXEC_PIK_CHUNK_SERIAL_R", None, "96"), ("ISOEXEC_PIK_CHUNK_LAG", "1,2", "2,1"),
    ("ISOEXEC_PIK_CHUNK_LAG", None, "2,2"), ("ISOEXEC_PIK_CHUNK_CONFIG", None, "co_128x128_t1_f32"),
)
#: the same setting spelled two ways (the group's, the last rank's): must agree
SAME = (("ISOEXEC_PIK_CHUNK", "1", "force"), ("ISOEXEC_PIK_CHUNK_TP", "W,8", " 8, W"),
        ("ISOEXEC_PIK_CHUNK_LAG", "1,2", " 1 , 2 "), ("ISOEXEC_PIK_CHUNK_MIN_M", None, "2048"))


def _leg_diverge(ce, mk, world, group, dev, fails):
    rank, last = dist.get_rank(group), world - 1
    c = mk(4096, 2048, 4096, 500, True)

    def forget():
        for d in (ce._AGREED, ce._AGREED_ID, ce._FAST):
            d.clear()

    def setting(key, base, odd):
        v = odd if rank == last else base
        if v is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = v.replace("W", str(world))

    for key, base, odd in DIVERGE:
        saved = os.environ.get(key)
        setting(key, base, odd)
        forget()
        _expect_diverged(ce, c, world, group, fails, f"diverge {key}={odd!r}", key, last)
        os.environ.pop(key, None) if saved is None else os.environ.__setitem__(key, saved)
    if rank == last:                                  # a rank running another tree's shape table
        ce.WINS_RS[(world, 2048, 4096)] = 1 << 20
    forget()
    _expect_diverged(ce, c, world, group, fails, "diverge table WINS_RS", "table:WINS_RS", last)
    ce.WINS_RS.pop((world, 2048, 4096), None)
    if ce.COUNTS["sites"]:
        fails.append(f"diverge: the site launched {ce.COUNTS['sites']} times on a group that had not agreed")
    for key, base, odd in SAME:
        saved = os.environ.get(key)
        setting(key, base, odd)
        forget()
        try:
            if ce._agreed(group, dev) is not True:
                fails.append(f"diverge: {key} {base!r} / {odd!r} read alike but the group is off")
        except ce.ConfigDiverged as e:
            fails.append(f"diverge: {key} {base!r} / {odd!r} read alike but diverged: {str(e)[-200:]}")
        os.environ.pop(key, None) if saved is None else os.environ.__setitem__(key, saved)
    forget()
    n0 = ce.COUNTS["sites"]
    got = _call(ce, c, world, group)                  # one configuration again: the site runs, TP1 bits
    torch.cuda.synchronize()
    _check(fails, "diverge: after the divergences, one configuration", got, c)
    if ce.COUNTS["sites"] != n0 + 1:
        fails.append("diverge: with one configuration again the site did not run")


def _leg_caches(ce, mk, world, group, dev, fails):
    if not hasattr(ce._FAST, "cap"):
        fails.append("caches: the per-shape caches have no bound")
        return
    ce._FAST.cap = 8
    N, K = 2048, 4096
    Ms = [4096 + 64 * i for i in range(24)]       # slowly growing M (a trainer's variable sequence lengths)
    st = None
    for M in Ms + Ms[:4]:
        c = mk(M, N, K, 500 + M, True)
        if st is not None:
            st.prep.cap = 6
        _check(fails, f"caches M={M}", _call(ce, c, world, group), c)
        st = ce._STATES[(id(group), dev.index, True)]
    torch.cuda.synchronize()
    if len(st.prep) > st.prep.cap or len(ce._FAST) > ce._FAST.cap:
        fails.append(f"caches: unbounded (prep {len(st.prep)}, fast {len(ce._FAST)})")
    if st.retired:
        fails.append(f"caches: {len(st.retired)} buffer sets retired with no capture")
    dist.barrier()
    ce.release_group(group)
    if any(k[0] == id(group) for k in list(ce._STATES) + list(ce._FAST)):
        fails.append("caches: release_group left a state or a fast entry of the group")
    c = mk(4096, N, K, 599, True)                 # the released group serves again (no new agreement collective)
    _check(fails, "caches: first call after release_group", _call(ce, c, world, group), c)
    torch.cuda.synchronize()


def _leg_plans(ce, mk, world, group, dev, fails):
    import gc
    import weakref

    from pik import allreduce as ar

    bounded = hasattr(ar, "_RS_PLAN_CAP")
    if not bounded:
        fails.append("plans: the reduce-scatter plan memo has no bound")
    else:
        ar._RS_PLAN_CAP = 1 << 20             # first without evictions: growth alone must unbind replaced pools
    rank = dist.get_rank(group)
    N = 1024
    first_pool = None
    rows = [world * 64 * (i + 1) for i in range(40)]           # 64 K .. 2.6 M elements per rank: the pool grows
    for M in rows + rows[:3]:
        g = torch.Generator(device=dev).manual_seed(7000 + M * 8 + rank)
        part = torch.randn(M, N, device=dev, generator=g)
        got = ar.tree_reduce_scatter(part, group)
        want = ar._tree_reduce_scatter_nccl(part.contiguous(), group, world, (M // world, N), False)
        torch.cuda.synchronize()
        if not torch.equal(got.contiguous().view(torch.int32), want.contiguous().view(torch.int32)):
            fails.append(f"plans M={M}: differs from the NCCL path")
        if first_pool is None:
            pools = [p.pool for p in ar._RS_PLANS.values() if p.pool is not None]
            if not pools:
                fails.append("plans: the first call made no P2P plan (the leg needs the P2P transport)")
                return
            first_pool = weakref.ref(pools[0])
            del pools
    gc.collect()
    stale = [k[1] for k, p in ar._RS_PLANS.items() if p.pool is not None and ar._SYM_IN.get(p.pkey) is not p.pool]
    if stale:
        fails.append(f"plans: {len(stale)} plans hold a staging pool that growth replaced (first shapes {stale[:3]})")
    if first_pool() is not None:
        fails.append("plans: the first (replaced) staging pool is still alive")
    if bounded:
        ar._RS_PLAN_CAP = 8
        for M in [world * 64 * (i + 1) + world for i in range(12)]:       # 12 more shapes past the bound
            ar.tree_reduce_scatter(torch.zeros(M, N, device=dev), group)
        torch.cuda.synchronize()
        if len(ar._RS_PLANS) > 8:
            fails.append(f"plans: {len(ar._RS_PLANS)} memoized plans past a bound of 8")
    if hasattr(ar, "release_group"):
        dist.barrier()
        ar.release_group(group)
        if any(k[0] == id(group) for k in ar._RS_PLANS):
            fails.append("plans: release_group left plans of the group")
        part = torch.randn(rows[5], N, device=dev, generator=torch.Generator(device=dev).manual_seed(7999 + rank))
        got = ar.tree_reduce_scatter(part, group)
        want = ar._tree_reduce_scatter_nccl(part.contiguous(), group, world, (rows[5] // world, N), False)
        torch.cuda.synchronize()
        if not torch.equal(got.view(torch.int32), want.view(torch.int32)):
            fails.append("plans: first call after release_group differs from the NCCL path")
    else:
        fails.append("plans: no release_group")


def _leg_skew(ce, mk, world, group, dev, fails):
    from pik import allreduce as ar
    from pik.linear import row_parallel_linear, row_parallel_linear_rs

    rank = dist.get_rank(group)
    small, big, other = mk(4096, 2048, 4096, 600, True), mk(8192, 2048, 4096, 601, True), mk(4096, 2048, 4096, 602, False)

    def site(c):
        fn = row_parallel_linear_rs if c.rs else row_parallel_linear
        n0 = ce.COUNTS["sites"]
        got = fn(c.xs, c.ws, plan=c.plan, tp_size=world, tp_rank=rank, k_full=c.K, group=group, out_dtype=BF16)
        torch.cuda.synchronize()
        return got, ce.COUNTS["sites"] - n0

    def expect(what, c, fused):
        got, used = site(c)
        _check(fails, f"skew: {what}", got, c)
        if used != fused:
            fails.append(f"skew: {what}: {used} fused launches, expected {fused}")

    expect("before the skew", small, 1)
    if rank == world - 1:
        ar._RENDEZVOUS[0] += 1              # as after a setup with a subgroup the other ranks are not in
    for again in (0, 1):
        expect(f"growth refused (call {again})", big, 0)
        expect(f"a shape that fits the old buffers (call {again})", small, 1)
        expect(f"the other form's first setup refused (call {again})", other, 0)


def _worker(rank, world, port, leg, out_q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    os.environ["ISOEXEC_PIK_CHUNK"] = "1"
    os.environ["ISOEXEC_PIK_CHUNK_TP"] = str(world)
    if leg == "forms":
        # widen: every K2 CTA pushes all its pieces, then folds (then gathers: the all-reduce form of the unified
        # walk needs gather lag >= fold lag, or its ranks wait for each other's folds forever)
        os.environ["ISOEXEC_PIK_CHUNK_ROLES"] = "0"
        os.environ["ISOEXEC_PIK_CHUNK_LAG"] = "4096,4097"
    if leg == "config" and rank == 0:
        os.environ["ISOEXEC_PIK_CHUNK_MIN_M"] = str(1 << 30)
    if leg == "mode" and rank == 0:
        os.environ["ISOEXEC_PIK_CHUNK"] = "auto"          # the leg's shape is in no WINS table: auto declines
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    group = dist.group.WORLD
    from isoexec.ops.collectives import tp_tree
    from isoexec.ops.collectives.pik import rp_chunk as ce
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    pik = ensure_pik()
    from pik.linear import row_parallel_linear

    def mk(M, N, K, seed, rs):
        return _Case(pik, tp_tree, row_parallel_linear, M, N, K, rank, world, dev, seed, rs)

    fails: list = []
    try:
        globals()[f"_leg_{leg}"](ce, mk, world, group, dev, fails)
    except Exception as e:  # noqa: BLE001 -- reported as a failure of the leg
        fails.append(f"{type(e).__name__}: {e}")
    t = torch.tensor([len(fails)], device=dev)
    dist.all_reduce(t)
    out_q.put((rank, fails, int(t.item()), dict(ce.COUNTS)))
    dist.destroy_process_group()


def run(world: int, leg: str, timeout: float, target=_worker) -> int:
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=target, args=(r, world, port, leg, q)) for r in range(world)]
    for p in ps:
        p.start()
    res = []
    import queue

    try:
        for _ in ps:
            res.append(q.get(timeout=timeout))
    except queue.Empty:
        for p in ps:
            if p.is_alive():
                p.kill()
        print(f"rp_chunk {leg} world {world}: FAIL (timed out after {timeout:.0f} s: a rank hung)")
        return 1
    for p in ps:
        p.join()
    res.sort()
    total = res[0][2]
    for rank, fails, _, counts in res:
        for f in fails[:8]:
            print(f"rank {rank}: FAIL {f}")
    print(f"rp_chunk {leg} world {world}: {'PASS' if total == 0 else 'FAIL'} (counts rank0 {res[0][3]})")
    return 0 if total == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--leg", choices=LEGS + ("all",), default="all")
    ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args()
    legs = LEGS if a.leg == "all" else (a.leg,)
    sys.exit(max(run(a.world, leg, a.timeout) for leg in legs))


if __name__ == "__main__":
    main()
