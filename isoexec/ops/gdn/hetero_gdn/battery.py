"""The heterogeneous GDN batteries: ONE code path for both sides (the kernels are those of the live device).

    reference_corpus   the fast kernels against the literal reference (``reference.py``), bit for bit, on the
                       fixed corpus: outputs of stateless prefill, stateful prefill and the trainer forward, and
                       the boundary state. This is the oracle check a host runs first.
    invariance         bitwise identities between the kernels' own call shapes: repeats, pack composition and
                       row position, one-shot == chunked == prefill + decode == decode only, slot moves and
                       forks, every execution plan and decode split, the TP shards of the 27B layer.
    conv_battery       the short convolution against its literal reference and across its call shapes.
    scalar_sweeps      every scalar function of the recipes on all 2^32 bit patterns, as fingerprints.
    bundle / compare   the twin bundle: hashes the Hopper side writes and the Blackwell side must reproduce.

Every function returns counts and raises ``BatteryFailure`` on the first class of mismatch it finds; nothing here
uses a tolerance.

    python -m isoexec.ops.gdn.hetero_gdn.battery reference [--tier smoke] [--shard i/n] [--execution hopper|portable]
    python -m isoexec.ops.gdn.hetero_gdn.battery invariance | cross | conv | sweeps | bundle | write-bundle
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import time

import numpy as np
import torch

from isoexec.ops.gdn import hetero_recipe as recipe
from isoexec.ops.gdn import hetero_recipe_conv as conv_recipe
from isoexec.ops.gdn.hetero_gdn import _extension, corpus

C = recipe.BLOCK
D = recipe.HEAD_DIM
I32 = torch.int32
SWEEPS = ("exp", "log1p", "rsqrt", "softplus", "sigmoid", "silu", "rcp", "fdividef_pair")


class BatteryFailure(AssertionError):
    """A bitwise claim of the class did not hold on this device."""


#: The execution of the recipe the batteries below drive (``hetero_recipe.EXECUTIONS``): "portable"
#: (``ops.py``, kernels/core -- both devices) or the chunk form (``ops_hopper.py``, kernels/core_sm90): "hopper"
#: on sm_90a (wgmma), "tcgen05" on sm_100a.
CHUNK_FORM = ("hopper", "tcgen05")
_EXECUTION = "portable"


class _HopperOps:
    """The Hopper execution behind the call surface the batteries drive. Its execution plans are the family's
    prefill modes; a decode has no plan (its split is passed through)."""

    PLANS = {"two_pass": "two_pass", "fused": "fused", "prepared": "prepared"}

    def __init__(self):
        from isoexec.ops.gdn.hetero_gdn import ops_hopper

        self.hop = ops_hopper
        self.CprState = ops_hopper.CprState

    def prefill(self, *args, plan=None, **kw):
        if plan is None:
            return self.hop.prefill(*args, **kw)
        with self.hop._prefill_mode(plan):
            return self.hop.prefill(*args, **kw)

    def trainer_forward(self, *args, **kw):
        return self.hop.trainer_forward(*args, **kw)

    def decode(self, *args, plan=None, **kw):
        del plan
        return self.hop.decode(*args, **kw)


_HOPPER_OPS = None


def _ops():
    global _HOPPER_OPS
    if _EXECUTION in CHUNK_FORM:
        if _HOPPER_OPS is None:
            _HOPPER_OPS = _HopperOps()
        return _HOPPER_OPS
    from isoexec.ops.gdn.hetero_gdn import ops

    return ops


def executions() -> tuple[str, ...]:
    """The executions the live device's side binds, the one its engine pool belongs to first."""
    return ("hopper", "portable") if _extension.live_arch() == "sm90" else ("tcgen05", "portable")


@contextlib.contextmanager
def execution(name: str | None):
    """Run the batteries against one execution (``None``: leave the current one)."""
    global _EXECUTION
    if name is None:
        yield
        return
    if name not in executions():
        raise BatteryFailure(f"execution {name!r} is not built for this device ({executions()})")
    before, _EXECUTION = _EXECUTION, name
    try:
        yield
    finally:
        _EXECUTION = before


def biteq(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    view = {torch.bfloat16: torch.int16, torch.float32: torch.int32}.get(a.dtype, a.dtype)
    return bool(torch.equal(a.contiguous().view(view), b.contiguous().view(view)))


def _diff(a: torch.Tensor, b: torch.Tensor) -> str:
    if a.shape != b.shape or a.dtype != b.dtype:
        return f"shape/dtype {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}"
    view = {torch.bfloat16: torch.int16, torch.float32: torch.int32}.get(a.dtype, a.dtype)
    ne = a.contiguous().view(view) != b.contiguous().view(view)
    first = ne.nonzero()[0].tolist()
    return (f"{int(ne.sum())} of {ne.numel()} elements differ; first at {first}: "
            f"{a[tuple(first)].item()!r} vs {b[tuple(first)].item()!r}")


class _Tally:
    def __init__(self, what: str, progress=None):
        self.what, self.checks, self.failed, self.progress = what, 0, [], progress

    def eq(self, label: str, a: torch.Tensor, b: torch.Tensor) -> bool:
        self.checks += 1
        ok = biteq(a, b)
        if not ok:
            self.failed.append(f"{label}: {_diff(a, b)}")
            if self.progress:
                self.progress(f"  MISMATCH {label}: {_diff(a, b)}")
        return ok

    def true(self, label: str, ok: bool) -> bool:
        self.checks += 1
        if not ok:
            self.failed.append(label)
            if self.progress:
                self.progress(f"  MISMATCH {label}")
        return ok

    def done(self, **extra) -> dict:
        if self.failed:
            raise BatteryFailure(f"{self.what}: {len(self.failed)} of {self.checks} bitwise checks failed:\n  "
                                 + "\n  ".join(self.failed[:40]))
        return {"checks": self.checks, "failed": 0, **extra}


def device_info() -> dict:
    dev = torch.cuda.current_device()
    return {"arch": _extension.live_arch(), "device": torch.cuda.get_device_name(dev),
            "capability": list(torch.cuda.get_device_capability(dev)), "toolkit": _extension.toolkit_release(),
            "torch": torch.__version__, "core_built_from": _built(_extension.live_core()),
            "recipe_digest": recipe.digest(), "conv_recipe_digest": conv_recipe.digest()}


def _built(mod) -> str:
    from isoexec.ops import _hetero_build as hb

    return hb.built_from(mod)


# ------------------------------------------------------------------------------------------ call shapes
def ids(xs, dev="cuda"):
    return torch.tensor(list(xs), device=dev, dtype=I32)


def pool(inp: corpus.Inputs, extra: int = 0, poison: bool = False):
    """A fresh record pool with one slot per sequence (+ ``extra``). ``poison`` fills the unused bytes of every
    record with 0xFF before the slots are reset: nothing may read what a fresh record does not define."""
    ops = _ops()
    n, hv = len(inp.lens), inp.v.size(1)
    st = ops.CprState.allocate(n + extra, hv, inp.q.device, zero=not poison)
    if poison:
        st.data.fill_(0xFF)
        st.reset(torch.arange(n + extra, device=inp.q.device))
    return st, ids(range(n), inp.q.device)


def oneshot(inp: corpus.Inputs, **kw):
    """Stateful one-call prefill from fresh slots -> (out, state, slots)."""
    st, slots = pool(inp, poison=kw.pop("poison", False))
    out = _ops().prefill(*inp.args(), state=st, slot_in=slots, **kw)
    return out, st, slots


def state_equal(a, b, slots_a, slots_b=None) -> bool:
    """Bitwise equality of what a record MEANS: S, S^, every position copy, and the open chunk's rows (the
    bytes past the open chunk may hold anything)."""
    slots_b = slots_a if slots_b is None else slots_b
    for sa, sb in zip(slots_a.tolist(), slots_b.tolist()):
        if not (biteq(a.S[sa], b.S[sb]) and biteq(a.sh[sa], b.sh[sb]) and biteq(a.pos[sa], b.pos[sb])):
            return False
        pos = a.pos[sa]
        if not bool((pos == pos[:1, :1]).all()):
            return False
        j = int(pos[0, 0]) % C
        for name in ("kb", "vb", "db", "xb", "gb", "bb"):
            ra, rb = getattr(a, name)[sa], getattr(b, name)[sb]
            if name in ("vb", "db") and tuple(ra.shape[-2:]) == (D, C):     # the Hopper record: value-major rows
                ra, rb = ra[:, :, :j], rb[:, :, :j]
            else:
                ra, rb = ra[:, :j], rb[:, :j]
            if not biteq(ra, rb):
                return False
        if j >= 16 and not biteq(a.pb[sa, :, : j % 16, : 16 * (j // 16)], b.pb[sb, :, : j % 16, : 16 * (j // 16)]):
            return False
    return True


def stream(inp: corpus.Inputs, pieces, *, move: bool = False, plan=None, split=None, decode_from=None):
    """Consume the pack in several calls. ``pieces[s]`` lists how many tokens of sequence s each call takes (0 =
    the sequence sits the call out). A call whose every piece is one token and whose index is at or past
    ``decode_from`` is a DECODE step; any other call is a prefill. ``move`` alternates every sequence between
    two slots (slot_out != slot_in on every call). -> (out, state, final slots)."""
    ops = _ops()
    dev, n = inp.q.device, len(inp.lens)
    st, _ = pool(inp, extra=n if move else 0)
    cur = list(range(n))
    start = [int(x) for x in inp.cu.tolist()[:-1]]
    pos = [0] * n
    out = torch.empty(inp.q.size(0), inp.v.size(1), D, device=dev, dtype=torch.bfloat16)
    ncall = max(len(p) for p in pieces)
    for c in range(ncall):
        act = [s for s in range(n) if c < len(pieces[s]) and pieces[s][c] > 0]
        if not act:
            continue
        take = [pieces[s][c] for s in act]
        idx = torch.cat([torch.arange(start[s] + pos[s], start[s] + pos[s] + t, device=dev) for s, t in zip(act, take)])
        q, k, v, a, b = (t[idx].contiguous() for t in (inp.q, inp.k, inp.v, inp.a, inp.b))
        sin = ids([cur[s] for s in act], dev)
        nxt = [(cur[s] + n) % (2 * n) if move else cur[s] for s in act]
        sout = ids(nxt, dev)
        if decode_from is not None and c >= decode_from and all(t == 1 for t in take):
            o = ops.decode(q, k, v, a, b, inp.A_log, inp.dt_bias, st, sin, slot_out=sout, plan=plan, split=split)
        else:
            cu = ids([0, *np.cumsum(take).tolist()], dev)
            o = ops.prefill(q, k, v, a, b, inp.A_log, inp.dt_bias, cu, state=st, slot_in=sin, slot_out=sout, plan=plan)
        out[idx] = o
        for s, t, x in zip(act, take, nxt):
            pos[s] += t
            cur[s] = x
    assert pos == list(inp.lens), (pos, inp.lens)
    return out, st, ids(cur, dev)


def cut_pieces(lens, seed: int, top: int = 97):
    """Deterministic ragged pieces for every sequence (1 .. top tokens a call)."""
    out = []
    for s, n in enumerate(lens):
        raw = (np.random.PCG64(seed * 7919 + s).random_raw(n + 1) % np.uint64(top)).astype(np.int64) + 1
        p, left = [], n
        for x in raw.tolist():
            if left <= 0:
                break
            p.append(min(x, left))
            left -= p[-1]
        out.append(p)
    return out


def prefill_then_decode(lens, tail: int):
    """Pieces: one prefill of all but the last ``tail`` tokens of each sequence, then one token a call."""
    pieces = []
    for n in lens:
        t = min(tail, n)
        pieces.append([n - t] + [1] * t)
    return pieces


# ------------------------------------------------------------------------------------------ reference
def reference_corpus(tier: str = "full", shard: tuple[int, int] = (0, 1), progress=None, names=None,
                     which: str | None = None) -> dict:
    """Kernels of execution ``which`` vs the literal reference on the corpus. -> counts and the per-case hashes."""
    with execution(which):
        return _reference_corpus(tier, shard, progress, names)


def _reference_corpus(tier, shard, progress, names) -> dict:
    from isoexec.ops.gdn.hetero_gdn import reference

    ops = _ops()
    tally = _Tally(f"hetero GDN ({_EXECUTION}) vs the literal reference", progress)
    cases = [c for c in corpus.cases() if (tier == "full" or c.tier == tier) and (names is None or c.name in names)]
    cases = [c for i, c in enumerate(cases) if i % shard[1] == shard[0]]
    hashes, tokens, chunks, elements, t0 = {}, 0, 0, 0, time.time()
    for case in cases:
        t1 = time.time()
        inp = corpus.inputs(case)
        ref_out, ref_S = reference.gdn(*inp.args())
        t_ref = time.time() - t1
        out0 = ops.prefill(*inp.args())
        out1, st, slots = oneshot(inp)
        out2, _ = ops.trainer_forward(*inp.args())
        tally.eq(f"{case.name}: stateless prefill vs reference", out0, ref_out)
        tally.eq(f"{case.name}: stateful prefill vs reference", out1, ref_out)
        tally.eq(f"{case.name}: trainer forward vs reference", out2, ref_out)
        tally.eq(f"{case.name}: boundary state vs reference", st.S[slots.long()], ref_S)
        if max(case.lens) <= 130 and case.tokens <= 1500:
            out3, st3, s3 = stream(inp, [[1] * n for n in case.lens], decode_from=0)
            tally.eq(f"{case.name}: decode-only stream vs reference", out3, ref_out)
            tally.eq(f"{case.name}: decode-only boundary state vs reference", st3.S[s3.long()], ref_S)
        hashes[case.name] = {"in": inp.sha256, "out": corpus.sha(ref_out), "S": corpus.sha(ref_S)}
        tokens, chunks = tokens + case.tokens, chunks + case.chunks
        elements += ref_out.numel() + ref_S.numel()
        if progress:
            progress(f"  {case.name}: {case.tokens} tokens / {case.chunks} chunks, hk={case.hk} hv={case.hv}, "
                     f"reference {t_ref:.1f}s, finite out {bool(torch.isfinite(ref_out.float()).all())}")
    return tally.done(execution=_EXECUTION, cases=len(cases), tokens=tokens, chunks=chunks, reference_elements=elements,
                      hashes=hashes, seconds=round(time.time() - t0, 1))


def reference_initial_state(progress=None, which: str | None = None) -> dict:
    """Continuation from a loaded fp32 state: kernels vs the reference started from the same state."""
    with execution(which):
        return _reference_initial_state(progress)


def _reference_initial_state(progress) -> dict:
    from isoexec.ops.gdn.hetero_gdn import reference

    ops = _ops()
    tally = _Tally(f"hetero GDN ({_EXECUTION}) vs the literal reference (loaded initial state)", progress)
    for name, mag in (("geometry/tp8/normal", 1.0), ("boundary/mixed", 1.0e6), ("geometry/tp4/normal", 1.0e-3)):
        case = corpus.case(name)
        inp = corpus.inputs(case)
        n, hv = len(case.lens), case.hv
        S0 = torch.from_numpy((corpus.normalish(9000 + n, (n, hv, D, D)) * mag).astype(np.float32)).to(inp.q.device)
        ref_out, ref_S = reference.gdn(*inp.args(), initial_state=S0)
        st, slots = pool(inp)
        st.load_initial(slots, S0)
        out = ops.prefill(*inp.args(), state=st, slot_in=slots)
        tally.eq(f"{name} x{mag:g}: prefill from a loaded state vs reference", out, ref_out)
        tally.eq(f"{name} x{mag:g}: boundary state vs reference", st.S[slots.long()], ref_S)
    return tally.done(execution=_EXECUTION)


# ------------------------------------------------------------------------------------------ invariance
def _alone(inp: corpus.Inputs, s: int) -> corpus.Inputs:
    lo, hi = int(inp.cu[s]), int(inp.cu[s + 1])
    q, k, v, a, b = (t.contiguous() for t in inp.rows(lo, hi))
    return corpus.Inputs(q, k, v, a, b, inp.A_log, inp.dt_bias, ids([0, hi - lo], inp.q.device), (hi - lo,), "")


def _permuted(inp: corpus.Inputs, order):
    dev = inp.q.device
    spans = [(int(inp.cu[s]), int(inp.cu[s + 1])) for s in order]
    idx = torch.cat([torch.arange(lo, hi, device=dev) for lo, hi in spans])
    lens = tuple(hi - lo for lo, hi in spans)
    q, k, v, a, b = (t[idx].contiguous() for t in (inp.q, inp.k, inp.v, inp.a, inp.b))
    return corpus.Inputs(q, k, v, a, b, inp.A_log, inp.dt_bias, ids([0, *np.cumsum(lens).tolist()], dev), lens, ""), idx


def invariance_case(case: corpus.Case, tally: _Tally, *, plans: bool = True) -> None:
    ops = _ops()
    name = case.name
    inp = corpus.inputs(case)
    n = len(case.lens)
    base, st0, slots = oneshot(inp)
    # repeats, the stateless form, the trainer form, a poisoned pool
    tally.eq(f"{name}: stateless prefill, repeated", ops.prefill(*inp.args()), base)
    tally.eq(f"{name}: stateless == stateful", ops.prefill(*inp.args()), base)
    o, st, s = oneshot(inp)
    tally.eq(f"{name}: stateful prefill, repeated", o, base)
    tally.true(f"{name}: stateful prefill, repeated (records)", state_equal(st, st0, s, slots))
    o, st, s = oneshot(inp, poison=True)
    tally.eq(f"{name}: prefill out of a 0xFF-poisoned pool", o, base)
    tally.true(f"{name}: prefill out of a 0xFF-poisoned pool (records)", state_equal(st, st0, s, slots))
    tally.eq(f"{name}: trainer forward == prefill", ops.trainer_forward(*inp.args())[0], base)
    tally.eq(f"{name}: trainer forward (save_states) == prefill",
             ops.trainer_forward(*inp.args(), save_states=True)[0], base)
    # composition, batch size, row position
    if n > 1:
        for s_ in sorted({0, n // 2, n - 1}):
            lo, hi = int(inp.cu[s_]), int(inp.cu[s_ + 1])
            tally.eq(f"{name}: sequence {s_} alone == in the pack", ops.prefill(*_alone(inp, s_).args()), base[lo:hi])
        perm, idx = _permuted(inp, list(reversed(range(n))))
        tally.eq(f"{name}: reversed pack", ops.prefill(*perm.args()), base[idx])
        half, idx = _permuted(inp, list(range(0, n, 2)))
        tally.eq(f"{name}: every other sequence", ops.prefill(*half.args()), base[idx])
        dup, idx = _permuted(inp, [0, n - 1, 0, n - 1, 0])
        tally.eq(f"{name}: duplicated sequences", ops.prefill(*dup.args()), base[idx])
    # one-shot == chunked prefill (in place, and with a slot move on every call)
    for seed, top in ((1, 97), (2, 7), (3, 300)):
        o, st, s = stream(inp, cut_pieces(case.lens, seed, top))
        tally.eq(f"{name}: chunked prefill (seed {seed}, pieces <= {top})", o, base)
        tally.true(f"{name}: chunked prefill (seed {seed}) records", state_equal(st, st0, s, slots))
    o, st, s = stream(inp, cut_pieces(case.lens, 4, 61), move=True)
    tally.eq(f"{name}: chunked prefill with slot moves", o, base)
    tally.true(f"{name}: chunked prefill with slot moves (records)", state_equal(st, st0, s, slots))
    # one-shot == prefill + decode steps (the engine's life of a request)
    for tail in (1, 17, 70):
        if case.tokens > 6000 and tail > 17:
            continue
        o, st, s = stream(inp, prefill_then_decode(case.lens, tail), decode_from=1)
        tally.eq(f"{name}: prefill + {tail} decode steps", o, base)
        tally.true(f"{name}: prefill + {tail} decode steps (records)", state_equal(st, st0, s, slots))
    o, st, s = stream(inp, prefill_then_decode(case.lens, 33), decode_from=1, move=True)
    tally.eq(f"{name}: prefill + decode steps with slot moves", o, base)
    tally.true(f"{name}: prefill + decode steps with slot moves (records)", state_equal(st, st0, s, slots))
    for split in (1, 2, 4, 8):
        o, st, s = stream(inp, prefill_then_decode(case.lens, 20), decode_from=1, split=split)
        tally.eq(f"{name}: decode split {split}", o, base)
        tally.true(f"{name}: decode split {split} (records)", state_equal(st, st0, s, slots))
    if max(case.lens) <= 260 and case.tokens <= 3000:
        o, st, s = stream(inp, [[1] * x for x in case.lens], decode_from=0)
        tally.eq(f"{name}: decode-only stream", o, base)
        tally.true(f"{name}: decode-only stream (records)", state_equal(st, st0, s, slots))
    # mixed: chunked prefill pieces, then decode, then a prefill piece again (a continued request)
    mixed = []
    for x in case.lens:
        a_ = x // 3
        d_ = min(5, x - a_)
        mixed.append([a_] + [1] * d_ + [x - a_ - d_])
    o, st, s = stream(inp, mixed, decode_from=1)
    tally.eq(f"{name}: prefill, decode, prefill again", o, base)
    tally.true(f"{name}: prefill, decode, prefill again (records)", state_equal(st, st0, s, slots))
    # execution plans
    if plans:
        for label, plan in ops.PLANS.items():
            tally.eq(f"{name}: plan {label} (stateless)", ops.prefill(*inp.args(), plan=plan), base)
            o, st, s = oneshot(inp, plan=plan)
            tally.eq(f"{name}: plan {label} (stateful)", o, base)
            tally.true(f"{name}: plan {label} (records)", state_equal(st, st0, s, slots))
            o, st, s = stream(inp, cut_pieces(case.lens, 5, 130), plan=plan)
            tally.eq(f"{name}: plan {label} (chunked)", o, base)


def fork(case: corpus.Case, tally: _Tally) -> None:
    """A prefix shared by two continuations: the same suffix from the same record into two different slots, and
    a different suffix after it, leave the source record and each other untouched."""
    ops = _ops()
    inp = corpus.inputs(case)
    dev, n = inp.q.device, len(case.lens)
    base, st0, slots = oneshot(inp)
    cut = [x // 2 for x in case.lens]
    st, _ = pool(inp, extra=2 * n)
    A, B, Cc = ids(range(n), dev), ids(range(n, 2 * n), dev), ids(range(2 * n, 3 * n), dev)
    start = inp.cu.tolist()

    def part(which):
        spans = [(start[s], start[s] + cut[s]) if which == 0 else (start[s] + cut[s], start[s + 1]) for s in range(n)]
        act = [s for s, (lo, hi) in enumerate(spans) if hi > lo]
        if not act:
            return act, None, None
        idx = torch.cat([torch.arange(*spans[s], device=dev) for s in act])
        cu = ids([0, *np.cumsum([spans[s][1] - spans[s][0] for s in act]).tolist()], dev)
        return act, idx, cu

    act, idx, cu = part(0)
    if act:
        sel = torch.tensor(act, device=dev)
        o = ops.prefill(*(t[idx].contiguous() for t in (inp.q, inp.k, inp.v, inp.a, inp.b)), inp.A_log, inp.dt_bias,
                        cu, state=st, slot_in=A[sel])
        tally.eq(f"{case.name}: fork prefix", o, base[idx])
    snap = st.data[A.long()].clone()
    act, idx, cu = part(1)
    sel = torch.tensor(act, device=dev)
    rows = [t[idx].contiguous() for t in (inp.q, inp.k, inp.v, inp.a, inp.b)]
    for dst, label in ((B, "first"), (Cc, "second")):
        o = ops.prefill(*rows, inp.A_log, inp.dt_bias, cu, state=st, slot_in=A[sel], slot_out=dst[sel])
        tally.eq(f"{case.name}: fork, {label} continuation", o, base[idx])
        tally.true(f"{case.name}: fork, {label} continuation leaves the source record's bytes",
                   bool(torch.equal(st.data[A.long()], snap)))
        tally.true(f"{case.name}: fork, {label} continuation (records)", state_equal(st, st0, dst[sel], slots[sel]))


def tp_shards(tally: _Tally, lens=(1, 63, 64, 65, 130, 200, 17), seed: int = 404) -> list[str]:
    """Rank r of a TP-n deployment holds key heads [r hk/n, (r+1) hk/n) and the value heads that read them: its
    rows must be the unsharded layer's rows for those heads, in every TP layout the 27B runs."""
    ops = _ops()
    hk, hv = corpus.TP_GEOMETRIES["tp1"]
    full = corpus.inputs(corpus.Case("tp/full", hk, hv, tuple(lens), "mixed", seed=seed))
    base, st0, slots = oneshot(full)
    seen = []
    for tp, (gk, gv) in corpus.TP_GEOMETRIES.items():
        ranks = hk // gk
        for r in range(ranks):
            ks, vs = slice(r * gk, (r + 1) * gk), slice(r * gv, (r + 1) * gv)
            sub = corpus.Inputs(full.q[:, ks].contiguous(), full.k[:, ks].contiguous(), full.v[:, vs].contiguous(),
                                full.a[:, vs].contiguous(), full.b[:, vs].contiguous(), full.A_log[vs].contiguous(),
                                full.dt_bias[vs].contiguous(), full.cu, full.lens, "")
            o, st, s = oneshot(sub)
            tally.eq(f"{tp} rank {r}: prefill rows == unsharded heads", o, base[:, vs])
            tally.eq(f"{tp} rank {r}: boundary state == unsharded heads", st.S[s.long()], st0.S[slots.long()][:, vs])
            o, st, s = stream(sub, prefill_then_decode(lens, 9), decode_from=1)
            tally.eq(f"{tp} rank {r}: prefill + decode == unsharded heads", o, base[:, vs])
            tally.eq(f"{tp} rank {r}: trainer forward == unsharded heads", ops.trainer_forward(*sub.args())[0],
                     base[:, vs])
        seen.append(f"{tp}:{ranks} ranks of ({gk}, {gv})")
    return seen


_NONFINITE = {"inf": 0x7F80, "-inf": 0xFF80, "nan": 0x7FC0, "nan-payload": 0xFFC1}


def nonfinite_isolation(tally: _Tally, lens=(70, 5, 129, 64, 33), seed: int = 505) -> None:
    """The recipe is stated for finite inputs. What holds for the others is ISOLATION: a sequence (or a value
    head) holding inf / NaN changes no bit of any other sequence (or of a value head of another key group, or of
    a sibling value head when only v / a / b are poisoned), in every call shape. The poisoned rows themselves
    are only required to repeat."""
    ops = _ops()
    hk, hv = corpus.TP_GEOMETRIES["tp4"]
    clean = corpus.inputs(corpus.Case("nonfinite/clean", hk, hv, tuple(lens), "normal", seed=seed))
    start = [0, *np.cumsum(lens).tolist()]
    victim = 2
    lo, hi = start[victim], start[victim + 1]
    keep = torch.ones(sum(lens), dtype=torch.bool, device=clean.q.device)
    keep[lo:hi] = False
    shapes = {
        "prefill": lambda inp: oneshot(inp)[0],
        "boundary": lambda inp: (lambda o, st, s: st.S[s.long()])(*oneshot(inp)),
        "trainer": lambda inp: ops.trainer_forward(*inp.args())[0],
        "prefill+decode": lambda inp: stream(inp, prefill_then_decode(lens, 9), decode_from=1)[0],
        "chunked": lambda inp: stream(inp, cut_pieces(lens, 48))[0],
    }
    base = {name: fn(clean) for name, fn in shapes.items()}

    def poisoned(label, bits, tensors, head=None):
        inp = corpus.Inputs(*(x.clone() for x in clean.args()[:5]), clean.A_log, clean.dt_bias, clean.cu, clean.lens, "")
        pat = corpus.to_bf16(np.array([bits], dtype=np.uint16), clean.q.device)
        for name in tensors:
            x = getattr(inp, name)
            rows = torch.arange(lo + 3, hi, 7, device=x.device)       # several chunks of the victim, mid-block
            if head is None:
                x[rows] = pat
            else:
                x[rows, head] = pat
        return inp

    for label, bits in _NONFINITE.items():
        for tensors in (("v",), ("q", "k"), ("a", "b"), ("q", "k", "v", "a", "b")):
            inp = poisoned(label, bits, tensors)
            for name, fn in shapes.items():
                got = fn(inp)
                what = f"nonfinite {label} in {'/'.join(tensors)} of sequence {victim}: {name}"
                if name == "boundary":
                    others = [s for s in range(len(lens)) if s != victim]
                    tally.eq(f"{what}, the other sequences' states", got[others], base[name][others])
                else:
                    tally.eq(f"{what}, the other sequences' rows", got[keep], base[name][keep])
                    if name == "prefill":
                        tally.eq(f"{what}, repeats", fn(inp), got)
        # one value head of the victim (v / a / b only): every other value head of the pack is untouched
        head = 5
        inp = poisoned(label, bits, ("v", "a", "b"), head=head)
        other = [h for h in range(hv) if h != head]
        for name in ("prefill", "trainer", "prefill+decode"):
            tally.eq(f"nonfinite {label} in v/a/b of value head {head}: {name}, the other value heads",
                     shapes[name](inp)[:, other], base[name][:, other])


def invariance(tier: str = "full", shard: tuple[int, int] = (0, 1), progress=None, names=None,
               which: str | None = None) -> dict:
    with execution(which):
        return _invariance(tier, shard, progress, names)


def _invariance(tier, shard, progress, names) -> dict:
    tally = _Tally(f"hetero GDN ({_EXECUTION}) invariance", progress)
    cases = [c for c in corpus.cases() if (tier == "full" or c.tier == tier) and (names is None or c.name in names)]
    cases = [c for i, c in enumerate(cases) if i % shard[1] == shard[0]]
    t0 = time.time()
    for case in cases:
        t1 = time.time()
        before = tally.checks
        invariance_case(case, tally, plans=case.tokens <= 6000)
        if len(case.lens) <= 40:
            fork(case, tally)
        if progress:
            progress(f"  {case.name}: {tally.checks - before} checks, {time.time() - t1:.1f}s")
    shards = tp_shards(tally) if shard[0] == 0 else []
    if shard[0] == 0 and names is None:
        before = tally.checks
        nonfinite_isolation(tally)
        if progress:
            progress(f"  nonfinite isolation: {tally.checks - before} checks")
    return tally.done(execution=_EXECUTION, cases=len(cases), tp_layouts=shards, seconds=round(time.time() - t0, 1))


# ------------------------------------------------------------------------------------------ the two executions
#: (hk, hv, lengths) around the plan rules of the two executions (many long sequences, where the Hopper
#: execution's prepared mode stops and the portable prepared plan begins), plus ragged packs and the extremes:
#: where either execution changes launch structure.
def crossover_shapes() -> list[tuple[int, int, tuple[int, ...]]]:
    n0, m0 = 16, 1280
    shapes = []
    for hk, hv in ((4, 12), (2, 6)):
        for n in (n0 - 1, n0, n0 + 1):
            for mean in (m0 - 1, m0, m0 + 1):
                shapes.append((hk, hv, (mean,) * n))
        shapes.append((hk, hv, tuple(m0 + 64 * (i % 5) - 100 for i in range(n0 + 3))))     # ragged, past the rule
        shapes.append((hk, hv, tuple([4 * m0] + [m0 // 4] * (n0 - 1))))                   # one long outlier
    shapes.append((8, 24, (m0 + 1,) * n0))
    shapes.append((8, 24, (64,) * 96))
    shapes.append((8, 24, (4096,)))
    shapes.append((4, 12, (1, 63, 64, 65, 127, 128, 129, 1000)))
    return shapes


def cross_execution(progress=None) -> dict:
    """On a device whose side binds two executions: both give the same bits on the crossover shapes, through
    every entry the side exposes -- the stateless forward of each execution, the side's ``prefill``,
    the trainer forward (output and every save the backward reads), the no-grad trainer core, and the stateful
    prefill + decode life of a request (outputs and the fp32 boundary state; the records' bytes differ by
    layout)."""
    names = executions()
    if len(names) < 2:
        return {"checks": 0, "failed": 0, "executions": list(names)}
    from isoexec.ops.gdn.hetero_gdn import hopper_integration
    from isoexec.ops.gdn.hetero_gdn import ops as portable
    from isoexec.ops.gdn.hetero_gdn import ops_hopper as hop

    chunk = names[0]   # the side's chunk-form execution: "hopper" (wgmma) or "tcgen05"
    if chunk == "hopper":
        from isoexec.ops.gdn.hetero_gdn import hopper as side
    else:
        from isoexec.ops.gdn.hetero_gdn import blackwell as side
    tally = _Tally(f"hetero GDN, {chunk} execution == portable execution", progress)
    for i, (hk, hv, lens) in enumerate(crossover_shapes()):
        case = corpus.Case(f"cross/{hk}x{hv}/{len(lens)}x{max(lens)}/{i}", hk, hv, tuple(lens), "normal", seed=700 + i)
        inp = corpus.inputs(case)
        tokens = sum(lens)
        cu_cpu = inp.cu.cpu()
        want = portable.prefill(*inp.args())
        tally.eq(f"{case.name}: hopper stateless prefill == portable", hop.prefill(*inp.args()), want)
        tally.eq(f"{case.name}: hopper stateless prefill (host lengths) == portable",
                 hop.prefill(*inp.args(), cu_seqlens_cpu=cu_cpu), want)
        tally.eq(f"{case.name}: the side's prefill == portable", side.prefill(*inp.args(), cu_seqlens_cpu=cu_cpu), want)
        tally.eq(f"{case.name}: the side's no-grad trainer core == portable",
                 hopper_integration.gdn_core(*inp.args(), cu_seqlens_cpu=cu_cpu), want)
        oh, sh_ = hop.trainer_forward(*inp.args(), cu_seqlens_cpu=cu_cpu)
        op_, sp = portable.trainer_forward(*inp.args(), cu_seqlens_cpu=cu_cpu)
        tally.eq(f"{case.name}: trainer forward, hopper == portable", oh, want)
        tally.eq(f"{case.name}: trainer forward, portable == prefill", op_, want)
        for key in ("qn", "kn", "q_rstd", "k_rstd", "v", "A"):
            tally.eq(f"{case.name}: trainer save {key}, hopper == portable", sh_[key], sp[key])
        if tokens <= 6000:
            outs, states = {}, {}
            for name in names:
                with execution(name):
                    o, st, s = stream(inp, prefill_then_decode(lens, 3), decode_from=1)
                    outs[name], states[name] = o, st.S[s.long()]
            tally.eq(f"{case.name}: prefill + decode, hopper == portable", outs[chunk], outs["portable"])
            tally.eq(f"{case.name}: prefill + decode == stateless", outs[chunk], want)
            tally.eq(f"{case.name}: boundary state, hopper == portable", states[chunk], states["portable"])
        if progress:
            progress(f"  {case.name}: {tokens} tokens")
    return tally.done(executions=list(names), shapes=len(crossover_shapes()))


# ------------------------------------------------------------------------------------------ convolution
def _conv_ops():
    from isoexec.ops.gdn.hetero_gdn import conv_ops

    return conv_ops


def conv_run(case: corpus.ConvCase):
    """The kernels on one conv case -> (out, final_state) through the packed forward."""
    co = _conv_ops()
    x, w, cu, st0, _ = corpus.conv_inputs(case)
    n = len(case.lens)
    if st0 is None:
        return co.conv(x, w, None, cu_seqlens=cu, activation="silu"), None
    state = st0.clone()
    out = co.varlen(x, w, None, cu_seqlens=cu, activation="silu", conv_state=state, cache_indices=ids(range(n)),
                    has_initial_state=torch.ones(n, dtype=torch.bool, device=x.device), null_block_id=-1)
    return out, state


def conv_battery(progress=None) -> dict:
    from isoexec.ops.gdn.hetero_gdn import reference

    co = _conv_ops()
    tally = _Tally("hetero conv", progress)
    hashes, tokens = {}, 0
    for case in corpus.conv_cases():
        x, w, cu, st0, digest = corpus.conv_inputs(case)
        n = len(case.lens)
        ref, ref_state = reference.conv(x, w, cu, initial_state=st0)
        out, state = conv_run(case)
        tally.eq(f"{case.name}: packed forward vs reference", out, ref)
        if state is not None:
            tally.eq(f"{case.name}: carried state vs reference", state, ref_state)
        tally.eq(f"{case.name}: repeated", conv_run(case)[0], out)
        # the engine's decode update, one token a call, from the same history
        state = (st0.clone() if st0 is not None else torch.zeros(n, case.channels, 3, device=x.device, dtype=x.dtype))
        pos, upd = [0] * n, torch.empty_like(ref)
        start = cu.tolist()
        for _ in range(min(max(case.lens), 40)):
            act = [s for s in range(n) if pos[s] < case.lens[s]]
            rows = torch.tensor([start[s] + pos[s] for s in act], device=x.device)
            upd[rows] = co.update(x[rows].contiguous(), state, w, None, activation="silu", cache_indices=ids(act),
                                   null_block_id=-1)
            for s in act:
                pos[s] += 1
        done = torch.cat([torch.arange(start[s], start[s] + pos[s], device=x.device) for s in range(n)])
        tally.eq(f"{case.name}: decode updates vs reference", upd[done], ref[done])
        if all(p == length for p, length in zip(pos, case.lens)):
            tally.eq(f"{case.name}: state after decode updates vs reference", state, ref_state)
        # composition: each sequence alone (zero history) equals its rows
        if st0 is None:
            for s in sorted({0, n - 1}):
                lo, hi = start[s], start[s + 1]
                alone = co.conv(x[lo:hi].contiguous(), w, None, cu_seqlens=ids([0, hi - lo]), activation="silu")
                tally.eq(f"{case.name}: sequence {s} alone", alone, ref[lo:hi])
        hashes[case.name] = {"in": digest, "out": corpus.sha(ref), "state": corpus.sha(ref_state)}
        tokens += sum(case.lens)
        if progress:
            progress(f"  {case.name}: {sum(case.lens)} tokens x {case.channels} channels")
    return tally.done(cases=len(hashes), tokens=tokens, hashes=hashes)


# ------------------------------------------------------------------------------------------ scalar sweeps
def _mix64(z: np.ndarray) -> np.ndarray:
    """splitmix64's finalizer, as ``kernels/reference/prims.cu::mix64`` (uint64, wrapping)."""
    with np.errstate(over="ignore"):
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def sweep_block(fn: str, block: int) -> int:
    """Block sum ``block`` of sweep ``fn`` recomputed on the host from the elementwise primitives: the 2^20
    patterns ``[block << 20, (block + 1) << 20)`` through ``Lit``, hashed and summed in numpy."""
    from isoexec.ops.gdn.hetero_gdn.reference import Lit

    lit = Lit("cuda")
    i = np.arange(block << 20, (block + 1) << 20, dtype=np.uint64)
    x = torch.from_numpy(i.astype(np.uint32).view(np.int32).copy()).cuda().view(torch.float32)
    if fn == "exp":
        y = lit.exp(x)
    elif fn == "log1p":
        y = lit.log1p(x)
    elif fn == "rsqrt":
        y = lit.rsqrt(x)
    elif fn == "softplus":
        y = torch.where(x <= 20.0, lit.log1p(lit.exp(x)), x)
    elif fn == "sigmoid":
        y = lit.div(1.0, lit.add(1.0, lit.exp(lit.neg(x))))
    elif fn == "silu":
        y = lit.fdividef(x, lit.add(1.0, lit.exp(lit.neg(x))))
    elif fn == "rcp":
        y = lit.fdividef(torch.ones_like(x), x)
    elif fn == "fdividef_pair":
        other = (_mix64(np.uint64(0xD1B54A32D192ED03) ^ i) >> np.uint64(32)).astype(np.uint32)
        y = lit.fdividef(x, torch.from_numpy(other.view(np.int32).copy()).cuda().view(torch.float32))
    else:
        raise KeyError(fn)
    bits = y.contiguous().view(torch.int32).cpu().numpy().view(np.uint32).astype(np.uint64)
    with np.errstate(over="ignore"):
        return int(_mix64((i << np.uint64(32)) | bits).sum(dtype=np.uint64))


def scalar_sweeps(progress=None, selfcheck: bool = True) -> dict:
    """SHA-256 of the 4096 block sums of each scalar function over all 2^32 fp32 bit patterns. ``selfcheck``
    recomputes five blocks of every function on the host (zero, a subnormal block, 1.0's block, the last
    finite positives, a NaN block) and raises if the kernel's sums are not those."""
    prims = _extension.reference(_extension.live_arch())
    like = torch.zeros(1, dtype=torch.float32, device="cuda")
    out = {}
    for fn in SWEEPS:
        t0 = time.time()
        sums = prims.sweep(fn, like)
        torch.cuda.synchronize()
        if selfcheck:
            host = sums.cpu().numpy().view(np.uint64)
            for block in (0, 3, 0x3F8, 0x7F7, 0xFFF, 0xBF8):
                if int(host[block]) != sweep_block(fn, block):
                    raise BatteryFailure(f"sweep {fn}: block {block:#x} is not the sum of its 2^20 elementwise results")
        out[fn] = hashlib.sha256(sums.cpu().numpy().tobytes()).hexdigest()
        if progress:
            progress(f"  sweep {fn}: {out[fn][:16]}  {time.time() - t0:.1f}s")
    return out


# ------------------------------------------------------------------------------------------ the K16 instruction
#: Operand classes of the instruction probe: (what the bf16 operand bits are, what the fp32 seed is).
MMA_CLASSES = ("normal", "wide-exponents", "cancelling", "subnormal-operands", "zeros", "huge", "seeded-finite",
               "raw-mantissa", "raw-finite", "raw-any")
MMA_CHAINS = 1 << 17


def _mma_operands(cls: str, seed: int, n: int):
    """bf16 operand bit patterns ``A, B`` [n, 128] (uint16), fp32 seed patterns [n] (uint32 or None)."""
    def norm(s, scale=1.0):
        return corpus.bf16_bits(corpus.normalish(s, (n, 128)) * scale)

    def raw16(s):
        return (corpus._raw(s, n * 128) >> np.uint64(48)).astype(np.uint16).reshape(n, 128)

    def raw32(s):
        return (corpus._raw(s, n) >> np.uint64(32)).astype(np.uint32)

    def finite16(x):       # exponent 0xFF (inf / NaN) -> 0xFE
        return np.where((x & 0x7F80) == 0x7F80, x & np.uint16(0xFF7F), x).astype(np.uint16)

    def finite32(x):
        return np.where((x & 0x7F800000) == 0x7F800000, x & np.uint32(0xFF7FFFFF), x).astype(np.uint32)

    if cls == "normal":
        return norm(seed), norm(seed + 1), None
    if cls == "wide-exponents":   # terms of one K16 step spread over ~2^60: alignment / sticky behaviour
        e = np.ldexp(1.0, (corpus._raw(seed + 2, n * 128) % np.uint64(31)).astype(np.int64).reshape(n, 128) - 15)
        return corpus.bf16_bits(corpus.normalish(seed, (n, 128)) * e), \
            corpus.bf16_bits(corpus.normalish(seed + 1, (n, 128)) * e[:, ::-1]), None
    if cls == "cancelling":       # adjacent products of equal magnitude and opposite sign, plus small residue
        a = corpus.normalish(seed, (n, 128))
        b = corpus.normalish(seed + 1, (n, 128))
        a[:, 1::2] = a[:, 0::2]
        b[:, 1::2] = -b[:, 0::2] * (1.0 + corpus.choice(seed + 2, (n, 64), (0.0, 0.0, 2.0 ** -7, -2.0 ** -6)))
        return corpus.bf16_bits(a), corpus.bf16_bits(b), None
    if cls == "subnormal-operands":   # bf16 subnormals (exponent field 0) against ordinary values
        sub = (raw16(seed) & np.uint16(0x807F)).astype(np.uint16)
        pick = (corpus._raw(seed + 2, n * 128) % np.uint64(3) == 0).reshape(n, 128)
        return np.where(pick, sub, norm(seed + 3, 2.0 ** 100)).astype(np.uint16), \
            np.where(pick[:, ::-1], sub[:, ::-1], norm(seed + 4, 2.0 ** -20)).astype(np.uint16), None
    if cls == "zeros":            # +0 / -0 in most positions of either operand
        za = (corpus._raw(seed + 2, n * 128) % np.uint64(4)).reshape(n, 128)
        zb = (corpus._raw(seed + 3, n * 128) % np.uint64(4)).reshape(n, 128)
        a = np.where(za == 0, norm(seed), np.where(za == 1, np.uint16(0x8000), np.uint16(0))).astype(np.uint16)
        b = np.where(zb == 0, norm(seed + 1), np.where(zb == 1, np.uint16(0x8000), np.uint16(0))).astype(np.uint16)
        return a, b, np.where(corpus._raw(seed + 4, n) % np.uint64(2) == 0, np.uint32(0x80000000), np.uint32(0)).astype(np.uint32)
    if cls == "huge":             # finite operands whose products and sums overflow fp32
        return norm(seed, 2.0 ** 70), norm(seed + 1, 2.0 ** 55), None
    if cls == "seeded-finite":    # ordinary operands on an arbitrary finite fp32 accumulator
        return norm(seed), norm(seed + 1), finite32(raw32(seed + 2))
    if cls == "raw-mantissa":     # random sign and mantissa bits, exponents within 2^-24 .. 2^24; seed likewise
        def window16(x):              # exponent field 127 +- 24
            e = (corpus._raw(seed + 5, n * 128) % np.uint64(49)).astype(np.uint16).reshape(n, 128) + np.uint16(103)
            return ((x & np.uint16(0x807F)) | (e << np.uint16(7))).astype(np.uint16)
        s = raw32(seed + 2)
        es = (corpus._raw(seed + 6, n) % np.uint64(81)).astype(np.uint32) + np.uint32(87)   # 2^-40 .. 2^40
        return window16(raw16(seed)), window16(raw16(seed + 1))[:, ::-1].copy(), \
            ((s & np.uint32(0x807FFFFF)) | (es << np.uint32(23))).astype(np.uint32)
    if cls == "raw-finite":       # every finite bf16 pattern, arbitrary finite seed (most results overflow)
        return finite16(raw16(seed)), finite16(raw16(seed + 1)), finite32(raw32(seed + 2))
    if cls == "raw-any":          # every bf16 and fp32 pattern, inf and NaN included
        return raw16(seed), raw16(seed + 1), raw32(seed + 2)
    raise KeyError(cls)


def mma_probe(progress=None, chains: int = MMA_CHAINS) -> dict:
    """``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` alone, as a function of its operands: ``chains``
    K16 chains a class (1 to 8 ascending steps, a third of them with a +0 tail inside the last step) through
    the reference primitive, whose tile has one live A row and one live B column. -> per class the SHA-256 of
    the input patterns and of the fp32 result patterns. The inputs are integer-generated, so the other device
    runs the same operands; ``raw-any`` is the only class with non-finite operands."""
    prims = _extension.reference(_extension.live_arch())
    out = {}
    for i, cls in enumerate(MMA_CLASSES):
        seed = 9000 + 16 * i
        a, b, s = _mma_operands(cls, seed, chains)
        steps = (corpus._raw(seed + 8, chains) % np.uint64(8)).astype(np.int32) + 1
        cut = (corpus._raw(seed + 9, chains) % np.uint64(48)).astype(np.int32)
        valid = np.where(cut < 16, 16 * (steps - 1) + cut + 1, 16 * steps).astype(np.int32)
        A, B = corpus.to_bf16(a, "cuda"), corpus.to_bf16(b, "cuda")
        idx = torch.arange(chains, device="cuda", dtype=I32)
        sd = None if s is None else torch.from_numpy(s.view(np.int32).copy()).cuda().view(torch.float32)
        got = prims.dot(A, B, idx, idx, sd, torch.from_numpy(steps).cuda(), torch.from_numpy(valid).cuda())
        again = prims.dot(A, B, idx, idx, sd, torch.from_numpy(steps).cuda(), torch.from_numpy(valid).cuda())
        if not biteq(got, again):
            raise BatteryFailure(f"mma probe {cls}: the instruction did not repeat on this device")
        bits = got.view(torch.int32).cpu().numpy().view(np.uint32)
        nonfinite = int(((bits & 0x7F800000) == 0x7F800000).sum())
        out[cls] = {"in": corpus.sha_bits(a, b, steps, valid, *(() if s is None else (s,))),
                    "out": hashlib.sha256(bits.tobytes()).hexdigest(), "chains": chains, "nonfinite_results": nonfinite}
        if progress:
            progress(f"  mma {cls}: {out[cls]['out'][:16]}  ({nonfinite} non-finite results of {chains})")
    return out


# ------------------------------------------------------------------------------------------ the twin bundle
def gdn_hashes(progress=None, which: str | None = None) -> dict:
    """Hashes of what one execution's fast kernels produce on the corpus on THIS device (no reference involved)."""
    out = {}
    with execution(which):
        for case in corpus.cases():
            inp = corpus.inputs(case)
            o, st, slots = oneshot(inp)
            out[case.name] = {"in": inp.sha256, "out": corpus.sha(o), "S": corpus.sha(st.S[slots.long()])}
            if progress:
                progress(f"  {case.name} ({_EXECUTION}): {out[case.name]['out'][:16]}")
    return out


def kernel_hashes(progress=None) -> dict:
    """Hashes of what THIS device's fast kernels produce on the corpus (no reference involved). Where the side
    binds two executions they must agree before anything is hashed for the other device."""
    out = None
    for name in executions():
        got = gdn_hashes(progress, name)
        if out is not None and got != out:
            bad = sorted(k for k in got if got[k] != out[k])
            raise BatteryFailure(f"the {name} execution's corpus hashes differ from the {executions()[0]} "
                                 f"execution's on {len(bad)} cases: {bad[:8]}")
        out = got
    conv = {}
    for case in corpus.conv_cases():
        o, state = conv_run(case)
        conv[case.name] = {"in": corpus.conv_inputs(case)[4], "out": corpus.sha(o)}
        if state is not None:
            conv[case.name]["state"] = corpus.sha(state)
    return {"gdn": out, "conv": conv}


def bundle(progress=None) -> dict:
    """Everything the other device's host compares: kernel hashes on the corpus and the scalar fingerprints."""
    return {
        "_README": [
            "Twin bundle of the heterogeneous GDN operators (ops/gdn/hetero_gdn). Written on the device named in "
            "`written_by` by `python -m isoexec.ops.gdn.hetero_gdn.battery write-bundle`; the other side's battery "
            "(`battery.compare`) regenerates the corpus, checks every input hash and must reproduce every hash.",
            "gdn[case].out / .S: bf16 outputs [T, hv, 128] and fp32 boundary states [N, hv, 128, 128] of the "
            "stateful one-call prefill. conv[case].out / .state: bf16 outputs and carried states. sweeps[fn]: "
            "SHA-256 of 4096 block sums over all 2^32 fp32 bit patterns (kernels/reference/prims.cu::sweep). "
            "mma[class].out: fp32 results of 2^17 seeded K16 chains of the tensor-core instruction alone "
            "(battery.mma_probe; class raw-any is the only one with non-finite operands).",
        ],
        "written_by": {**device_info(), "executions": list(executions())},
        "recipe": recipe.record(),
        "conv_recipe": conv_recipe.record(),
        **kernel_hashes(progress),
        "sweeps": scalar_sweeps(progress),
        "mma": mma_probe(progress),
    }


def compare(progress=None) -> dict:
    """This device against the committed twin bundle. Raises on any difference."""
    want = corpus.twin_bundle()
    if want is None:
        raise BatteryFailure(f"{corpus.TWIN_BUNDLE} is missing: nothing to be a twin of")
    if want["recipe"] != recipe.record() or want["conv_recipe"] != conv_recipe.record():
        raise BatteryFailure(f"the twin bundle was written for recipe {want['recipe']} / {want['conv_recipe']}; "
                             f"this tree is {recipe.record()} / {conv_recipe.record()}")
    got = {**kernel_hashes(progress), "sweeps": scalar_sweeps(progress), "mma": mma_probe(progress)}
    bad, n = [], 0
    for section in ("mma", "gdn", "conv"):
        if set(got[section]) != set(want[section]):
            bad.append(f"{section}: case names differ")
        for name, rec in want[section].items():
            for key, value in rec.items():
                n += 1
                if got[section].get(name, {}).get(key) != value:
                    bad.append(f"{section}/{name}.{key}" + (" (the INPUTS differ: the corpus is not portable here)"
                                                           if key == "in" else ""))
    for fn, value in want["sweeps"].items():
        n += 1
        if got["sweeps"].get(fn) != value:
            bad.append(f"sweeps/{fn}")
    if bad:
        raise BatteryFailure(f"{len(bad)} of {n} twin-bundle hashes differ on {device_info()['device']} "
                             f"(bundle written by {want['written_by']['device']}):\n  " + "\n  ".join(bad[:60]))
    return {"twin_bundle_hashes_compared": n, "failed": 0, "written_by": want["written_by"]["device"],
            "this_device": device_info()["device"], "executions": list(executions())}


def write_bundle(progress=None) -> dict:
    if _extension.live_arch() != "sm90":
        raise BatteryFailure("the twin bundle is the HOPPER side's: write it on an sm90 device")
    data = bundle(progress)
    corpus.TWIN_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    corpus.TWIN_BUNDLE.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    corpus.twin_bundle.cache_clear()
    return {"written": str(corpus.TWIN_BUNDLE), "gdn_cases": len(data["gdn"]), "conv_cases": len(data["conv"]),
            "sweeps": len(data["sweeps"]), "mma_classes": len(data["mma"])}


def main(argv) -> int:
    say = lambda s: print(s, flush=True)  # noqa: E731
    what = argv[0] if argv else "reference"
    opt = dict(zip(argv[1::2], argv[2::2]))
    tier = opt.get("--tier", "full")
    i, n = (int(x) for x in opt.get("--shard", "0/1").split("/"))
    names = set(opt["--names"].split(",")) if "--names" in opt else None
    say(f"[hetero-gdn] {what} on {json.dumps(device_info())}")
    which = opt.get("--execution")
    if what == "reference":
        out = reference_corpus(tier, (i, n), say, names, which)
        out["initial_state"] = reference_initial_state(say, which) if i == 0 and names is None else None
    elif what == "invariance":
        out = invariance(tier, (i, n), say, names, which)
    elif what == "cross":
        out = cross_execution(say)
    elif what == "conv":
        out = conv_battery(say)
    elif what == "sweeps":
        out = scalar_sweeps(say)
    elif what == "mma":
        out = mma_probe(say)
    elif what == "bundle":
        out = compare(say)
    elif what == "write-bundle":
        out = write_bundle(say)
    else:
        raise SystemExit(f"unknown battery {what!r}")
    hashes = out.pop("hashes", None) if isinstance(out, dict) else None
    say(f"[hetero-gdn] {what} RESULT: {json.dumps(out)}")
    if hashes is not None and "--hashes" in opt:
        with open(opt["--hashes"], "w") as f:
            json.dump(hashes, f, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
