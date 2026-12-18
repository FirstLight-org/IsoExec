"""Large-M row-parallel site as ONE stream of two launches: the node GEMM with the chunk epilogue, and the fused
push / owner fold / gather kernel as its programmatic dependent (csrc/mm_sm90_chunk.cuh).

Why: the trainer runs with CUDA_DEVICE_MAX_CONNECTIONS=1 (one hardware queue: kernels of different streams never
overlap) and under graphs, so the copy-engine overlap (ce_overlap.py) cannot serve it. Here K2 is resident on the
SMs K1 leaves free (K1 runs on sm_count - R SMs and triggers its dependents at start), and pushes / folds / gathers
each row chunk as soon as its tiles exist -- SM-driven 16-byte NVLink stores and loads, no side stream.

Bits: K1's mainloop is the node launch leaf_node makes (any node config computes the same program); the wire is
the fp32 rank node; the owner folds the W nodes with the policy's cross-rank tree (adjacent pairs in rank order,
fp32 RN adds) and rounds ONCE to bf16 -- the serial owner site's arithmetic. Chunking, R and the config are speed.

Engages: shapes in ``WINS`` (or every shape with ISOEXEC_PIK_CHUNK=1; =0 is the off switch), TP in
``ISOEXEC_PIK_CHUNK_TP`` (default 4,8), M >= ``ISOEXEC_PIK_CHUNK_MIN_M`` (2048), no bias, bf16 root,
fp32 node wire, a P2P group, N % 8 == 0, a single-launch node plan with a chunk build. Agreed once per group.
Under capture it runs only when the buffers already fit (no symmetric allocation inside a capture).
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

ENV_ON = "ISOEXEC_PIK_CHUNK"
ENV_TP = "ISOEXEC_PIK_CHUNK_TP"
ENV_MIN_M = "ISOEXEC_PIK_CHUNK_MIN_M"
ENV_R = "ISOEXEC_PIK_CHUNK_R"          # comm CTAs (SMs withheld from the GEMM)
ENV_CR = "ISOEXEC_PIK_CHUNK_ROWS"      # rows per chunk
ENV_THREADS = "ISOEXEC_PIK_CHUNK_THREADS"
ENV_LAG = "ISOEXEC_PIK_CHUNK_LAG"      # "fold,gather" lags in chunk steps
COUNTS = {"sites": 0, "declined": 0, "natural": 0, "copies": 0}
#: (M, "rs" | "ar", "serial" | "fused") -> launches; printed once at exit when any launch happened (census).
BY_M: dict = {}
_SEEN_BUCKETS: set = set()


def by_m_buckets() -> dict:
    """Launches per M bucket (< 2048, 2048-4096, 4097-8191, >= 8192) and form."""
    out: dict = {}
    for (M, kind, form), n in BY_M.items():
        b = "<2048" if M < 2048 else "2048-4096" if M <= 4096 else "4097-8191" if M < 8192 else ">=8192"
        out[(b, kind, form)] = out.get((b, kind, form), 0) + n
    return out


def _report_at_exit() -> None:
    if BY_M:
        print(f"[ISOEXEC-PIK] rp_chunk launches by M bucket (pid {os.getpid()}): "
              + ", ".join(f"{b} {k} {f}: {n}" for (b, k, f), n in sorted(by_m_buckets().items()))
              + f"; max M {max(m for m, _, _ in BY_M)}", flush=True)


import atexit  # noqa: E402

atexit.register(_report_at_exit)


class ProtocolPoisoned(RuntimeError):
    """The fused site's protocol state (tile counters, epoch, receive area, roots) is out of step on this rank: a
    launch failed after K1 may have stored and counted tiles, or after K2 may have pushed into peers or published a
    root. Every later call on the group raises; nothing falls back (the stale wire / roots would feed the next call,
    and peers may be waiting on this rank's flags)."""
_AGREED: dict = {}          # group rank tuple -> agreed
_AGREED_ID: dict = {}       # id(group) -> (group, agreed): the per-call lookup (no rank-tuple query)
_POISON: dict = {}          # (id(group), device index) -> [reason | None], shared by the group's two form states
_FAULT: list = [None]       # test hook (tests/pik_rp_chunk_gpu.py poison legs): callable(mode) raising inside the site
_STATES: dict = {}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


#: Shapes where the fused site beats the path it replaces (region, H100 trainer TP4, CUDA_DEVICE_MAX_CONNECTIONS=1):
#: (W, N, K_full) -> smallest M measured to win. Speed only (every path computes the same bits); rank-uniform (a
#: function of the shape). ISOEXEC_PIK_CHUNK=0 turns the site off, =1 forces it wherever it applies.
WINS: dict = {
    # 2026-12-12, region harness grid M 4096 / 8192 / 16384, the replaced path -> fused (x of native NCCL):
    (4, 2048, 4096): 4096,    # Qwen3.5-35B o_proj / GDN out_proj: 0.61/0.58/0.54 -> 0.82/0.75/0.67
    (4, 2048, 512): 4096,     # Qwen3.5-35B shared-expert fc2:     0.61/0.60/0.54 -> 0.87/0.82/0.70
    (4, 5120, 6144): 8192,    # Qwen3.8-27B o_proj: 0.54 = 0.59 at M 4096 (tie); 0.55/0.54 -> 0.67/0.73
    (4, 5120, 17408): 8192,   # Qwen3.8-27B down_proj: M 4096 0.59 -> 0.60 (1.5% slower); 0.63/0.64 -> 0.83/0.92
}


def _mode() -> str:
    v = os.environ.get(ENV_ON, "auto").strip().lower()
    if v in ("0", "false", "off", "no"):
        return "off"
    if v in ("1", "true", "on", "yes", "force"):
        return "force"
    return "auto"


def enabled() -> bool:
    return _mode() != "off"


#: The same for the reduce-scatter form (Megatron sequence parallel: rank r keeps rows [r M / W, (r + 1) M / W)).
WINS_RS: dict = {
    # 2026-12-12, region harness SP grid (piece-order K1, R 48, CR 512), absolute us, the replaced path -> fused:
    (4, 2048, 4096): 4096,    # 35B o_proj: M4096 392 -> 279, M8192 449 -> 408, M16384 675 -> 677, M20480 799 -> 727
    (4, 2048, 512): 4096,     # 35B shared fc2: 382 -> 298, 455 -> 402, 659 -> 609, 751 -> 715
    (4, 5120, 6144): 8192,    # 27B o_proj: M8192 889 -> 766, M16384 1603 -> 1200 (M3072 / 4096: 455 -> 451 at best
                              # (R 36, CR 256), 515 -> 559: left off)
    (4, 5120, 17408): 8192,   # 27B down_proj: 1202 -> 1093, 2204 -> 1973 (M3072 590 -> 582 at best, M4096 slower)
}


#: Reduce-scatter shapes where the SERIAL form wins below the WINS_RS threshold: (W, N, K_full) -> smallest M, or
#: (smallest M, largest M).
#: K1 on every SM, then K2 (push + fold, ISOEXEC_PIK_CHUNK_SERIAL_R CTAs) after it: at small M the GEMM cannot
#: spare comm SMs. Same kernels and bits as the fused form; only the launch order changes (bind mode 3, no PDL).
# Empty on purpose, and an entry is not only a speed choice: an entry makes one _State alternate between the serial and
# the fused form by M, which its push flags do not support. A flag's index is (q W + p) R + b (mm_sm90_chunk.cuh),
# with R the push CTAs of the form (64 serial, 24 fused at W 4), and a fold accepts any epoch >= its own. Across a
# change of R one word belongs to different (piece, peer, slice) triples in consecutive calls: a fold can take a fast
# peer's flag of the next call for a push that has not landed (wrong values, no error), and a late push can overwrite
# the next call's flag with the older epoch (that fold then waits forever). ENV_SERIAL is safe: it forces one form for
# the life of the process. The serial form needs its own _State (as rs / ar have) before this table may hold a shape.
# Speed, 2026-12-12, region harness SP grid, 27B o/down at M3072 (R 128, CR 512): forced serial measured 413-439 /
# 549-584 us against the replaced path's 441-446 / 587-619. In paired runs the gain is 1-7%, within run-to-run noise
# (GEMM alone moves 150 -> 172 between runs). CR 128/256/768/1024 and R 64/96 are the same or worse. M4096 is at parity.
SERIAL_RS: dict = {}
ENV_SERIAL = "ISOEXEC_PIK_CHUNK_SERIAL"      # 1: force the serial form wherever the site runs (tests, sweeps)
ENV_SERIAL_R = "ISOEXEC_PIK_CHUNK_SERIAL_R"


def _serial(W: int, M: int, N: int, K: int, rs: bool) -> bool:
    if os.environ.get(ENV_SERIAL, "").strip() == "1":
        return True
    if not rs or _mode() == "force":
        return False
    m = SERIAL_RS.get((W, N, K))
    if m is None:
        return False
    lo, hi = m if isinstance(m, tuple) else (m, None)      # (smallest M, largest M) or smallest M
    return M >= lo and (hi is None or M <= hi) and not ((W, N, K) in WINS_RS and M >= WINS_RS[(W, N, K)])


def wins(W: int, M: int, N: int, K: int, rs: bool = False) -> bool:
    """Whether the fused site is selected for this shape (auto mode: the WINS tables; force: always)."""
    if _mode() == "force":
        return True
    m0 = (WINS_RS if rs else WINS).get((W, N, K))
    return (m0 is not None and M >= m0) or _serial(W, M, N, K, rs)


def _tps() -> tuple:
    return tuple(int(t) for t in os.environ.get(ENV_TP, "4,8").split(",") if t.strip())


def _knobs(W: int, N: int, BM: int, rs: bool = False, serial: bool = False) -> dict:
    R = (_env_int(ENV_SERIAL_R, 0) or 128) if serial else (_env_int(ENV_R, 0) or (48 if W == 4 else 40))
    cr = _env_int(ENV_CR, 0) or 512
    cr = max(BM, -(-cr // BM) * BM)
    lag = os.environ.get(ENV_LAG, "1,2").split(",")
    # role split (push / fold / gather CTAs, R / 3 each; a reduce-scatter has no gather: R / 2 each) unless
    # ISOEXEC_PIK_CHUNK_ROLES=0
    roles = _env_int("ISOEXEC_PIK_CHUNK_ROLES", 1)
    nr = 2 if rs else 3
    if roles:
        R = max(nr, R // nr * nr)
    lag_fold, lag_gather = int(lag[0]), int(lag[1])
    if lag_fold < 0 or lag_gather < 0 or (not rs and not roles and lag_gather < lag_fold):
        # The unified walk (ROLES=0) of the all-reduce form runs steps 0 .. pieces - 1 + lag_gather: a CTA folds its
        # own piece f at step f + lag_fold and gathers a peer's piece g at step g + lag_gather, where it WAITS for
        # that peer's fold. With lag_gather < lag_fold every rank waits in a gather for a root its peer folds at a
        # later step (and the last folds are past the walk's end): the group hangs in K2. Refused here, before any
        # launch, on every rank alike (the knob is part of the agreed configuration).
        raise ValueError(f"pik.rp_chunk: {ENV_LAG}={','.join(lag)!r} with ISOEXEC_PIK_CHUNK_ROLES=0 would deadlock "
                         "the all-reduce form: it needs 0 <= fold lag <= gather lag")
    return dict(R=R, CR=cr, threads=_env_int(ENV_THREADS, 512), lag_fold=lag_fold, lag_gather=lag_gather,
                role_ctas=R // nr if roles else 0)


#: Every knob a rank-local decision of this site reads (enable / force, TP list, M floor, comm CTAs, rows per chunk,
#: threads, roles, lags, serial form and its R, forced node config). Process constants: agreed once per group,
#: each by its canonical value (``_CANON``); a group whose ranks differ in one does not run (``ConfigDiverged``).
_KNOBS = (ENV_ON, ENV_TP, ENV_MIN_M, ENV_R, ENV_CR, ENV_THREADS, ENV_LAG, ENV_SERIAL, ENV_SERIAL_R,
          "ISOEXEC_PIK_CHUNK_ROLES", "ISOEXEC_PIK_CHUNK_CONFIG")


class ConfigDiverged(RuntimeError):
    """The ranks of one group resolved different values for a knob or a shape table of the fused site. The site is
    a collective whose launch sequence and buffer shapes follow from them, so nothing may run on such a group: every
    rank raises this, with the same message (the diverging keys, and which ranks hold which value)."""


def _canon_lag():
    lag = os.environ.get(ENV_LAG, "1,2").split(",")
    return int(lag[0]), int(lag[1])            # order matters: (fold lag, gather lag), as _knobs reads them


#: How each knob enters the agreement: the value the site's decisions actually read (so "1" and "true" agree, and
#: "1,2" and "2,1" of an ordered knob do not). One entry per knob of ``_KNOBS``.
_CANON: dict = {
    ENV_ON: _mode,                                                  # auto / force / off
    ENV_TP: lambda: tuple(sorted(set(_tps()))),                     # a membership test: order-free
    ENV_MIN_M: lambda: _env_int(ENV_MIN_M, 2048),
    ENV_R: lambda: _env_int(ENV_R, 0),
    ENV_CR: lambda: _env_int(ENV_CR, 0),
    ENV_THREADS: lambda: _env_int(ENV_THREADS, 512),
    ENV_LAG: _canon_lag,
    ENV_SERIAL: lambda: os.environ.get(ENV_SERIAL, "").strip() == "1",
    ENV_SERIAL_R: lambda: _env_int(ENV_SERIAL_R, 0),
    "ISOEXEC_PIK_CHUNK_ROLES": lambda: _env_int("ISOEXEC_PIK_CHUNK_ROLES", 1),
    "ISOEXEC_PIK_CHUNK_CONFIG": lambda: os.environ.get("ISOEXEC_PIK_CHUNK_CONFIG", "").strip(),
}
#: The shape tables (code, not environment: they differ when two ranks run different trees)
_TABLES = ("WINS", "WINS_RS", "SERIAL_RS")
#: One rank's canonical configuration on the wire: UTF-8 JSON, zero padded. A value longer than ``_WIRE_VALUE``
#: characters travels as its SHA-256 (still exact for the comparison), which bounds the record.
_WIRE_BYTES = 4096
_WIRE_VALUE = 160


def _resolved_config(device, p2p: bool) -> dict:
    """This rank's canonical configuration of the site, key -> string: every knob as the site's decisions read it
    (``_CANON``), the shape tables, and the facts of this rank the site needs (device, transport). Two ranks whose
    records are equal make the same decision, in the same order, with the same buffer shapes, for every call."""
    import hashlib

    def enc(fn):
        try:
            v = repr(fn())
        except Exception as e:  # noqa: BLE001 -- a malformed value must reach the comparison, not raise on one rank
            v = f"invalid ({type(e).__name__}: {e})"
        return v if len(v) <= _WIRE_VALUE else "sha256:" + hashlib.sha256(v.encode()).hexdigest()

    cfg = {k: enc(_CANON[k]) for k in _KNOBS}
    for t in _TABLES:
        cfg["table:" + t] = enc(lambda t=t: sorted(globals()[t].items()))
    cfg["device:capability"] = enc(lambda: tuple(torch.cuda.get_device_capability(device)))
    cfg["device:sm_count"] = enc(lambda: torch.cuda.get_device_properties(device).multi_processor_count)
    cfg["transport:p2p"] = repr(bool(p2p))
    return cfg


def _encode_config(cfg: dict) -> torch.Tensor:
    import json

    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    if len(blob) + 4 > _WIRE_BYTES:       # cannot happen: len(_KNOBS) + 6 values of at most _WIRE_VALUE characters
        raise AssertionError(f"pik.rp_chunk: configuration record of {len(blob)} bytes exceeds {_WIRE_BYTES}")
    wire = torch.zeros(_WIRE_BYTES, dtype=torch.uint8, device="cpu")   # host record; the caller moves it to the group
    wire[:4 + len(blob)] = torch.tensor(list(len(blob).to_bytes(4, "little") + blob), dtype=torch.uint8, device="cpu")
    return wire


def _decode_config(row: torch.Tensor) -> dict:
    import json

    raw = bytes(row.tolist())
    return json.loads(raw[4:4 + int.from_bytes(raw[:4], "little")].decode())


def _diverging(cfgs: list, ranks) -> dict:
    """key -> [(value, [ranks holding it]), ...] for every key whose value is not the same on every rank (a key one
    rank does not have at all -- another tree -- reads ``<absent>``)."""
    out = {}
    for k in sorted(set().union(*cfgs)):
        by: dict = {}
        for r, c in zip(ranks, cfgs):
            by.setdefault(c.get(k, "<absent>"), []).append(r)
        if len(by) > 1:
            out[k] = sorted(by.items(), key=lambda kv: kv[1])
    return out


def _agreed(group, device):
    """Whether the site may run on ``group``: the SAME answer on every rank. Called by every rank before any
    rank-local decision of the site (env, TP list, M floor, wins table, layout), so a rank whose configuration
    differs cannot leave the site alone while its peers enter it.

    ONE all-gather per group (never per call: the answer is cached, and a call that already ran once does not come
    here at all) of every rank's canonical configuration (``_resolved_config``), compared key by key on every rank:
      * a knob or shape table that differs raises ``ConfigDiverged`` on every rank, naming each diverging key and
        the ranks holding each value. No fallback: the knobs also shape what the fallback sites do not know about;
      * a rank that is not SM90, has another SM count, or has no P2P transport turns the site off for the whole
        group (logged with the key and the ranks): hardware, not configuration, and every other site still applies;
      * the off switch on every rank: off, silently.
    None: not decided yet and the stream is capturing (no collective inside a capture; the caller declines)."""
    hit = _AGREED_ID.get(id(group))
    if hit is not None and hit[0] is group:
        return hit[1]
    from . import lane as _lane

    key = _lane._group_key(group)
    got = _AGREED.get(key)
    if isinstance(got, ConfigDiverged):
        raise got                 # decided once; every rank holds the same error
    if got is not None:
        _AGREED_ID[id(group)] = (group, got)
        return got
    if _lane._capturing():
        return None             # every rank captures the same graph: the eager calls decide, before any capture
    from . import allreduce as _ar

    mine = _encode_config(_resolved_config(device, bool(_ar.p2p_available(group)))).to(device)
    world = dist.get_world_size(group)
    allv = torch.empty((world, mine.numel()), dtype=torch.uint8, device=device)
    dist.all_gather_into_tensor(allv, mine, group=group)
    cfgs = [_decode_config(r) for r in allv.cpu()]
    ranks = list(key) if isinstance(key, tuple) and len(key) == world else list(range(world))
    diff = _diverging(cfgs, ranks)
    hard = {k: v for k, v in diff.items() if not k.startswith(("device:", "transport:"))}
    if hard:
        lines = "".join(f"\n  {k}: " + "; ".join(f"ranks {rs} = {v}" for v, rs in vals) for k, vals in hard.items())
        err = ConfigDiverged(
            f"pik.rp_chunk: the ranks of group {key} resolved different configurations of the fused row-parallel "
            f"site. Its launch sequence and buffer shapes follow from these values, so every rank must run with the "
            f"same ones:{lines}")
        _AGREED[key] = err
        raise err
    sm90 = all(c["device:capability"] == repr((9, 0)) for c in cfgs)
    got = not diff and sm90 and all(c["transport:p2p"] == repr(True) for c in cfgs) and _mode() != "off"
    if diff or (not got and _mode() != "off"):
        why = "; ".join(f"{k}: " + ", ".join(f"ranks {rs} = {v}" for v, rs in vals) for k, vals in diff.items())
        same = {k: cfgs[0][k] for k in ("device:capability", "device:sm_count", "transport:p2p")}
        print(f"[ISOEXEC-PIK] rp_chunk off for group {key}: it needs SM90, one SM count and a P2P transport on every "
              f"rank ({why or f'every rank: {same}'})", flush=True)
    _AGREED[key] = got
    _AGREED_ID[id(group)] = (group, got)     # strong ref: the id cannot be reused while the entry lives
    return got


class _State:
    """Per (group, device, form): symmetric receive area recv [M*N] fp32, roots T [M*N/W rounded up] bf16, push
    flags and root flags (u32), and local node plane / tile counters / control words. Grown collectively.

    One state per FORM (all-reduce / reduce-scatter): the two forms lay out recv differently (the reduce-scatter
    alternates halves by epoch, the all-reduce always starts at 0) and their reuse arguments ("Ordering / reuse" in
    mm_sm90_chunk.cuh) each cover a sequence of calls of their own form only. Sharing one recv would let an
    all-reduce right after a reduce-scatter push into an owner's area while that owner still folds the reduce-scatter
    there.
    Separate states (own buffers, flags, counters and epoch) make every state's call sequence single-form.

    Lifetime under CUDA graphs: a graph captured a launch with this state's raw pointers (node, cnt, recv, T, pf,
    gf and the peers' views) and the control words. A later eager call that needs more room re-allocates; the
    buffers a graph captured are then RETIRED (kept alive with their symmetric handles) instead of freed, so a
    replay never touches memory the allocator handed to someone else. Replays of an old graph and calls on the new
    buffers share ``ctl`` (the epoch only advances), so a flag a replay waits for (== its epoch) can only come from
    that replay's own pushes. Retiring is decided collectively at the re-allocation (any rank captured -> every rank
    retires)."""

    def __init__(self, group, device, rs: bool = False):
        self.group, self.device, self.rs = group, device, rs
        self.W = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.cap: dict = {}
        # one poison record per (group, device), shared by both forms: a failed launch of either form is fatal for
        # every later call of the site on the group
        self._poison = _POISON.setdefault((id(group), device.index), [None])
        self.prep = _LRU(_PREP_CAP)
        self.captured = False       # the current buffers were captured into a graph (this rank)
        self.retired: list = []     # earlier buffer sets a graph captured: alive as long as the state
        self.graph_owned: list = [] # host-built per-shape tensors (piece-order permutations) a graph captured
        self.grows = 0
        self.refused = False        # a setup of this state was refused for a setup skew, on every rank of the group
        from isoexec.ops.mm.mm_sm90._extension import extension

        self.ext = extension()
        self.ctl = torch.zeros(2, dtype=torch.int32, device=device)

    @property
    def poisoned(self):
        return self._poison[0]

    @poisoned.setter
    def poisoned(self, why):
        self._poison[0] = why

    @staticmethod
    def sizes(W: int, M: int, N: int, n_chunks: int, R: int, CR: int, rs: bool = False) -> dict:
        # pieces per owner: all-reduce, chunk c -> owner c % W; reduce-scatter, each owner's M / W rows in pieces
        nq = -(-(M // W) // CR) if rs else -(-n_chunks // W)
        # reduce-scatter: recv is two halves (call epoch e on half e & 1: a slow owner may still fold call e while a
        # fast rank pushes call e + 1, see mm_sm90_chunk.cuh "Ordering / reuse"); each half fits this call
        return dict(node=M * N, cnt=n_chunks, recv=(2 if rs else 1) * nq * W * CR * N, T=nq * CR * N, pf=nq * W * R,
                    gf=nq * R)

    def fits(self, need: dict) -> bool:
        return all(need[k] <= self.cap.get(k, 0) for k in need)

    def _buffers(self) -> tuple:
        return (self.node, self.cnt, self.recv, self.T, self.pf, self.gf, self.recv_p, self.T_p, self.pf_p,
                self.gf_p, self._handles)

    def ensure(self, need: dict):
        """Collective (every rank of the group, same ``need``: the shape is rank-uniform), never under capture.

        ``SymmetricSetupSkew`` (raised on every rank alike) leaves the state as it was: the new areas replace the old
        ones only after the last rendezvous, so the shapes that already fit keep matching buffers on every rank."""
        if self.fits(need):
            return
        from torch.distributed import _symmetric_memory as symm_mem
        from isoexec.ops.collectives.symm_setup import rendezvous

        torch.cuda.synchronize(self.device)
        W = self.W
        retire = False
        if self.cap:
            # One collective BEFORE anything is released. It completes only after every rank passed the synchronize
            # above, i.e. after every rank's K2 of the previous call: until then a slower peer may still gather from
            # this rank's T / read its root flags (all-reduce form), and releasing them here would let the new
            # (zeroed) flag areas land in memory that peer still reads. It also carries the retire decision: any
            # rank's graph holds these buffers -> every rank keeps its own (a replay pushes into the peers').
            f = torch.tensor([int(self.captured)], dtype=torch.int32, device=self.device)
            dist.all_reduce(f, op=dist.ReduceOp.MAX, group=self.group)
            retire = bool(int(f.item()))
        c = {k: max(v, self.cap.get(k, 0)) for k, v in need.items()}
        recv = symm_mem.empty((c["recv"],), dtype=torch.float32, device=self.device)
        T = symm_mem.empty((c["T"],), dtype=torch.bfloat16, device=self.device)
        pf = symm_mem.empty((c["pf"],), dtype=torch.int32, device=self.device)
        gf = symm_mem.empty((c["gf"],), dtype=torch.int32, device=self.device)
        pf.zero_()
        gf.zero_()
        hR = rendezvous(recv, self.group, site="pik.rp_chunk.recv")
        hT = rendezvous(T, self.group, site="pik.rp_chunk.roots")
        hP = rendezvous(pf, self.group, site="pik.rp_chunk.pflag")
        hG = rendezvous(gf, self.group, site="pik.rp_chunk.gflag")
        if retire:
            self.retired.append(self._buffers())
            mib = sum(t.numel() * t.element_size() for t in self._buffers()[:6]) / 2**20
            print(f"[ISOEXEC-PIK] rp_chunk ({'rs' if self.rs else 'ar'}) grows after a CUDA graph captured its "
                  f"buffers: {mib:.1f} MiB retired for the graph's lifetime (total retired sets "
                  f"{len(self.retired)}); size the site before capture to avoid this", flush=True)
        self.recv, self.T, self.pf, self.gf = recv, T, pf, gf
        self._handles = (hR, hT, hP, hG)
        self.node = torch.empty((c["node"],), dtype=torch.float32, device=self.device)
        self.cnt = torch.zeros((c["cnt"],), dtype=torch.int32, device=self.device)
        self.recv_p = [hR.get_buffer(p, (c["recv"],), torch.float32).data_ptr() for p in range(W)]
        self.T_p = [hT.get_buffer(p, (c["T"],), torch.bfloat16).data_ptr() for p in range(W)]
        self.pf_p = [hP.get_buffer(p, (c["pf"],), torch.int32).data_ptr() for p in range(W)]
        self.gf_p = [hG.get_buffer(p, (c["gf"],), torch.int32).data_ptr() for p in range(W)]
        self.cap = c
        self.captured = False
        self.grows += 1
        # the reduce-scatter's half: from the capacity (the same on every rank), not from the call, so the halves of
        # calls of different shapes never overlap; a re-allocation is collective and synchronized (above)
        self.recv_half = c["recv"] // 2
        torch.cuda.synchronize(self.device)
        hR.barrier()


class _LRU(dict):
    """A dict bounded to ``cap`` entries, least recently inserted / refreshed first out. Eviction only drops a
    cache: a miss re-derives the same entry with no collective (every group-agreed decision is cached elsewhere)."""

    def __init__(self, cap: int):
        super().__init__()
        self.cap = cap

    def put(self, key, value):
        self.pop(key, None)
        self[key] = value
        while len(self) > self.cap:
            del self[next(iter(self))]
        return value


#: bounded per-shape caches: a trainer with variable sequence lengths makes one entry per distinct M
_PREP_CAP = 64
_FAST_CAP = 256


def release_group(group) -> None:
    """Drop every state and cache of the site for ``group``: its buffers (retired sets included), per-shape caches
    and strong references to the group, the copy-engine overlap's (ce_overlap.release_group) and the reduce-scatter
    plan memo's entries (allreduce.release_group). Call on every rank before the group is destroyed; a graph that
    captured one of its launches must be gone first. The group's agreement (keyed by its ranks) stays: a group rebuilt
    with the same ranks needs no new collective."""
    from . import allreduce as _ar
    from . import ce_overlap as _ce
    from . import lane as _lane

    _ar.release_group(group)
    _ce.release_group(group)
    gid = id(group)
    _lane._KEYS.pop(gid, None)
    for k in [k for k in _STATES if k[0] == gid]:
        del _STATES[k]
    for k in [k for k in _FAST if k[0] == gid]:
        del _FAST[k]
    for k in [k for k in _POISON if k[0] == gid]:
        del _POISON[k]
    _AGREED_ID.pop(gid, None)


#: node configs with a chunk-epilogue build, by leaves per rank (speed only: every node config computes the same
#: program; the chunk epilogue needs a cooperative tile)
_CHUNK_FALLBACK = {1: "co_128x128_f32", 2: "co_128x128_t1_f32", 4: "co_128x128_t2_f32"}


def _prepare(st, M, N, kl, m, xdt, wdt, rs=False, serial=False):
    if xdt is not torch.bfloat16 or wdt is not torch.bfloat16 or N % 8 or m < 1 or kl % m or (kl // m) % 64:
        return False
    from isoexec.ops.mm.mm_sm90 import ops as sm90
    from isoexec.ops.mm.mm_sm90 import segments as seg

    names = sm90.config_names()
    chunk = set(st.ext.chunk_configs())
    launch = sm90.node_launch(M, N, m, kl, torch.float32)
    forced = os.environ.get("ISOEXEC_PIK_CHUNK_CONFIG", "").strip()
    if forced:
        name, swz, ras = seg.parse_choice(forced)
        seg_tiles = (kl // m) // seg.SEGMENT_ALIGN if m > 1 else 0
        cid = sm90.config_ids()[name]
    elif launch is not None and names[launch[0]] in chunk:
        cid, seg_tiles, _rl, swz, ras = launch
    else:
        name = _CHUNK_FALLBACK.get(m)
        if name is None:
            return False
        cid, seg_tiles, swz, ras = sm90.config_ids()[name], ((kl // m) // seg.SEGMENT_ALIGN if m > 1 else 0), 4, 0
    spec = seg._CONFIGS[names[cid]]
    if names[cid] not in chunk or (1 << spec.levels) < m or (m == 1) != (seg_tiles == 0):
        return False
    k = _knobs(st.W, N, spec.block_m, rs, serial)
    n_chunks = -(-M // k["CR"])
    sms = sm90.device_sm_count()
    # the serial form's K2 starts after K1 has finished: nothing to overlap, so K1 runs over x in its own row order
    # (natural layout, no permutation copy); the overlapped form permutes x into piece order. Same rows, same bits.
    return dict(cid=cid, seg=seg_tiles, swz=swz, ras=ras, n_chunks=n_chunks, gemm_ctas=sms if serial else sms - k["R"],
                serial=serial, natural=int(bool(rs and serial)), **k)


def _piece_order(M: int, W: int, CR: int, dev) -> torch.Tensor:
    """Row permutation of the reduce-scatter form: q major over the pieces of the W owner blocks of M / W rows."""
    Mr = M // W
    parts = []
    for q0 in range(0, Mr, CR):
        rq = min(CR, Mr - q0)
        for o in range(W):
            parts.append(torch.arange(o * Mr + q0, o * Mr + q0 + rq, dtype=torch.int64))
    return torch.cat(parts).to(dev)


def row_parallel_rs(x2, w, *, plan, tp_size, group, out_dtype, mode: int = 0):
    """The reduce-scatter form (sequence parallel): this rank's rows [rank M / W, (rank + 1) M / W) of the bf16
    root, [M / W, N]; push + owner fold only (no gather). None when it does not apply (same bits elsewhere)."""
    if x2.shape[0] % tp_size:
        return None
    return row_parallel(x2, w, plan=plan, tp_size=tp_size, group=group, bias=None, out_dtype=out_dtype, mode=mode,
                        rs=True)


#: Steady-state calls: (group, device, M, N, K_local, W, rs, m, bf16 leaves, dtypes) -> (state, prep) of an admitted shape,
#: filled by the first call that launched it, or False for a shape the agreed knobs leave to the next site. A hit
#: skips the env reads, the WINS / serial decisions, the prep lookup and the buffer fit check (buffers only grow, so
#: a shape that fit once still fits). The knobs (ISOEXEC_PIK_CHUNK*) are read once per shape: they are process
#: constants, agreed across the group on first use.
_FAST = _LRU(_FAST_CAP)


def _launch(st, prep, x2, w, rs: bool, mode: int):
    """K1 (+ K2) of an admitted shape. Raises ProtocolPoisoned on any host failure once a launch may have begun."""
    dev = x2.device
    M, N = x2.shape[0], w.shape[0]
    # Memory layout never decides whether the site runs (a rank-local fact: one rank declining alone would leave its
    # peers waiting in K2): a strided operand is copied, the same values, the same bits.
    if not x2.is_contiguous():
        x2 = x2.contiguous()
        COUNTS["copies"] += 1
    if w.stride(1) != 1:
        w = w.contiguous()
        COUNTS["copies"] += 1
    xk = x2
    capturing = torch.cuda.is_current_stream_capturing()
    if rs and not prep["natural"]:
        # K1 runs over x's rows in piece order (q major: piece (q, o) = rank o's rows [q CR, q CR + rows_q) of its
        # block), so it finishes the pieces in the order K2 pushes them (rows are independent: same bits)
        xk = x2.index_select(0, prep["perm"])
        if capturing and not prep.get("graph_owned"):
            prep["graph_owned"] = True
            st.graph_owned.append(prep["perm"])     # the graph reads it: outlives any cache eviction
    out = torch.empty((M // st.W if rs else M, N), dtype=torch.bfloat16, device=dev)   # before K1, alive past K2
    if capturing:
        st.captured = True                          # a graph now holds these buffers (retired, not freed, on growth)
    try:
        if _FAULT[0] is not None:
            _FAULT[0](mode)                     # test hook: an injected host failure between / around the launches
        st.ext.rp_chunk(prep["cid"], xk, w, st.node, out, prep["seg"], prep["swz"], prep["ras"], prep["gemm_ctas"],
                        prep["R"], prep["threads"], prep["CR"], st.W, st.rank, st.recv_p, st.T_p, st.pf_p, st.gf_p,
                        st.cnt, st.ctl, prep["lag_fold"], prep["lag_gather"], 0 if rs else 1,
                        3 if (prep["serial"] and mode == 0) else mode, prep["role_ctas"], prep["natural"],
                        st.recv_half if rs else 0)
    except BaseException as e:
        # From here on K1 may have counted tiles and K2 may have pushed into peers / published roots, and peers may
        # be waiting on this rank: FATAL for the group, never a fallback.
        st.poisoned = f"{type(e).__name__}: {e}"
        raise ProtocolPoisoned(f"pik.rp_chunk: launch failed, group protocol poisoned ({st.poisoned})") from e
    COUNTS["sites"] += 1
    COUNTS["natural"] += prep["natural"]
    k = (M, "rs" if rs else "ar", "serial" if prep["serial"] else "fused")
    n = BY_M.get(k)
    BY_M[k] = 1 if n is None else n + 1
    if n is None:
        b = "<2048" if M < 2048 else "2048-4096" if M <= 4096 else "4097-8191" if M < 8192 else ">=8192"
        if (b, k[1], k[2]) not in _SEEN_BUCKETS:   # first launch in this bucket: one line (census, eager)
            _SEEN_BUCKETS.add((b, k[1], k[2]))
            print(f"[ISOEXEC-PIK] rp_chunk first launch in M bucket {b} ({k[1]}, {k[2]}): M={M} N={N} W={st.W}",
                  flush=True)
    return out


def _declined(why: str, M: int, N: int, rs: bool) -> None:
    COUNTS["declined"] += 1
    k = (why, rs)
    if k not in _DECLINE_SEEN:          # once per reason and form: the decline is rank-uniform (agreed inputs only)
        _DECLINE_SEEN.add(k)
        print(f"[ISOEXEC-PIK] rp_chunk declined ({'rs' if rs else 'ar'}, {why}): M={M} N={N}; the next site runs "
              f"(same bits)", flush=True)


_DECLINE_SEEN: set = set()


def row_parallel(x2, w, *, plan, tp_size, group, bias, out_dtype, mode: int = 0, rs: bool = False):
    """The fused site, or None when it does not apply (the caller runs the next site; same bits).

    Every rank of the group makes the same decision for the same call, before the site's first communication:
      1. the call's own arguments (bias, root dtype, leaf dtype, device type): the same on every rank by the
         caller's contract;
      2. ``_agreed``: one collective per group that compares every rank's canonical configuration key by key (mode
         auto / force / off, TP list, M floor, every knob including ISOEXEC_PIK_CHUNK_CONFIG, the WINS tables, SM90,
         SM count, P2P) and raises ``ConfigDiverged`` on every rank when a knob or table differs. Only after it are
         the knobs read locally (M floor, TP list, wins, serial form, node plan);
      3. the shape and dtypes (rank-uniform), the buffer capacity (grown collectively: the same on every rank; a
         growth refused for a setup skew is refused on every rank) and whether the stream is capturing (every rank
         captures the same graph).
    Memory layout never decides: a strided operand is copied (``_launch``), the same bits."""
    M = x2.shape[0]
    dev = x2.device
    if bias is not None or out_dtype is not torch.bfloat16:
        return None
    fkey = (id(group), dev.index, M, w.shape[0], x2.shape[1], tp_size, rs, plan.leaves_per_rank(tp_size),
            plan.bf16_leaves, x2.dtype, w.dtype)
    fast = _FAST.get(fkey)
    if fast is False:
        return None
    if fast is not None:
        st, prep = fast
        if st.poisoned:
            raise ProtocolPoisoned(f"pik.rp_chunk: group protocol poisoned earlier ({st.poisoned}); refusing every call")
        return _launch(st, prep, x2, w, rs, mode)
    if plan.bf16_leaves or not x2.is_cuda:
        return None
    ok = _agreed(group, dev)
    if ok is None:                          # undecided inside a capture: nothing collective may run here
        # (log only where this rank's own view says the site would have applied; the decision itself is uniform)
        if (M >= _env_int(ENV_MIN_M, 2048) and tp_size in _tps() and enabled()
                and wins(tp_size, M, w.shape[0], x2.shape[1] * tp_size, rs)):
            _declined("the group has not agreed on the site before this capture (run a call eagerly first)", M,
                      w.shape[0], rs)
        return None
    if not ok:
        return None
    if (M < _env_int(ENV_MIN_M, 2048) or tp_size not in _tps()
            or not wins(tp_size, M, w.shape[0], x2.shape[1] * tp_size, rs)):
        _FAST.put(fkey, False)  # the agreed knobs and tables leave this shape to the next site, every call
        return None
    poison = _POISON.get((id(group), dev.index))
    if poison is not None and poison[0]:
        raise ProtocolPoisoned(f"pik.rp_chunk: group protocol poisoned earlier ({poison[0]}); refusing every call")
    st = _STATES.get((id(group), dev.index, rs))
    if st is None:
        st = _STATES[(id(group), dev.index, rs)] = _State(group, dev, rs)
    N, kl = w.shape[0], x2.shape[1]
    m = plan.leaves_per_rank(tp_size)
    serial = _serial(tp_size, M, N, kl * tp_size, rs)
    key = (M, N, kl, m, x2.dtype, w.dtype, rs, serial)
    prep = st.prep.get(key)
    if prep is None:
        prep = st.prep.put(key, _prepare(st, M, N, kl, m, x2.dtype, w.dtype, rs, serial))
    if prep is False:
        _declined("no chunk node plan for the shape", M, N, rs)
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    if rs and not prep["natural"] and prep.get("perm") is None:
        if capturing:
            _declined("piece order not built before the capture (run the shape eagerly first)", M, N, rs)
            return None
        prep["perm"] = _piece_order(M, st.W, prep["CR"], dev)
    need = _State.sizes(st.W, M, N, prep["n_chunks"], prep["R"], prep["CR"], rs)
    if not st.fits(need):
        if capturing:
            _declined("buffers too small inside a capture (run the shape eagerly first)", M, N, rs)
            return None
        if not st.refused:
            from isoexec.ops.collectives.symm_setup import SymmetricSetupSkew

            try:
                st.ensure(need)
            except SymmetricSetupSkew:      # raised on every rank of the group: all decline together, now and later
                st.refused = True
        if st.refused:
            _declined("symmetric setup refused for a setup skew, on every rank of the group", M, N, rs)
            return None
    out = _launch(st, prep, x2, w, rs, mode)
    _FAST.put(fkey, (st, prep))
    return out
