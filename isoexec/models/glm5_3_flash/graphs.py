"""Captured decode steps of the GLM-5.3-Flash engine: a CHAIN of CUDA-graph segments with host breaks between them.

A decode step is one CUDA graph when nothing in it needs the host: TP 1 / EP 1 (the MoE is the grouped,
host-sync-free ``moe.glm_checkpoint_sm100.ue8m0.moe``), and TP > 1 / EP 1 over NCCL. Two things need the host
between kernels of one step:

* the size class of the EP exchange (EP > 1): ``ep.choose_capacity`` reads the group's largest per-owner route count
  (one host synchronisation, a collective) AFTER the router of that MoE layer and BEFORE its exchange. The exchange
  itself (``ep.ep_moe_forward_capacity``) is captured once per capacity of the ladder (``Rungs``), and the break
  replays the graph of the chosen capacity;
* a collective of the multiplexed transports (``parallel.Multiplex``: logical ranks as threads of one process) is a
  barrier between threads, not a kernel.

``Chain`` records such a step as vLLM's breakable capture does (``vllm.compilation.breakable_cudagraph``): a break
ends the segment being captured, runs on the host, and a new segment begins; a replay runs the segments and the breaks
in order. Everything a later segment or a break reads lives at a fixed address (a tensor of an earlier segment, kept
alive by the chain, or a persistent buffer). A ``Chain`` has the methods ``torch.cuda.graph`` calls on a
``torch.cuda.CUDAGraph`` (``capture_begin`` / ``capture_end`` / ``replay``), so vLLM's FULL-graph capture and replay
drive it unchanged (``installed_for_vllm``).

The segments of a chain share one memory pool, so a tensor of a later segment may occupy memory that an earlier
segment used for a temporary: its contents are valid from the segment that writes it until the chain's NEXT replay
reaches that earlier segment, which is all the chain's own order needs. Anything outside the chain (another logical
rank of the multiplexed transports) must therefore take what it reads before the owner runs on: the multiplexed
exchange copies inside its barrier (``parallel.Multiplex``). (Measured: a rank that read its peer's K-shard root
after the peer had begun its next replay got clobbered bytes.)

During a capture nothing executes: a segment's kernels are only recorded, so the tensors a break would read hold no
values yet. A break therefore states what it does at capture (``at_capture``: prepare, never read step data) and
what it does at every replay (``fn``).

ONE POOL FOR A RANK'S EXCHANGE GRAPHS (``SharedPool``). Every captured EP exchange of a rank -- every MoE
layer x capture size x capacity of the ladder -- is captured into one memory pool (``torch.cuda.graph_pool_handle``,
the ``pool=`` argument of ``CUDAGraph.capture_begin``; vLLM shares one pool over the capture sizes of its step
graphs the same way). What sharing means in torch's allocator: a block that one capture freed is handed to a later
capture of the same pool, so two graphs of a pool address the SAME device memory for different tensors; a replay of
one overwrites whatever another left there. torch's own rule (graphs of one pool are replayed in capture order,
never concurrently) does not hold here -- a step replays ONE capacity per MoE layer, in an order the routes decide.
The invariant this module relies on instead, and how it is enforced:

  I1  an exchange graph reads from the pool only what it wrote itself earlier in the SAME replay. Its inputs (home
      rows, router ids and weights, the expert operands) live outside the pool: in the enclosing step chain's pool
      or in ordinary memory. Enforced: ``SharedPool.admit`` refuses (``GLM_EXCHANGE_POOL_ALIAS``) a capture whose
      enclosing chain uses this very pool; the pool's handle is created here and handed to nothing else.
  I2  nothing of an exchange graph is read from the pool after its replay ends: its result is COPIED OUT, by the
      last kernel of the graph itself, into rows that live outside the pool (``Rungs`` owns that copy: the program
      returns its result, ``Rungs`` captures ``out.copy_(result)`` and drops the result before the capture ends).
      Measured, not assumed: the live device bytes before and after each capture (``SharedPool.records``:
      ``live_delta``; 0 for a one-segment graph means no tensor of the capture outlives it).
  I3  two graphs of one pool are never in flight together: a replay runs to its end before the next graph of the
      pool starts (on multiplexed ranks a graph has host breaks at which OTHER ranks run -- they have pools of
      their own, one per rank). Enforced at every replay: ``SharedPool.replaying`` refuses
      (``GLM_EXCHANGE_POOL_INTERLEAVED``) a replay or a capture that begins while another graph of the pool is
      between its first and its last segment.

Under I1 - I3 any replay order is the bits of private pools: a graph is a fixed kernel sequence that writes every
pool byte it reads before reading it. The pool then holds the temporaries of ONE graph at a time: its size is the
largest graph's (captured largest first, so later graphs fit the blocks already there), not the sum.

NO CAPTURE AFTER AN OUT-OF-MEMORY (``GLM_CAPTURE_AFTER_OOM``). A process that has seen ``torch.OutOfMemoryError``
never captures again: on 29 Nov a capture that began one test after the process had exhausted the card ended in
``CUDA error: unknown error``. The flag ``OOM_SEEN`` is process-wide and is never cleared; it is
set by ``note_oom`` / ``observe`` wherever an out-of-memory is caught or passes by (every capture, break and replay
of this module, ``parallel.Multiplex.run``, the tests' ``conftest.py``, the ``*_check_gpu`` runners through
``oom_watch``), and every capture entry point (``capture``, ``Chain.capture_begin``, every new segment,
``Rungs.capture_all``, vLLM's ``ModelCudaGraphManager.capture`` once ``guard_vllm_capture`` /
``chains_for_vllm`` wrapped it) raises ``CaptureRefused`` while it is set. Replays of graphs captured earlier are
not refused (nothing new is recorded), and the chain runs the next cell in a NEW process (``scripts/run_cells.sh``).
"""
from __future__ import annotations

import threading
from contextlib import contextmanager

import torch

_TLS = threading.local()

#: Host counters (evidence): chains captured, segments recorded, replays, breaks run at replay; per-capacity graphs
#: of the EP exchange captured and replayed (``{capacity: count}``); shared exchange pools created.
STATS = {"chains": 0, "segments": 0, "replays": 0, "breaks": 0, "rungs_captured": 0, "rung_replays": {}, "pools": 0}


class PoolError(RuntimeError):
    """A use of a shared exchange pool that would break its invariant (module docstring, I1 - I3), by name."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code


#: Process-wide and never cleared: ``{"where", "error"}`` of the FIRST out-of-memory this process saw (empty: none).
OOM_SEEN: dict = {}
OOM_CODE = "GLM_CAPTURE_AFTER_OOM"
_OOM_TEXT = ("cuda out of memory", "cuda error: out of memory", "cudaerrormemoryallocation")


class CaptureRefused(RuntimeError):
    """``GLM_CAPTURE_AFTER_OOM``: a graph capture was asked for in a process that has seen an out-of-memory."""

    def __init__(self, what: str):
        seen = OOM_SEEN
        super().__init__(f"{OOM_CODE}: {what} refused -- this process saw an out-of-memory ({seen.get('where')}: "
                         f"{seen.get('error')}); no graph is captured in such a process, run the next cell in a new "
                         f"one")
        self.code = OOM_CODE


def is_oom(exc) -> bool:
    """``exc`` (or an exception it was raised from / while handling) is a device out-of-memory:
    ``torch.OutOfMemoryError`` or a ``RuntimeError`` carrying CUDA's out-of-memory text."""
    kinds = tuple(k for k in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None))
                  if k is not None)
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if not isinstance(exc, CaptureRefused):
            if kinds and isinstance(exc, kinds):
                return True
            if isinstance(exc, RuntimeError) and any(t in str(exc).lower() for t in _OOM_TEXT):
                return True
        exc = exc.__cause__ or exc.__context__
    return False


def note_oom(where: str, exc=None) -> None:
    """This process saw an out-of-memory (``where``: who caught or observed it). The first one is kept."""
    if not OOM_SEEN:
        text = "" if exc is None else f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"[:200]
        OOM_SEEN.update(where=where, error=text)
        print(f"[GLM53-OOM] out-of-memory seen in this process ({where}): no graph capture from here on "
              f"({OOM_CODE})", flush=True)


def observe(exc, where: str) -> bool:
    """``note_oom`` if ``exc`` is an out-of-memory; returns whether it is."""
    if is_oom(exc):
        note_oom(where, exc)
        return True
    return False


def oom_seen() -> dict | None:
    return dict(OOM_SEEN) if OOM_SEEN else None


def refuse_after_oom(what: str) -> None:
    """The check of every capture entry point: ``CaptureRefused`` if this process has seen an out-of-memory."""
    if OOM_SEEN:
        raise CaptureRefused(what)


@contextmanager
def oom_watch(where: str):
    """Run the body; an out-of-memory that leaves it is recorded (and re-raised unchanged)."""
    try:
        yield
    except BaseException as exc:  # observed, re-raised
        observe(exc, where)
        raise


def _stack() -> list:
    stack = getattr(_TLS, "stack", None)
    if stack is None:
        stack = _TLS.stack = []
    return stack


def current():
    """The chain recording on this thread (None: nothing is being captured, or a break is running)."""
    stack = _stack()
    return stack[-1] if stack and stack[-1] is not None and stack[-1]._capturing else None


def capturing() -> bool:
    return current() is not None


class Chain:
    """Segments (``torch.cuda.CUDAGraph``) and host breaks of one captured step, replayed in order."""

    def __init__(self, keep_graph: bool = False) -> None:
        self.items: list = []          # ("graph", CUDAGraph) | ("break", fn)
        self._graph = None
        self._capturing = False
        self._pool = None
        self._kwargs: dict = {}
        self.segments = 0
        self.breaks = 0

    # ---- the CUDAGraph surface ``torch.cuda.graph`` uses
    def capture_begin(self, pool=None, capture_error_mode: str = "global", check_input_liveness: bool = False) -> None:
        refuse_after_oom("the capture of a step chain")
        self._pool = pool
        self._kwargs = {"capture_error_mode": capture_error_mode}
        _stack().append(self)
        self._begin()

    def capture_end(self) -> None:
        try:
            self._end()
        finally:
            stack = _stack()
            if not stack or stack[-1] is not self:
                raise RuntimeError("chain captures end in the order they began")
            stack.pop()
            STATS["chains"] += 1

    def pool(self):
        return self._pool

    def replay(self) -> None:
        STATS["replays"] += 1
        with oom_watch("the replay of a step chain"):
            for kind, item in self.items:
                if kind == "graph":
                    item.replay()
                else:
                    STATS["breaks"] += 1
                    item()

    def reset(self) -> None:
        self.items.clear()

    # ---- segments
    def _begin(self) -> None:
        refuse_after_oom("a segment of a step chain")
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()        # every segment of this chain shares one pool
        graph = _CUDAGraph()
        graph.capture_begin(pool=self._pool, **self._kwargs)
        self._graph, self._capturing = graph, True

    def _end(self) -> None:
        if not self._capturing:
            return
        self._graph.capture_end()
        self.items.append(("graph", self._graph))
        self.segments += 1
        STATS["segments"] += 1
        self._graph, self._capturing = None, False

    def cut(self, fn, at_capture=None):
        """End the segment, run ``at_capture()`` now (default: ``fn``), record ``fn`` for every replay, begin a new
        segment. Returns what ran now returned. No new segment begins once the process has seen an out-of-memory:
        the break's own error propagates as it is; a break that returned while another thread's out-of-memory was
        recorded ends in ``CaptureRefused``."""
        self._end()
        failed = True
        try:
            result = (fn if at_capture is None else at_capture)()
            failed = False
        except BaseException as exc:  # observed, re-raised
            observe(exc, "a host break of a step chain being captured")
            raise
        finally:
            self.items.append(("break", fn))
            self.breaks += 1
            if not OOM_SEEN:
                self._begin()
            elif not failed:
                refuse_after_oom("the next segment of a step chain")
        return result


#: The real graph class: vLLM's capture may see ``torch.cuda.CUDAGraph`` replaced by ``Chain`` (``chains_for_vllm``).
_CUDAGraph = torch.cuda.CUDAGraph


def cut(fn, at_capture=None):
    """``fn()`` as a host break of the chain being captured on this thread; outside a capture just ``fn()``."""
    chain = current()
    if chain is None:
        return fn()
    return chain.cut(fn, at_capture)


# ---- the device calls of this module, in one place (the CPU tests replace them; nothing here runs at import)
def _pool_handle():
    return torch.cuda.graph_pool_handle()


def _live_bytes() -> int:
    return int(torch.cuda.memory_allocated())


def _reserved_bytes() -> int:
    return int(torch.cuda.memory_reserved())


def _pool_stats(handle) -> tuple:
    """``(reserved, live)`` bytes of ONE memory pool, exact: the allocator's own segments of that pool
    (``torch.cuda.memory_snapshot``: every segment names its pool, ``segment_pool_id`` == the token
    ``torch.cuda.graph_pool_handle`` returned). Nothing another pool, another rank multiplexed in this process or
    ordinary memory allocates is in these numbers -- unlike a difference of the process-wide counters."""
    handle = tuple(handle)
    reserved = live = 0
    for segment in torch.cuda.memory_snapshot():
        if tuple(segment["segment_pool_id"]) == handle:
            reserved += int(segment["total_size"])
            live += int(segment["allocated_size"])
    return reserved, live


@contextmanager
def _side_stream():
    """Captures run on a side stream (torch refuses the default one): the stream already current when it is one (a
    capture nested in a break of an outer capture, e.g. vLLM's), else this thread's capture stream; the device is
    idle on entry and on exit."""
    torch.cuda.synchronize()
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        side = None
    else:
        side = getattr(_TLS, "stream", None)
        if side is None:
            side = _TLS.stream = torch.cuda.Stream()
    scope = torch.cuda.stream(side)
    scope.__enter__()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        scope.__exit__(None, None, None)


@contextmanager
def capture(chain: Chain | None = None, pool=None):
    """Record the body as ``chain`` (what ``torch.cuda.graph`` does for one graph), on a side stream
    (``_side_stream``). ``pool``: the memory pool of every segment (None: a pool of the chain's own)."""
    refuse_after_oom("graphs.capture")
    chain = Chain() if chain is None else chain
    with _side_stream():
        chain.capture_begin(pool)
        try:
            yield chain
        except BaseException as exc:  # observed, re-raised
            observe(exc, "a step chain being captured")
            raise
        finally:
            chain.capture_end()


def enclosing():
    """The chain whose capture is open on this thread, also while one of its breaks runs (None: none)."""
    stack = _stack()
    return stack[-1] if stack else None


# ------------------------------------------------------------------------------------- EP exchange size classes
class SharedPool:
    """ONE memory pool for every captured EP exchange of ONE rank (module docstring: the invariant I1 - I3 and its
    enforcement). ``records``: one entry per graph of the pool, in capture order -- ``{"key", "rows", "capacity",
    "segments", "live_delta", "reserved_delta", "replays"}`` (``key``: what the caller names the graph's owner by,
    the MoE layer; ``live_delta``: live device bytes after the capture minus before, ``reserved_delta``: the
    growth of the allocator's reserved bytes over the capture, i.e. what this graph added to the pool)."""

    def __init__(self, name: str = "") -> None:
        self.name = name
        self._handle = None
        self.records: list = []
        self._active = None            # the record of the graph in flight (replay or capture), None between graphs
        STATS["pools"] += 1

    def handle(self):
        """The pool token, created at the first capture (a device call) and handed to exchange graphs only."""
        if self._handle is None:
            self._handle = _pool_handle()
        return self._handle

    def admit(self, outer) -> None:
        """I1: the chain a capture is nested in must not allocate from this pool (its tensors are the exchange's
        inputs and its output rows)."""
        if outer is not None and self._handle is not None and outer.pool() is not None and outer.pool() == self._handle:
            raise PoolError("GLM_EXCHANGE_POOL_ALIAS",
                            f"pool {self.name!r}: the enclosing step chain captures into the exchange pool itself; an "
                            f"exchange graph's inputs and output rows must live outside it")

    @contextmanager
    def flight(self, record):
        """I3: ``record``'s graph is in flight (capture or replay) for the body; a second graph of this pool that
        starts meanwhile is refused."""
        if self._active is not None:
            a = self._active
            raise PoolError("GLM_EXCHANGE_POOL_INTERLEAVED",
                            f"pool {self.name!r}: graph (key {record['key']!r}, rows {record['rows']}, capacity "
                            f"{record['capacity']}) starts while graph (key {a['key']!r}, rows {a['rows']}, capacity "
                            f"{a['capacity']}) of the same pool is in flight")
        self._active = record
        try:
            yield
        finally:
            self._active = None

    def register(self, key, rows: int, capacity: int) -> dict:
        record = {"key": key, "rows": int(rows), "capacity": int(capacity), "segments": 0, "live_delta": None,
                  "reserved_delta": None, "pool_bytes": None, "pool_delta": None, "pool_live": None, "replays": 0}
        self.records.append(record)
        return record

    # ---- bookkeeping (host)
    def graphs(self) -> int:
        return len(self.records)

    def by_key(self) -> dict:
        """``{key: {rows: (capacities...)}}``: which graphs this pool holds."""
        out: dict = {}
        for r in self.records:
            out.setdefault(r["key"], {}).setdefault(r["rows"], []).append(r["capacity"])
        return {k: {rows: tuple(c) for rows, c in v.items()} for k, v in out.items()}

    def grown_bytes(self):
        """Reserved bytes the captures of this pool added by the PROCESS-WIDE counter (None before a capture
        measured any); the pool's own size is ``pool_bytes``."""
        deltas = [r["reserved_delta"] for r in self.records if r["reserved_delta"] is not None]
        return sum(deltas) if deltas else None

    def pool_bytes(self):
        """The pool's reserved bytes after its last capture, exact (None before a capture measured any)."""
        sizes = [r["pool_bytes"] for r in self.records if r["pool_bytes"] is not None]
        return sizes[-1] if sizes else None

    def leaked(self) -> list:
        """Records of graphs that left live bytes behind (I2 measured: must be empty): live bytes of the POOL
        after any capture, or process-wide live bytes after a one-segment capture."""
        return [r for r in self.records if r["pool_live"] or (r["segments"] == 1 and r["live_delta"])]


#: The pool of an EP transport that cannot carry an attribute (and of nothing else).
_POOLS: dict = {}


def exchange_pool(owner) -> SharedPool:
    """THE exchange pool of the rank ``owner`` stands for: its EP transport object (one per rank and group --
    ``ep_fixed_order.DistComm`` of a process, a multiplexed rank's ``SimComm``, the one-rank ``SelfComm``). Every
    MoE layer of the rank passes the same transport, so every exchange graph of the rank lands in one pool."""
    pool = getattr(owner, "_glm53_exchange_pool", None)
    if pool is None:
        name = f"ep rank {getattr(owner, 'rank', 0)} of {getattr(owner, 'size', 1)}"
        pool = SharedPool(name)
        try:
            owner._glm53_exchange_pool = pool
        except AttributeError:
            hit = _POOLS.get(id(owner))
            if hit is not None and hit[0] is owner:
                return hit[1]
            _POOLS[id(owner)] = (owner, pool)
    return pool


class Rungs:
    """The captured EP exchanges of ONE MoE layer at ONE entry row count: a chain per capacity of the FP8 kernel's
    ladder (``ep.capacity_ladder``), all reading the same step tensors (home rows, router ids and weights) and
    writing the same output rows ``out``. ``capture_all`` records every rung, the LARGEST capacity first (after one
    eager pass of each on synthetic routes that fit every capacity: kernels and tables are created outside the
    capture), all into the rank's ``pool`` (``SharedPool``); ``run`` is the break of a replay:
    ``ep.choose_capacity`` (one host synchronisation, a collective), then the chosen rung's replay.

    ``program(capacity)`` returns the exchange's result (a tensor of the capture, i.e. of the pool); the copy into
    ``out`` (rows of the enclosing step, outside the pool) is captured HERE as the graph's last kernel and the
    result is dropped before the capture ends: nothing of a rung is read from the pool after its replay (I2)."""

    def __init__(self, ladder, program, choose, synthetic, out=None, pool: SharedPool | None = None, key=None) -> None:
        self.ladder = tuple(ladder)
        self._program, self._choose, self._synthetic = program, choose, synthetic
        self._out = out
        self.pool = SharedPool("private") if pool is None else pool
        self.key = key
        self.chains: dict = {}
        self.records: dict = {}
        self.chosen: dict = {}          # capacity -> replays (evidence)
        self.largest = 0

    def capture_all(self) -> None:
        pool, outer = self.pool, enclosing()
        rows = 0 if self._out is None else int(self._out.shape[0])
        for capacity in sorted(self.ladder, reverse=True):         # largest first: later graphs fit its blocks
            refuse_after_oom(f"the exchange graph of {self.key!r} at capacity {capacity}")
            with oom_watch(f"the eager pass before the exchange graph of {self.key!r} at capacity {capacity}"):
                self._synthetic(capacity)                  # eager, on routes of its own: nothing of the step is read
            refuse_after_oom(f"the exchange graph of {self.key!r} at capacity {capacity}")
            handle = pool.handle()
            pool.admit(outer)
            record = pool.register(self.key, rows, capacity)
            with pool.flight(record):
                live, reserved = _live_bytes(), _reserved_bytes()
                pool_before = _pool_stats(handle)[0]
                with capture(pool=handle) as chain:
                    result = self._program(capacity)
                    if self._out is not None:
                        if result is None:
                            raise PoolError("GLM_EXCHANGE_POOL_RESULT", "the exchange program returns its result; "
                                            "the copy out of the pool is captured by Rungs")
                        self._out.copy_(result)
                    del result
                record["segments"] = chain.segments
                record["live_delta"] = _live_bytes() - live
                record["reserved_delta"] = _reserved_bytes() - reserved
                record["pool_bytes"], record["pool_live"] = _pool_stats(handle)
                record["pool_delta"] = record["pool_bytes"] - pool_before
            self.chains[capacity] = chain
            self.records[capacity] = record
            STATS["rungs_captured"] += 1

    def run(self) -> None:
        capacity, largest = self._choose(self.ladder)
        if largest is not None:  # singleton full-capacity buckets require no peer counts
            self.largest = max(self.largest, largest)
        self.chosen[capacity] = self.chosen.get(capacity, 0) + 1
        STATS["rung_replays"][capacity] = STATS["rung_replays"].get(capacity, 0) + 1
        record = self.records[capacity]
        with self.pool.flight(record):
            self.chains[capacity].replay()
        record["replays"] += 1


# -------------------------------------------------------------------------------------------- vLLM's capture
_VLLM: dict = {}


def _vllm_manager():
    try:
        from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    except ImportError:
        return None
    return ModelCudaGraphManager


def guard_vllm_capture() -> bool:
    """vLLM's own graph capture (``ModelCudaGraphManager.capture``: real ``torch.cuda.CUDAGraph``s when no chain is
    installed, e.g. EP 1) obeys ``GLM_CAPTURE_AFTER_OOM`` in THIS process: refused once an out-of-memory was seen;
    an out-of-memory that leaves a capture is recorded. Idempotent; False when the V2 runner is not importable."""
    if "guard" in _VLLM:
        return True
    manager = _vllm_manager()
    if manager is None:
        return False
    inner = manager.capture

    def capture_guarded(self, model, *args, **kwargs):
        refuse_after_oom("vLLM's graph capture")
        with oom_watch("vLLM's graph capture"):
            return inner(self, model, *args, **kwargs)

    capture_guarded._isoexec_orig = inner
    manager.capture = capture_guarded
    _VLLM["guard"] = manager
    return True


def chains_for_vllm() -> bool:
    """Make vLLM's Model Runner V2 capture its FULL graphs as ``Chain``s in THIS process (called by the GLM-5.3-Flash
    engine binding of a worker whose decode step has host breaks: EP > 1, or the debug switch; a worker process
    serves one model): during ``ModelCudaGraphManager.capture`` the name ``torch.cuda.CUDAGraph`` is ``Chain`` (vLLM
    constructs the graph it hands to ``torch.cuda.graph`` by that name and later calls only ``replay`` on it),
    restored afterwards. A chain without a break is one graph. Idempotent; False when the V2 runner is not
    importable."""
    if "manager" in _VLLM:
        return True
    ModelCudaGraphManager = _vllm_manager()
    if ModelCudaGraphManager is None:
        return False
    inner = ModelCudaGraphManager.capture

    def capture_model(self, model, *args, **kwargs):
        refuse_after_oom("vLLM's graph capture (chains)")
        torch.cuda.CUDAGraph = Chain
        try:
            with oom_watch("vLLM's graph capture (chains)"):
                return inner(self, model, *args, **kwargs)
        finally:
            torch.cuda.CUDAGraph = _CUDAGraph

    capture_model._isoexec_orig = inner
    ModelCudaGraphManager.capture = capture_model
    _VLLM["manager"] = ModelCudaGraphManager
    return True


__all__ = ["CaptureRefused", "Chain", "OOM_CODE", "OOM_SEEN", "PoolError", "Rungs", "SharedPool", "STATS", "capture",
           "capturing", "chains_for_vllm", "current", "cut", "enclosing", "exchange_pool", "guard_vllm_capture",
           "is_oom", "note_oom", "observe", "oom_seen", "oom_watch", "refuse_after_oom"]
