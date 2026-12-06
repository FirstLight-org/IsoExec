"""Where the step time of the BF16 GLM-5.3-Flash slice trainer goes, with and without sequence parallelism (torchrun;
not collected by pytest). The model setup is the gate's (``trainer_sp_check_gpu``): TP = EP = world, DP 1, every
tensor trained, packed microbatches whose sequences are multiples of TP. One run is one arm:

    export ISOEXEC_GLM53_SLICE=<BF16 slice> ISOEXEC_SP_CHECK_DIR=<directory>
    torchrun --standalone --nproc-per-node 4 -m isoexec.models.glm5_3_flash.tests.trainer_sp_profile_gpu \\
        --arm tp --round 0 [--lengths '[[1084, 644], [432, 560, 736], [300, 412, 588, 428]]'] [--bench]
    ... --arm sp --round 0, then tp / sp --round 1, ...            (interleave the arms, two rounds or more)
    python -m isoexec.models.glm5_3_flash.tests.trainer_sp_profile_gpu --table <directory>

Each arm runs two warm steps; an activation pass (per microbatch: memory allocated after the forward, the forward and
backward peaks above the pre-forward level, and the bytes autograd saves for backward by site, parameters excluded);
``--steps`` unprofiled steps (wall and CUDA-event time of each); ``--profiled`` steps under the torch profiler; and,
with ``--bench``, each TP / SP collective alone at the first microbatch's token count. Rank 0 records the load
average and nvidia-smi's compute apps when the arm starts and ends.

Sites are record_function labels this script puts on the model's entry points (mHC/norm, KDA, sparse-attn, dense MLP,
MoE, EP exchange, linear / row_linear (AR) / row_linear_rs, sp_gather, sp_gather_replicated, leaf_tree (merge AR),
leaf_tree_scattered (RS), copy, TP home split, embed, final norm, LMHead); a backward kernel takes the site of the
forward op that created its autograd node. A collective kernel's duration includes waiting for its peers: the table
aligns the k-th launch of each collective kernel of a site across the ranks by its start time (Kineto's host-clock
timestamps, one clock on one host) and counts only the time after the last rank arrived as cost, the rest as wait.
"""
import argparse
import collections
import functools
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

LABEL = "site:"
SITE: list = []
COMM = ("nccl", "barrier_kernel", "lamport", "owner_ar")
EVAL = "autograd::engine::evaluate_function: "
ANNOTATION = (LABEL, "STEP", "nccl:", "ProfilerStep")  # GPU-track copies of host ranges, not device work
BLOCKING = {"cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "cudaMemcpy",
            "aten::_local_scalar_dense"}


def is_comm(name: str) -> bool:
    name = name.lower()
    return any(c in name for c in COMM)


def _snapshot() -> dict:
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    return dict(time=time.strftime("%H:%M:%S"), load=Path("/proc/loadavg").read_text().split()[:3], apps=apps,
                visible=os.environ.get("CUDA_VISIBLE_DEVICES", ""))


# ---------------------------------------------------------------------------------------------------- labels
def _wrap(owner, attr, name):
    fn = getattr(owner, attr)

    @functools.wraps(fn)
    def wrapped(*a, **k):
        label = name(*a, **k) if callable(name) else name
        SITE.append(label)
        try:
            with torch.profiler.record_function(LABEL + label):
                return fn(*a, **k)
        finally:
            SITE.pop()

    setattr(owner, attr, wrapped)


def install_labels():
    from isoexec.models.glm5_3_flash import attention, bf16, layers, parallel, runtime
    from isoexec.nn import LMHead

    _wrap(layers, "mhc_split_norm", "mHC/norm")
    _wrap(layers, "mhc_merge", "mHC/norm")
    _wrap(layers.GlmKda, "forward_train", "KDA")
    _wrap(attention.GlmSparseAttention, "forward_packed", "sparse-attn")
    _wrap(bf16.Bf16CheckpointProjections, "mlp", "dense MLP")
    _wrap(bf16.Bf16CheckpointProjections, "moe", "MoE")
    _wrap(bf16.Bf16CheckpointProjections, "_exchange", "EP exchange")

    def linear_name(self, x, weight, tp=None, scatter=False):
        if scatter:
            return "row_linear_rs"
        if tp is not None and getattr(weight, "name", "").endswith(bf16.ROW_PARALLEL):
            return "row_linear (AR)"
        return "linear"

    _wrap(bf16.Bf16CheckpointProjections, "linear", linear_name)
    for attr, label in (("sp_gather", "sp_gather"), ("sp_gather_replicated", "sp_gather_replicated"),
                        ("leaf_tree_scattered", "leaf_tree_scattered (RS)"), ("leaf_tree", "leaf_tree (merge AR)"),
                        ("copy", "copy"), ("train_home", "TP home split")):
        if hasattr(parallel, attr):
            _wrap(parallel, attr, label)
    _wrap(runtime.GlmEmbed, "forward", "embed")
    _wrap(runtime.GlmFinal, "forward", "final norm")
    _wrap(LMHead, "forward", "LMHead")
    _wrap(LMHead, "log_probs", "LMHead log_probs")


class SavedBySite:
    """Bytes of the tensors autograd saves for backward (each storage once, parameters excluded) by site."""

    def __init__(self, params):
        self.skip = {p.untyped_storage().data_ptr() for p in params}
        self.seen, self.by_site = set(), {}

    def pack(self, t):
        try:
            st = t.untyped_storage()
        except Exception:  # noqa: BLE001 -- tensor subclasses without a storage
            return t
        key = st.data_ptr()
        if key and t.is_cuda and key not in self.skip and key not in self.seen:
            self.seen.add(key)
            site = ">".join(SITE) or "~unlabelled"
            self.by_site[site] = self.by_site.get(site, 0) + st.nbytes()
        return t


# ---------------------------------------------------------------------------------------------- profile parse
def _site_of(events, main_thread):
    """The site of a CPU event: its labelled scopes on the forward thread; on an autograd thread, the scopes of the
    forward op whose node it evaluates."""
    cpu_t = torch.autograd.DeviceType.CPU
    paths = {}

    def path(e):
        if id(e) not in paths:
            parts, p = [], e
            while p is not None:
                if p.name.startswith(LABEL):
                    parts.append(p.name[len(LABEL):])
                p = p.cpu_parent
            paths[id(e)] = ">".join(reversed(parts))
        return paths[id(e)]

    fwd_by_seq = {}
    for e in events:
        if (e.device_type == cpu_t and e.thread == main_thread and e.sequence_nr >= 0
                and not e.name.startswith(LABEL)):
            cur = fwd_by_seq.get(e.sequence_nr)
            if cur is None or e.time_range.start >= cur.time_range.start:
                fwd_by_seq[e.sequence_nr] = e

    def site(e):
        if e.thread == main_thread:
            s = path(e)
            if s:
                return "fwd " + s
            top = e
            while top.cpu_parent is not None:
                top = top.cpu_parent
            return "fwd ~" + top.name[:40]
        p, node = e, None
        while p is not None:
            if p.name.startswith(EVAL):
                node = p
            p = p.cpu_parent
        if node is None:
            return "bwd ~" + e.name[:40]
        seq = node.sequence_nr
        if seq < 0:
            seq = next((c.sequence_nr for c in node.cpu_children if c.sequence_nr >= 0), -1)
        f = fwd_by_seq.get(seq)
        if f is None or not path(f):
            return "bwd ~" + node.name[len(EVAL):][:40]
        return "bwd " + path(f)

    return site, path


def _launchers(events):
    """The CPU event a device event belongs to: the scope that enclosed its launch (the CUDA runtime / driver call
    with the device event's correlation id; its parent, so a launch from a C extension inside a user scope lands in
    that scope); else the frontend op the profiler linked it to."""
    cpu_t = torch.autograd.DeviceType.CPU
    frontend = {e.id: e for e in events if e.device_type == cpu_t and not e.linked_correlation_id}
    runtime = {e.id: e for e in events if e.device_type == cpu_t and e.name.startswith("cu")}

    def launcher(e):
        r = runtime.get(e.id)
        if r is not None and r.cpu_parent is not None:
            return r.cpu_parent
        return frontend.get(e.linked_correlation_id)

    return frontend, launcher


def _device_work(e) -> bool:
    return not (e.device_type == torch.autograd.DeviceType.CPU or getattr(e, "is_user_annotation", False)
                or e.name.startswith(ANNOTATION) or "annotation" in str(getattr(e, "activity_type", "")))


def analyze(prof, main_thread):
    """(kernel instances [site, name, start_ns, dur_ns] in host-clock ns, host time per site in us, the host's
    blocking waits on the device per site [count, us])."""
    cpu_t = torch.autograd.DeviceType.CPU
    trace_start = prof.profiler.kineto_results.trace_start_ns()
    events = list(prof.events())
    site, path = _site_of(events, main_thread)
    frontend, launcher = _launchers(events)
    kernels = []
    for e in events:
        if not _device_work(e):
            continue
        op = launcher(e)
        s = site(op) if op is not None else "~unattributed"
        kernels.append([s, e.name[:110], trace_start + int(e.time_range.start * 1000),
                        int(e.time_range.elapsed_us() * 1000)])
    host, syncs = {}, {}
    for e in events:
        if e.device_type != cpu_t:
            continue
        if e.name in BLOCKING:
            p = e.cpu_parent
            while p is not None and p.name in BLOCKING:
                p = p.cpu_parent
            s = site(p if p is not None else e)
            acc = syncs.setdefault(s, [0, 0.0])
            acc[0] += 1
            acc[1] += e.time_range.elapsed_us()
        if e.name.startswith(LABEL) and e.thread == main_thread:
            outer = e.cpu_parent
            while outer is not None and outer.name != e.name:
                outer = outer.cpu_parent
            if outer is None:
                s = "fwd " + path(e)
                host[s] = host.get(s, 0.0) + e.time_range.elapsed_us()
        elif e.name.startswith(EVAL):
            s = site(e)
            host[s] = host.get(s, 0.0) + e.time_range.elapsed_us()
    kernels.sort(key=lambda k: k[2])
    return kernels, host, syncs


# -------------------------------------------------------------------------------------- single collectives
def bench(model, tp_group, world, rows, width):
    """Each TP / SP collective alone at ``rows`` tokens: iso = barrier, then CUDA events around one call (median of
    30); pipe = CUDA events around 30 back-to-back calls / 30; host = CPU time per call of those 30; with the transport
    counters (pik P2P / NCCL calls, the sequence gather's) the calls moved."""
    from isoexec.models.glm5_3_flash import parallel
    from isoexec.models.glm5_3_flash.runtime import GlmLayer
    from isoexec.ops.collectives import tp_bytes
    from isoexec.ops.collectives.ordered_sum import ordered_sum_scatter
    from isoexec.ops.collectives.pik import allreduce as ar

    tp = parallel.DistTp(tp_group)
    blocks = [m.body() for m in model.modules() if isinstance(m, GlmLayer)]
    dense = next((b for b in blocks if b.dense), None)
    sparse = next((b for b in blocks if not b.kda), None)
    rank = dist.get_rank(tp_group)
    dev = torch.device("cuda", torch.cuda.current_device())
    res = []

    def counters():
        return {**{f"pik {k}": v for k, v in ar.transport_counts().items() if isinstance(v, int)},
                **{f"seq {k}": v for k, v in tp_bytes.seq_gather_transport_counts().items() if isinstance(v, int)}}

    def timed(name, fn):
        before = counters()
        for _ in range(3):
            fn()
        iso = []
        for _ in range(30):
            dist.barrier(group=tp_group)
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            iso.append(a.elapsed_time(b) * 1000)
        dist.barrier(group=tp_group)
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        a.record()
        for _ in range(30):
            fn()
        b.record()
        host = (time.perf_counter() - t0) / 30 * 1e6
        torch.cuda.synchronize()
        after = counters()
        moved = {k: v - before.get(k, 0) for k, v in after.items() if v - before.get(k, 0)}
        res.append(dict(name=name, iso=statistics.median(iso), pipe=a.elapsed_time(b) * 1000 / 30, host=host,
                        transport=moved))

    g = torch.Generator(device=dev).manual_seed(7 + rank)
    chunk_b = torch.randn(rows // world, width, device=dev, generator=g).bfloat16()
    full_b = torch.randn(rows, width, device=dev, generator=g).bfloat16()
    full_f = torch.randn(rows, width, device=dev, generator=g)
    tag = f"[{rows} x {width}]"
    timed(f"SP gather: tp_bytes._gather_dim0 (P2P cat when admitted) {tag}",
          lambda: tp_bytes._gather_dim0(chunk_b, world, tp_group))
    timed(f"SP gather: NCCL all_gather_into_tensor {tag}",
          lambda: dist.all_gather_into_tensor(torch.empty_like(full_b), chunk_b, group=tp_group))
    timed(f"SP gather bwd: ordered_sum_scatter bf16 {tag}", lambda: ordered_sum_scatter(full_b, tp_group))
    timed(f"TP copy bwd: DistTp.sum bf16 (ordered_sum) {tag}", lambda: tp.sum(full_b))
    timed(f"SP KDA: merge_bf16_root_scattered fp32 (tree_reduce_scatter) {tag}",
          lambda: tp.merge_bf16_root_scattered(full_f))
    timed(f"TP KDA: merge_bf16_root fp32 {tag}", lambda: tp.merge_bf16_root(full_f))
    timed(f"SP LMHead bwd: tree_grad_reduce_scatter bf16 {tag}",
          lambda: tp_bytes.tree_grad_reduce_scatter(full_b, tp_group))
    timed(f"TP LMHead bwd: tree_grad_sum bf16 {tag}", lambda: tp_bytes.tree_grad_sum(full_b, tp_group))
    for wname, blk, w in (("down_proj", dense, dense.w.ffn.down if dense else None),
                          ("o_proj", sparse, sparse.w.attn.o_proj if sparse else None)):
        if w is None:
            continue
        xk = torch.randn(rows, w.master.shape[-1], device=dev, generator=g).bfloat16()
        with torch.no_grad():
            if getattr(blk.p, "row_linear_rs", None) is not None:
                timed(f"SP {wname}: row_linear_rs {tag}", lambda: blk.p.linear(xk, w, tp, scatter=True))
            timed(f"TP {wname}: row_linear (AR) {tag}", lambda: blk.p.linear(xk, w, tp))
            timed(f"{wname}: the local GEMM alone (torch.mm) {tag}", lambda: torch.mm(xk, w.master.t()))
    return res


# ----------------------------------------------------------------------------------------------- inventory
#: Collective entry points: the outermost one on the stack is one collective unit (timed on the TP group, not alone).
COLLECTIVES = (
    ("isoexec.models.glm5_3_flash.parallel", "DistTp", ("gather", "merge_bf16_root", "merge", "sum", "gather_rows",
                                                        "sum_scatter", "merge_bf16_root_scattered")),
    ("pik.allreduce", None, ("tree_all_reduce", "tree_reduce_scatter", "tree_all_reduce_rounded", "gather_last_dim")),
    ("isoexec.ops.collectives.pik.allreduce", None, ("tree_all_reduce", "tree_reduce_scatter",
                                                     "tree_all_reduce_rounded", "gather_last_dim")),
    ("pik.owner", None, ("lamport_all_reduce",)),
    ("isoexec.ops.collectives.pik.owner", None, ("lamport_all_reduce",)),
    ("isoexec.ops.collectives.ordered_sum", None, ("ordered_sum", "ordered_sum_scatter")),
    ("isoexec.ops.collectives.tp_bytes", None, ("tree_grad_sum", "tree_grad_reduce_scatter", "_gather_dim0")),
    ("torch.distributed", None, ("all_gather_into_tensor", "all_gather", "all_to_all_single", "all_to_all",
                                 "all_reduce", "reduce_scatter_tensor", "broadcast", "barrier")),
)


class Inventory:
    """The call log of the inventory step. Every aten op (through a dispatch mode), IsoExec C-extension entry, Triton
    launch and collective entry point runs inside ``record_function('<kind>:<n>')``; ``calls[n]`` is its signature and
    ``sigs[signature]`` its name and arguments (shape, dtype, stride of each tensor; scalars by value; parameters by
    name). With ``keep`` set (a second, unprofiled step), the first call of each signature also keeps its integer and
    bool tensors, so a replay indexes what the step indexed."""

    def __init__(self, model):
        import threading

        self.params = {p.data_ptr(): n for n, p in model.named_parameters()}
        self.calls, self.sigs, self.keep = [], {}, None
        self.coll_seq = []  # (call id, signature) of every outermost collective call, in program order
        self.on = False
        self._mu, self._tls = threading.Lock(), threading.local()

    def meta(self, x, ints):
        if isinstance(x, torch.Tensor):
            d = dict(shape=list(x.shape), dtype=str(x.dtype).replace("torch.", ""), stride=list(x.stride()),
                     device=x.device.type)
            try:
                name = self.params.get(x.data_ptr()) if x.numel() else None
            except RuntimeError:  # no storage (a tensor subclass)
                return dict(d, nostorage=True)
            if name is not None:
                d["param"] = name
            elif not (x.is_floating_point() or x.is_complex()) and x.numel() * x.element_size() <= 64 << 20:
                d["int"] = len(ints)
                ints.append(x)
            return d
        if isinstance(x, (list, tuple)):
            return dict(seq=[self.meta(v, ints) for v in x]) if len(x) <= 512 else dict(seq_len=len(x))
        if x is None or isinstance(x, (bool, int, float, str)):
            return dict(v=x)
        if isinstance(x, (torch.dtype, torch.device, torch.memory_format, torch.layout)):
            return dict(v=str(x))
        if isinstance(x, dist.ProcessGroup):
            return dict(group=x.size())
        return dict(type=type(x).__name__)

    def call(self, kind, name, fn, a, k):
        tls = self._tls
        if not self.on or getattr(tls, "busy", False):
            return fn(*a, **k)
        tls.busy = True
        try:
            ints = []
            m = dict(args=[self.meta(v, ints) for v in a], kwargs={kk: self.meta(v, ints) for kk, v in k.items()})
            sig = hashlib.sha1(json.dumps([kind, name, m], sort_keys=True, default=str).encode()).hexdigest()[:16]
            with self._mu:
                n = len(self.calls)
                self.calls.append(sig)
                self.sigs.setdefault(sig, dict(kind=kind, name=name, **m))
                if self.keep is not None and ints and sig not in self.keep:
                    self.keep[sig] = [t.detach().clone() for t in ints]
                if kind == "coll" and not getattr(tls, "coll", 0):
                    self.coll_seq.append((n, sig))
        finally:
            tls.busy = False
        outer = kind == "coll"
        if outer:
            tls.coll = getattr(tls, "coll", 0) + 1
        try:
            with torch.profiler.record_function(f"{kind}:{n}"):
                return fn(*a, **k)
        finally:
            if outer:
                tls.coll -= 1

    def install(self):
        """Wrap the collective entry points, every C-extension function outside site-packages, and Triton's launch;
        returns the dispatch mode that logs the aten ops and the names of the wrapped extension modules."""
        import importlib

        from torch.utils._python_dispatch import TorchDispatchMode

        inv = self

        def wrap(kind, label, fn):
            @functools.wraps(fn)
            def wrapped(*a, **k):
                return inv.call(kind, label, fn, a, k)
            wrapped.__isoexec_inventory__ = True
            return wrapped

        for mod_name, cls_name, names in COLLECTIVES:
            try:
                mod = importlib.import_module(mod_name)
            except ImportError:
                continue
            owner = getattr(mod, cls_name) if cls_name else mod
            for n in names:
                fn = getattr(owner, n, None)
                if fn is not None and not getattr(fn, "__isoexec_inventory__", False):
                    setattr(owner, n, wrap("coll", f"{mod_name}.{cls_name + '.' if cls_name else ''}{n}", fn))
        # extension modules: IsoExec's prebuilt store loads them without registering them in sys.modules, so
        # look for every loaded module object (gc), keyed by its own name (the one a replay loads it under)
        import gc
        import types

        exts, seen = [], set()
        # type() and vars() only: lazy-import proxies (wandb's) import their target on any attribute access
        mods = [m for m in gc.get_objects() if issubclass(type(m), types.ModuleType)] + list(sys.modules.values())
        for mod in mods:
            f = (vars(mod).get("__file__") if issubclass(type(mod), types.ModuleType) else None) or ""
            if not isinstance(f, str):
                continue
            if id(mod) in seen or not f.endswith(".so") or "site-packages" in f or "dist-packages" in f:
                continue
            seen.add(id(mod))
            count = 0
            for n, fn in list(vars(mod).items()):
                if not n.startswith("_") and type(fn).__name__ == "builtin_function_or_method":
                    setattr(mod, n, wrap("ext", f"{vars(mod)['__name__']}.{n}", fn))
                    count += 1
            if count:
                exts.append(dict(module=vars(mod)["__name__"], file=f, functions=count))
        # the row-parallel projections (GEMM + all-reduce, or + reduce-scatter under SP) are one collective unit:
        # the closures each projection set holds
        from isoexec.models.glm5_3_flash import bf16

        for obj in gc.get_objects():
            if issubclass(type(obj), bf16.Bf16CheckpointProjections):
                for attr in ("row_linear", "row_linear_rs"):
                    fn = getattr(obj, attr, None)
                    if fn is not None and not getattr(fn, "__isoexec_inventory__", False):
                        setattr(obj, attr, wrap("coll", f"Bf16CheckpointProjections.{attr}", fn))
        try:
            from triton.runtime.jit import JITFunction

            orig = JITFunction.run
            if not getattr(orig, "__isoexec_inventory__", False):
                def run_kernel(self, *a, **k):
                    return inv.call("triton", getattr(self.fn, "__qualname__", repr(self)),
                                    lambda *a2, **k2: orig(self, *a2, **k2), a, k)
                run_kernel.__isoexec_inventory__ = True
                JITFunction.run = run_kernel
        except ImportError:
            pass

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func.namespace == "profiler":
                    return func(*args, **(kwargs or {}))
                return inv.call("aten", str(func), func, args, kwargs or {})

        return Mode, exts


def inventory_rows(prof, main_thread, inv):
    """Every kernel of the profiled step with its site and its unit: the outermost collective entry on its stack if
    any ('coll'), else the outermost logged call ('aten' / 'ext' / 'triton'), else the innermost profiler op with
    recorded shapes ('prof'), else its innermost CPU op ('none'). Returns (units, kernels)."""
    cpu_t = torch.autograd.DeviceType.CPU
    events = list(prof.events())
    site, _ = _site_of(events, main_thread)
    frontend, launcher = _launchers(events)
    units, kernels = {}, {}
    for e in events:
        if not _device_work(e):
            continue
        op = launcher(e)
        coll = call = shaped = None
        p = op
        while p is not None:
            kind, _, n = p.name.partition(":")
            if kind == "coll" and n.isdigit():
                coll = int(n)
            elif kind in ("aten", "ext", "triton") and n.isdigit():
                call = int(n)
            elif shaped is None and p.input_shapes and any(p.input_shapes):
                shaped = p
            p = p.cpu_parent
        if coll is not None or call is not None:
            n = coll if coll is not None else call
            key, inst = inv.calls[n], n
        elif shaped is not None:
            sig = dict(kind="prof", name=shaped.name, shapes=shaped.input_shapes,
                       dtypes=list(getattr(shaped, "input_dtypes", None) or []),
                       concrete=[str(c) for c in (getattr(shaped, "concrete_inputs", None) or [])])
            key = hashlib.sha1(json.dumps(sig, sort_keys=True, default=str).encode()).hexdigest()[:16]
            inv.sigs.setdefault(key, sig)
            inst = ("prof", shaped.id)
        else:
            name = op.name if op is not None else "~no CPU op"
            key = hashlib.sha1(name.encode()).hexdigest()[:16]
            inv.sigs.setdefault(key, dict(kind="none", name=name))
            inst = ("none", op.id if op is not None else -1)
        s = site(op) if op is not None else "~unattributed"
        dur = e.time_range.elapsed_us()
        u = units.setdefault((s, key), dict(site=s, sig=key, calls=set(), us=0.0, kernels={}))
        u["calls"].add(inst)
        u["us"] += dur
        kc = u["kernels"].setdefault(e.name, [0, 0.0])
        kc[0] += 1
        kc[1] += dur
        kr = kernels.setdefault((s, e.name, key), dict(site=s, kernel=e.name, sig=key, count=0, us=0.0))
        kr["count"] += 1
        kr["us"] += dur
    out = []
    for u in units.values():
        sig = inv.sigs[u["sig"]]
        out.append(dict(site=u["site"], sig=u["sig"], kind=sig["kind"], name=sig["name"], count=len(u["calls"]),
                        profile_us=round(u["us"], 2), comm=sig["kind"] == "coll" or any(is_comm(k) for k in u["kernels"]),
                        kernels={k: dict(count=c, profile_us=round(t, 2)) for k, (c, t) in u["kernels"].items()}))
    out.sort(key=lambda r: (r["site"], -r["profile_us"]))
    ks = sorted(kernels.values(), key=lambda r: (r["site"], -r["us"]))
    for r in ks:
        r["us"] = round(r["us"], 2)
    return out, ks


def take_inventory(args, model, step, out, rank, world, lengths, max_tokens):
    from torch.profiler import ProfilerActivity, profile

    inv = Inventory(model)
    mode, exts = inv.install()
    if rank == 0:
        print(f"[SP-INVENTORY] wrapped extension modules: {exts}", flush=True)
    inv.on = True
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        with torch.profiler.record_function("STEP"), mode():
            step()
    inv.on = False
    main_thread = next(e.thread for e in prof.events() if e.name == "STEP")
    units, kernels = inventory_rows(prof, main_thread, inv)
    coll_seq = [sig for _, sig in inv.coll_seq]
    # second pass, not profiled: the first call of each signature keeps its integer / bool tensors
    inv.calls, inv.keep, inv.on = [], {}, True
    with mode():
        step()
    inv.on = False
    torch.cuda.synchronize()
    used = {u["sig"] for u in units}
    used |= set(coll_seq)
    torch.save({s: [t.cpu() for t in ts] for s, ts in inv.keep.items() if s in used},
               out / f"inventory-{args.arm}-rank{rank}-ints.pt")
    rec = dict(arm=args.arm, rank=rank, world=world, lengths=lengths, max_tokens=max_tokens,
               rows_per_rank=[sum(x) // world for x in lengths] if args.arm == "sp" else [sum(x) for x in lengths],
               extensions=exts, units=units, kernels=kernels, coll_seq=coll_seq,
               sigs={s: v for s, v in inv.sigs.items() if s in used or s in set(coll_seq)})
    (out / f"inventory-{args.arm}-rank{rank}.json").write_text(json.dumps(rec, default=str))
    nk = sum(k["count"] for k in kernels)
    print(f"[SP-INVENTORY] rank {rank} arm {args.arm}: {nk} kernels, {len(units)} (site, unit) rows, "
          f"{sum(u['count'] for u in units)} unit calls, {len(rec['sigs'])} signatures; by kind "
          f"{dict(collections.Counter(u['kind'] for u in units))}", flush=True)


# ------------------------------------------------------------------------------------------------- one arm
def run(args):
    from isoexec.models.glm5_3_flash.tests import trainer_sp_check_gpu as chk

    sp = args.arm == "sp"
    lengths = json.loads(args.lengths) if args.lengths else [list(x) for x in chk.LENGTHS]
    max_tokens = args.max_tokens or max(sum(x) for x in lengths)
    out = Path(os.environ["ISOEXEC_SP_CHECK_DIR"])
    model_path = os.environ["ISOEXEC_GLM53_SLICE"]
    os.environ.setdefault("ISOEXEC_GLM53_FREEZE_ROUTED_EXPERTS", "0")
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    start = _snapshot() if rank == 0 else None
    from isoexec.models.glm5_3_flash import config as gcfg

    dep = json.loads((Path(gcfg.__file__).parent / "deploy" / "rollout_1x4_bf16.json").read_text())
    dep.update(name=f"glm53-sp-profile-{world}", gpus_per_node=world, trainer_max_tokens=max_tokens)
    dep["engine"].update(tp=world, ep=world)
    dep["trainer"].update(tp=world, dp=1, ep=world, sequence_parallel=sp)
    dep_path = out / f"deploy-{world}-{args.arm}-{max_tokens}.json"
    if rank == 0:
        dep_path.write_text(json.dumps(dep))
    dist.barrier()
    os.environ["ISOEXEC_GLM53_DEPLOYMENT"] = str(dep_path)
    import megatron.core.parallel_state as mpu
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.optimizer import OptimizerConfig
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection

    from isoexec.compiler.source import ModelSource
    from isoexec.nn import LMHead
    from isoexec.runtimes.megatron.factory import build_model, wrap_ddp_and_optimizer
    from isoexec.runtimes.trainer_installs import install_trainer_process

    mpu.initialize_model_parallel(tensor_model_parallel_size=world, pipeline_model_parallel_size=1,
                                  expert_model_parallel_size=world, expert_tensor_parallel_size=1)
    source = ModelSource("isoexec.models.glm5_3_flash")
    raw = json.loads(Path(model_path, "config.json").read_text())
    install_trainer_process(model_path, source=source, raw_config=raw, deterministic_attention_backward=True)
    model = build_model(source, raw, checkpoint_path=model_path, training=True, max_tokens=max_tokens,
                        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
                        transformer_config_kwargs={"tensor_model_parallel_size": world, "pipeline_model_parallel_size": 1,
                                                   "context_parallel_size": 1, "expert_model_parallel_size": world,
                                                   "expert_tensor_parallel_size": 1, "sequence_parallel": sp,
                                                   "deterministic_mode": True, "recompute_granularity": None,
                                                   "recompute_method": None, "recompute_num_layers": None})
    ddp, optimizer = wrap_ddp_and_optimizer(
        model, ddp_config=DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=True,
                                                        overlap_grad_reduce=False),
        optimizer_config=OptimizerConfig(optimizer="adam", lr=1e-5, weight_decay=0.0, bf16=True, clip_grad=1.0,
                                         params_dtype=torch.bfloat16, use_distributed_optimizer=True))
    head = next(m for m in model.modules() if isinstance(m, LMHead))
    install_labels()
    vocab = raw.get("text_config", raw)["vocab_size"]
    g = torch.Generator().manual_seed(2026)
    batches = []
    for seqs in lengths:
        t = sum(seqs)
        ids = torch.randint(0, vocab, (1, t), generator=g).cuda()
        targets = torch.randint(0, vocab, (t,), generator=g).cuda()
        cu = torch.tensor([0] + seqs).cumsum(0).to(torch.int32).cuda()
        packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, cu_seqlens_q_padded=cu,
                                 cu_seqlens_kv_padded=cu, max_seqlen_q=max(seqs), max_seqlen_kv=max(seqs))
        batches.append((ids, targets, packed))

    def forward(ids, targets, packed):
        logits = ddp(ids, None, None, packed_seq_params=packed)
        logits = logits[0] if isinstance(logits, tuple) else logits
        return head.log_probs(logits.reshape(-1, logits.shape[-1]), targets)

    def step():
        ddp.zero_grad_buffer()
        optimizer.zero_grad()
        torch.cuda.synchronize()
        dist.barrier()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        a.record()
        for i, (ids, targets, packed) in enumerate(batches):
            with ddp.no_sync() if i < len(batches) - 1 else nullcontext():
                lp = forward(ids, targets, packed)
                with torch.profiler.record_function(LABEL + "loss.backward"):
                    (-lp.mean()).backward()
        with torch.profiler.record_function(LABEL + "finalize_model_grads"):
            model.config.finalize_model_grads_func([ddp])
        b.record()
        torch.cuda.synchronize()
        return time.perf_counter() - t0, a.elapsed_time(b) / 1000

    for _ in range(2):
        step()
    torch.cuda.synchronize()
    if args.inventory or args.coll_replay:
        if args.inventory:
            take_inventory(args, model, step, out, rank, world, lengths, max_tokens)
        else:
            from isoexec.models.glm5_3_flash.tests.trainer_sp_replay_gpu import replay_collectives

            replay_collectives(out, args.arm, 50, model)
        dist.barrier()
        dist.destroy_process_group()
        return
    static = torch.cuda.memory_allocated()
    mem = []
    ddp.zero_grad_buffer()
    for ids, targets, packed in batches:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        saved = SavedBySite(model.parameters())
        with ddp.no_sync(), torch.autograd.graph.saved_tensors_hooks(saved.pack, lambda t: t):
            lp = forward(ids, targets, packed)
        torch.cuda.synchronize()
        after_fwd, fwd_peak = torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with ddp.no_sync():
            (-lp.mean()).backward()
        torch.cuda.synchronize()
        bwd_peak = torch.cuda.max_memory_allocated()
        del lp
        mib = 2 ** 20
        mem.append(dict(tokens=int(ids.shape[1]), resident_after_fwd=(after_fwd - before) / mib,
                        fwd_peak=(fwd_peak - before) / mib, bwd_peak=(bwd_peak - before) / mib,
                        saved={k: v / mib for k, v in saved.by_site.items()}))
    ddp.zero_grad_buffer()
    torch.cuda.reset_peak_memory_stats()
    step()
    step_peak = torch.cuda.max_memory_allocated()
    steps = [step() for _ in range(args.steps)]
    from torch.profiler import ProfilerActivity, profile

    profiled, main_thread = [], None
    for _ in range(args.profiled):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with torch.profiler.record_function("STEP"):
                wall = step()
        if main_thread is None:
            main_thread = next(e.thread for e in prof.events() if e.name == "STEP")
        kernels, host, syncs = analyze(prof, main_thread)
        profiled.append(dict(wall=wall, kernels=kernels, host=host, syncs=syncs))
    coll = bench(model, mpu.get_tensor_model_parallel_group(), world, sum(lengths[0]),
                 raw.get("text_config", raw)["hidden_size"]) if args.bench else []
    rec = dict(arm=args.arm, round=args.round, rank=rank, world=world, lengths=lengths, max_tokens=max_tokens,
               static_gib=static / 2 ** 30, step_peak_gib=step_peak / 2 ** 30, mem=mem, steps=steps,
               profiled=profiled, collectives=coll, start=start, end=_snapshot() if rank == 0 else None)
    (out / f"prof-{args.arm}-r{args.round}-rank{rank}.json").write_text(json.dumps(rec))
    print(f"[SP-PROFILE] rank {rank} arm {args.arm} round {args.round}: steps (wall s) "
          f"{[round(w, 4) for w, _ in steps]} median {statistics.median(w for w, _ in steps):.4f}; static "
          f"{static / 2 ** 30:.2f} GiB, fwd+bwd peak {step_peak / 2 ** 30:.2f} GiB", flush=True)
    dist.barrier()
    dist.destroy_process_group()


# ------------------------------------------------------------------------------------------------- tables
def _align(per_rank):
    """``per_rank``: each rank's kernel instances of one profiled step. Returns {rank: {site: [cost_ns, wait_ns, n]}}
    and the median spread of the aligned collectives' end times across ranks (clock sanity, ns)."""
    groups = {}
    for r, ks in per_rank.items():
        for site, name, start, dur in ks:
            if not name.startswith(ANNOTATION):
                groups.setdefault((site, name), {}).setdefault(r, []).append((start, dur))
    out = {r: {} for r in per_rank}
    spreads = []
    for (site, name), by_rank in groups.items():
        comm = is_comm(name)
        counts = {len(v) for v in by_rank.values()}
        aligned = comm and len(by_rank) == len(per_rank) and len(counts) == 1
        for r, inst in by_rank.items():
            acc = out[r].setdefault(site, [0, 0, 0])
            for k, (start, dur) in enumerate(inst):
                wait = 0
                if aligned:
                    last = max(by_rank[q][k][0] for q in by_rank)
                    wait = min(max(last - start, 0), dur)
                acc[0] += dur - wait
                acc[1] += wait
                acc[2] += 1
        if aligned:
            for k in range(counts.pop()):
                ends = [by_rank[q][k][0] + by_rank[q][k][1] for q in by_rank]
                spreads.append(max(ends) - min(ends))
    return out, (statistics.median(spreads) if spreads else 0)


def table(directory: Path, min_us: float):
    recs = [json.loads(p.read_text()) for p in sorted(directory.glob("prof-*-rank*.json"))]
    med = statistics.median
    arms = ("tp", "sp")
    by = {a: {} for a in arms}
    for r in recs:
        by[r["arm"]].setdefault(r["round"], {})[r["rank"]] = r
    ranks = sorted({r["rank"] for r in recs})
    first = recs[0]
    print(f"# GLM-5.3 slice trainer step, TP{first['world']} without / with SP; microbatches {first['lengths']} "
          f"(max {first['max_tokens']} tokens)\n")
    print("## step time (unprofiled, wall, rank 0) and conditions per run")
    print("| arm | round | steps (ms) | median ms | load start -> end | foreign compute apps start / end |")
    print("|---|---:|---|---:|---|---|")
    allsteps = {a: [] for a in arms}
    order = sorted(((r0["start"] or {}).get("time", ""), a, rnd) for a in arms for rnd, rr in by[a].items()
                   for r0 in [rr[min(rr)]])
    for _, a, rnd in order:
        r0 = by[a][rnd][min(by[a][rnd])]
        ws = [w * 1000 for w, _ in r0["steps"]]
        allsteps[a] += ws
        st, en = r0.get("start") or {}, r0.get("end") or {}
        print(f"| {a} | {rnd} | {', '.join(f'{w:.1f}' for w in ws)} | {med(ws):.1f} | {st.get('time')} "
              f"{'/'.join(st.get('load', []))} -> {en.get('time')} {'/'.join(en.get('load', []))} | "
              f"{len(st.get('apps', []))} / {len(en.get('apps', []))} |")
    if allsteps["tp"] and allsteps["sp"]:
        t, s = med(allsteps["tp"]), med(allsteps["sp"])
        print(f"\nmedian over every unprofiled step: TP {t:.1f} ms, SP {s:.1f} ms, SP - TP {s - t:+.1f} ms "
              f"({(s - t) / t * 100:+.1f} %)")
    print("\n## memory (rank 0, GiB / MiB)")
    for a in arms:
        if not by[a]:
            continue
        r0 = by[a][min(by[a])][min(by[a][min(by[a])])]
        print(f"{a}: allocated before the step {r0['static_gib']:.2f} GiB, fwd+bwd+finalize peak "
              f"{r0['step_peak_gib']:.2f} GiB (+{(r0['step_peak_gib'] - r0['static_gib']) * 1024:.0f} MiB)")
        for m in r0["mem"]:
            print(f"  {m['tokens']} tokens: resident after fwd {m['resident_after_fwd']:.0f} MiB, fwd peak "
                  f"{m['fwd_peak']:.0f}, bwd peak {m['bwd_peak']:.0f}, saved for backward {sum(m['saved'].values()):.0f}")
    if all(by[a] for a in arms):
        mt = by["tp"][min(by["tp"])][min(by["tp"][min(by["tp"])])]["mem"][0]["saved"]
        ms = by["sp"][min(by["sp"])][min(by["sp"][min(by["sp"])])]["mem"][0]["saved"]
        print("\nsaved for backward by site, first microbatch (MiB)\n\n| site | TP | SP | SP - TP |\n|---|---:|---:|---:|")
        for k in sorted(set(mt) | set(ms), key=lambda k: -max(mt.get(k, 0), ms.get(k, 0))):
            if max(mt.get(k, 0), ms.get(k, 0)) >= 1:
                print(f"| {k} | {mt.get(k, 0):.1f} | {ms.get(k, 0):.1f} | {ms.get(k, 0) - mt.get(k, 0):+.1f} |")

    # per-site cost (wait removed) per rank: median over every profiled step of every round
    cost = {a: {} for a in arms}
    spread = {a: [] for a in arms}
    for a in arms:
        for rnd, rr in by[a].items():
            n = min(len(r["profiled"]) for r in rr.values())
            for i in range(n):
                sites, sp_ = _align({rk: rr[rk]["profiled"][i]["kernels"] for rk in rr})
                spread[a].append(sp_)
                for rk, d in sites.items():
                    for site, (c, w, k) in d.items():
                        cost[a].setdefault(site, {}).setdefault(rk, []).append((c, w, k))

    def stat(a, site, rk):
        v = cost[a].get(site, {}).get(rk)
        if not v:
            return 0.0, 0.0, 0
        return med(x[0] for x in v) / 1e6, med(x[1] for x in v) / 1e6, med(x[2] for x in v)

    print(f"\n## GPU time per site, wait for peers removed (ms per step; median over profiled steps; per rank "
          f"{'/'.join(f'r{r}' for r in ranks)}); wait = time a collective sat waiting for the last rank")
    print(f"(aligned collectives' end-time spread across ranks, median: TP {med(spread['tp'] or [0]) / 1e3:.1f} us, "
          f"SP {med(spread['sp'] or [0]) / 1e3:.1f} us -- the clock check)\n")
    print("| site | TP cost per rank | TP mean | TP wait mean | SP cost per rank | SP mean | SP wait mean | SP - TP |")
    print("|---|---|---:|---:|---|---:|---:|---:|")
    rows = []
    for site in set(cost["tp"]) | set(cost["sp"]):
        t = [stat("tp", site, r) for r in ranks]
        s = [stat("sp", site, r) for r in ranks]
        tm, sm = statistics.mean(x[0] for x in t), statistics.mean(x[0] for x in s)
        tw, sw = statistics.mean(x[1] for x in t), statistics.mean(x[1] for x in s)
        rows.append((site, t, s, tm, sm, tw, sw))
    for site, t, s, tm, sm, tw, sw in sorted(rows, key=lambda x: -abs(x[4] - x[3])):
        if max(tm, sm, tw, sw) * 1000 < min_us:
            continue
        print(f"| {site} | {'/'.join(f'{x[0]:.2f}' for x in t)} | {tm:.2f} | {tw:.2f} | "
              f"{'/'.join(f'{x[0]:.2f}' for x in s)} | {sm:.2f} | {sw:.2f} | {sm - tm:+.2f} |")
    tot = {a: statistics.mean(sum(stat(a, site, r)[0] for site in cost[a]) for r in ranks) for a in arms}
    wt = {a: statistics.mean(sum(stat(a, site, r)[1] for site in cost[a]) for r in ranks) for a in arms}
    print(f"| **all** | | {tot['tp']:.2f} | {wt['tp']:.2f} | | {tot['sp']:.2f} | {wt['sp']:.2f} | "
          f"{tot['sp'] - tot['tp']:+.2f} |")

    # per kernel, rank-mean cost
    print(f"\n## per kernel: GPU time with the wait removed, mean over ranks, median over profiled steps "
          f"(rows >= {min_us:.0f} us)\n")
    print("| site | kernel | TP n | TP ms | TP us/call | SP n | SP ms | SP us/call | SP - TP ms |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    kc = {a: {} for a in arms}
    for a in arms:
        for rnd, rr in by[a].items():
            n = min(len(r["profiled"]) for r in rr.values())
            for i in range(n):
                per_rank = {rk: rr[rk]["profiled"][i]["kernels"] for rk in rr}
                # per (site, kernel) via the same alignment, one key per kernel name
                renamed = {rk: [[f"{s}\t{nm}", nm, st, du] for s, nm, st, du in ks] for rk, ks in per_rank.items()}
                sites, _ = _align(renamed)
                agg = {}
                for rk, d in sites.items():
                    for key, (c, w, k) in d.items():
                        x = agg.setdefault(key, [0.0, 0.0])
                        x[0] += c / len(sites)
                        x[1] += k / len(sites)
                for key, (c, k) in agg.items():
                    kc[a].setdefault(key, []).append((c, k))
    keys = set(kc["tp"]) | set(kc["sp"])

    def kstat(a, key):
        v = kc[a].get(key)
        return (med(x[0] for x in v) / 1e6, med(x[1] for x in v)) if v else (0.0, 0)

    for key in sorted(keys, key=lambda k: (k.split("\t")[0], -abs(kstat("sp", k)[0] - kstat("tp", k)[0]))):
        (tm, tn), (sm, sn) = kstat("tp", key), kstat("sp", key)
        if max(tm, sm) * 1000 < min_us and abs(sm - tm) * 1000 < min_us:
            continue
        site, kern = key.split("\t", 1)
        print(f"| {site} | `{kern[:80]}` | {tn:.0f} | {tm:.2f} | {tm * 1000 / tn if tn else 0:.1f} | {sn:.0f} | "
              f"{sm:.2f} | {sm * 1000 / sn if sn else 0:.1f} | {sm - tm:+.2f} |")

    print("\n## host (CPU) time per site, rank 0, median over profiled steps (ms; forward = outermost labelled scope, "
          "backward = node evaluation)\n")
    print("| site | TP | SP | SP - TP |\n|---|---:|---:|---:|")
    ht = {}
    for a in arms:
        vals = {}
        for rnd, rr in by[a].items():
            for p in rr[min(rr)]["profiled"]:
                for k, v in p["host"].items():
                    vals.setdefault(k, []).append(v)
        n = sum(len(rr[min(rr)]["profiled"]) for rr in by[a].values())
        ht[a] = {k: med(v + [0.0] * (n - len(v))) for k, v in vals.items()}
    for k in sorted(set(ht["tp"]) | set(ht["sp"]), key=lambda k: -abs(ht["sp"].get(k, 0) - ht["tp"].get(k, 0))):
        a, b = ht["tp"].get(k, 0.0), ht["sp"].get(k, 0.0)
        if max(a, b) >= min_us:
            print(f"| {k} | {a / 1000:.2f} | {b / 1000:.2f} | {(b - a) / 1000:+.2f} |")

    print("\n## host waits on the device per site (count / ms per step, rank 0, median over profiled steps): "
          "stream / device / event synchronizes, blocking copies, .item()\n")
    print("| site | TP n | TP ms | SP n | SP ms |\n|---|---:|---:|---:|---:|")
    sy = {}
    for a in arms:
        vals = {}
        n = 0
        for rnd, rr in by[a].items():
            for p in rr[min(rr)]["profiled"]:
                n += 1
                for k, v in p.get("syncs", {}).items():
                    vals.setdefault(k, []).append(v)
        sy[a] = {k: (med([x[0] for x in v] + [0] * (n - len(v))), med([x[1] for x in v] + [0.0] * (n - len(v))))
                 for k, v in vals.items()}
    for k in sorted(set(sy["tp"]) | set(sy["sp"])):
        (tn, tt), (sn, st) = sy["tp"].get(k, (0, 0.0)), sy["sp"].get(k, (0, 0.0))
        print(f"| {k} | {tn:.0f} | {tt / 1000:.2f} | {sn:.0f} | {st / 1000:.2f} |")

    benches = [(a, rnd, r) for a in arms for rnd, rr in by[a].items() for r in [rr[min(rr)]] if r["collectives"]]
    if benches:
        print("\n## single collectives, rank 0 (us): iso = barrier then one call; pipe = 30 back-to-back calls / 30; "
              "host = CPU time per call\n")
        print("| arm run | collective | iso | pipe | host | transport calls |\n|---|---|---:|---:|---:|---|")
        for a, rnd, r in benches:
            for c in r["collectives"]:
                print(f"| {a} r{rnd} | {c['name']} | {c['iso']:.1f} | {c['pipe']:.1f} | {c['host']:.1f} | "
                      f"{c['transport']} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("tp", "sp"))
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--lengths", default="", help="JSON list of microbatches, each a list of sequence lengths")
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8, help="unprofiled steps after the warm steps")
    ap.add_argument("--profiled", type=int, default=3)
    ap.add_argument("--bench", action="store_true", help="time each TP / SP collective alone as well")
    ap.add_argument("--inventory", action="store_true",
                    help="instead of timing: every kernel of one step with its site and its unit (the aten op, "
                         "extension call, Triton launch or collective that launched it, with argument shapes); "
                         "writes inventory-<arm>-rank<r>.json and the units' integer tensors")
    ap.add_argument("--coll-replay", action="store_true",
                    help="instead of timing: replay the inventory's collective calls (ISOEXEC_SP_CHECK_DIR = the "
                         "inventory directory) on the TP group, with this arm's model built")
    ap.add_argument("--table", type=Path, help="print the tables of the runs in this directory")
    ap.add_argument("--min-us", type=float, default=200.0)
    args = ap.parse_args()
    if args.table:
        table(args.table, args.min_us)
    elif args.arm:
        run(args)
    else:
        ap.error("--arm (a torchrun profile run) or --table")


if __name__ == "__main__":
    sys.exit(main())
