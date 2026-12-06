"""Replay the units of the slice trainer's step one at a time, from the inventory ``trainer_sp_profile_gpu --inventory``
writes, and model the step as the sum of count x time per unit (not collected by pytest).

A unit is what launched a kernel: an aten op, an IsoExec C-extension call, a Triton launch, or (outermost on the
stack) a collective entry point. Each single-GPU unit is rebuilt from its recorded signature (tensors of the recorded
shape, dtype and stride; integer and bool tensors with the step's own values; scalars by value) and timed alone:

    python -m isoexec.models.glm5_3_flash.tests.trainer_sp_replay_gpu --single <inventory dir> --arm tp [--rank 0]

on ONE card (its lock only): a long sleep kernel first, so the host has enqueued the unit before the device starts it,
then CUDA events around the unit; the median and the min of ``--iters`` (50) calls after 5 warm calls. A unit the
backward launched replays inside an autograd graph task (the forward-only GEMM scope keys on it). One profiled call of
each unit checks that the replay launched the kernels the step launched for it.

Collectives replay on their own group, in the step's order of the outermost collective calls (every rank its own
recorded arguments, so the EP exchange's splits agree), inside the profile harness with the model built (the
row-parallel projections are closures of the model's projection sets):

    ISOEXEC_SP_CHECK_DIR=<inventory dir> torchrun --standalone --nproc-per-node 4 \\
        -m isoexec.models.glm5_3_flash.tests.trainer_sp_profile_gpu --arm sp --coll-replay

each one 50 times after 5 warm calls behind a barrier and a synchronize; the minimum over ranks is the wire time
without the ranks' skew. ``--model <inventory dir>`` prints the per-site and total model, TP against SP.
"""
import argparse
import importlib
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

DTYPES = {"c10::BFloat16": torch.bfloat16, "float": torch.float32, "double": torch.float64, "c10::Half": torch.float16,
          "long int": torch.int64, "int": torch.int32, "bool": torch.bool, "unsigned char": torch.uint8,
          "signed char": torch.int8, "short int": torch.int16}


# ------------------------------------------------------------------------------------------------ arguments
class Unreplayable(Exception):
    pass


def _value(v, dev):
    if isinstance(v, str):
        if v.startswith("torch."):
            return getattr(torch, v[len("torch."):])
        if v.startswith("cuda"):
            return dev
    return v


def build(meta, ints, dev, group=None, params=None, tp=None):
    if "shape" in meta:
        dtype = getattr(torch, meta["dtype"])
        real = (params or {}).get(meta.get("param"))
        if real is not None and list(real.shape) == meta["shape"] and list(real.stride()) == meta["stride"]:
            return real.detach()
        where = dev if meta.get("device", "cuda") != "cpu" else torch.device("cpu")
        if "int" in meta:
            if ints is None:
                raise Unreplayable("integer tensor values not kept")
            return ints[meta["int"]].to(where)
        shape, stride = meta["shape"], meta["stride"]
        n = 1 + sum((s - 1) * st for s, st in zip(shape, stride) if s > 0) if all(shape) else 0
        if dtype.is_floating_point:
            if dtype.itemsize == 1:
                base = (torch.randn(n, device=where) * 0.5).to(dtype)
            else:
                base = torch.randn(n, dtype=dtype, device=where) * 0.5
        else:
            base = torch.zeros(n, dtype=dtype, device=where)
        return base.as_strided(shape, stride)
    if "seq" in meta:
        return [build(v, ints, dev, group, params, tp) for v in meta["seq"]]
    if "v" in meta:
        return _value(meta["v"], dev)
    if "group" in meta:
        if group is None:
            raise Unreplayable("a process group outside a collective replay")
        return group
    if meta.get("type") == "DistTp" and tp is not None:
        return tp
    if meta.get("type") == "RedOpType":  # the step's all-reduces are sums (log-prob normalizer, SP grads)
        import torch.distributed as dist

        return dist.ReduceOp.SUM
    raise Unreplayable(f"argument of type {meta.get('type')}")


def _resolve(name):
    parts = name.split(".")
    for i in range(len(parts) - 1, 0, -1):
        mod = sys.modules.get(".".join(parts[:i]))
        if mod is None:
            try:
                mod = importlib.import_module(".".join(parts[:i]))
            except ImportError:
                continue
        obj = mod
        for p in parts[i:]:
            obj = getattr(obj, p)
        return obj
    raise Unreplayable(f"cannot resolve {name}")


def load_extensions(inv):
    for e in inv.get("extensions", []):
        if isinstance(e, dict) and e["module"] not in sys.modules:
            spec = importlib.util.spec_from_file_location(e["module"], e["file"])
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules[e["module"]] = mod


def _prof_args(sig, dev):
    """A 'prof' unit (no logged call): rebuild from the profiler's input shapes / dtypes / concrete scalars."""
    args = []
    for i, shape in enumerate(sig["shapes"]):
        dt = sig["dtypes"][i] if i < len(sig["dtypes"]) else ""
        conc = sig["concrete"][i] if i < len(sig["concrete"]) else ""
        if isinstance(shape, list) and shape and isinstance(shape[0], int) or (shape == [] and dt in DTYPES and not conc):
            dtype = DTYPES.get(dt)
            if dtype is None:
                raise Unreplayable(f"profiler dtype {dt}")
            args.append(torch.randn(shape, device=dev).to(dtype) if dtype.is_floating_point
                        else torch.zeros(shape, dtype=dtype, device=dev))
        elif conc not in ("", "None"):
            try:
                args.append(json.loads(conc.lower()) if conc.lower() in ("true", "false") else
                            (int(conc) if conc.lstrip("-").isdigit() else float(conc)))
            except ValueError as exc:
                raise Unreplayable(f"concrete input {conc}") from exc
        else:
            raise Unreplayable(f"input {i} of {sig['name']}: shape {shape} dtype {dt}")
    return args


def make_call(sig, ints, dev, group=None, tp=None, params=None, projections=()):
    """A zero-argument callable that runs the unit once on fresh arguments built from ``sig`` (the real parameter
    for a parameter argument when ``params`` has it)."""
    kind, name = sig["kind"], sig["name"]
    if kind == "prof":
        ns, _, op = name.partition("::")
        fn = getattr(getattr(torch.ops, ns), op)
        args = _prof_args(sig, dev)
        return lambda: fn(*args)
    if kind == "none":
        raise Unreplayable(f"no call recorded (innermost CPU op {name})")
    if kind == "triton":
        raise Unreplayable("a Triton launch outside any logged call")
    a = [build(m, ints, dev, group, params, tp) for m in sig["args"]]
    k = {kk: build(m, ints, dev, group, params, tp) for kk, m in sig["kwargs"].items()}
    if kind == "aten":
        ns, op, overload = name.split(".")
        fn = getattr(getattr(getattr(torch.ops, ns), op), overload)
    elif kind == "ext":
        mod, _, fname = name.rpartition(".")
        if mod not in sys.modules:
            raise Unreplayable(f"extension module {mod} not loaded")
        fn = getattr(sys.modules[mod], fname)
    elif kind == "coll" and name.startswith("Bf16CheckpointProjections."):
        attr = name.rsplit(".", 1)[1]
        owner = next((p for p in projections if getattr(p, attr, None) is not None), None)
        if owner is None:
            raise Unreplayable(f"{name}: no projection set holds it in this process (replay it with the model built)")
        fn = getattr(owner, attr)
    elif kind == "coll":
        fn = _resolve(name)
    else:
        raise Unreplayable(kind)
    return lambda: fn(*a, **k)


class _InBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, box):
        ctx.box = box
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        ctx.box["out"] = ctx.box["fn"]()
        return grad, None


def in_scope(site, fn):
    """Run ``fn`` where the step ran the unit: inside an autograd graph task for a backward site."""
    if not site.startswith("bwd"):
        return fn()
    box = dict(fn=fn)
    x = torch.zeros(1, device="cuda", requires_grad=True)
    _InBackward.apply(x, box).sum().backward()
    return box["out"]


def setup_process(inv_dir: Path, arm: str):
    """The trainer process's kernel installs (GEMM overrides, scopes, extensions), without the model."""
    from isoexec.compiler.source import ModelSource
    from isoexec.runtimes.trainer_installs import install_trainer_process

    model_path = os.environ["ISOEXEC_GLM53_SLICE"]
    deploy = sorted(inv_dir.glob(f"deploy-*-{arm}-*.json"))
    if deploy:
        os.environ["ISOEXEC_GLM53_DEPLOYMENT"] = str(deploy[0])
    raw = json.loads(Path(model_path, "config.json").read_text())
    install_trainer_process(model_path, source=ModelSource("isoexec.models.glm5_3_flash"), raw_config=raw,
                            deterministic_attention_backward=True)


# ---------------------------------------------------------------------------------------------- single GPU
def _sleep_cycles(us: float) -> int:
    return int(us * 2000)  # ~2 GHz SM clock; a little long is harmless


def time_single(site, fn, iters, warm=5):
    def loop():
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        host = (time.perf_counter() - t0) * 1e6
        torch.cuda.synchronize()
        a = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        b = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            torch.cuda._sleep(_sleep_cycles(3 * host + 50))
            a[i].record()
            fn()
            b[i].record()
        torch.cuda.synchronize()
        return host, [x.elapsed_time(y) * 1000 for x, y in zip(a, b)]

    host, ts = in_scope(site, loop)
    return dict(median_us=statistics.median(ts), min_us=min(ts), host_us=host)


def _pointer_like(meta) -> bool:
    """An integer argument that looks like a device address (a raw pointer the step passed): not replayable."""
    if "seq" in meta:
        return any(_pointer_like(v) for v in meta["seq"])
    v = meta.get("v")
    return isinstance(v, int) and not isinstance(v, bool) and v > 1 << 40


def single(args):
    """Replay the units from ``--start``, one JSON line per unit in ``replay-...jsonl`` (a 'start' line first, so a
    unit that kills the CUDA context is known: the driver restarts past it). With every unit done, one profiled call
    of each unit that replayed checks its kernels, and the JSON is written."""
    inv_dir = Path(args.single)
    inv = json.loads((inv_dir / f"inventory-{args.arm}-rank{args.rank}.json").read_text())
    ints_all = torch.load(inv_dir / f"inventory-{args.arm}-rank{args.rank}-ints.pt")
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    setup_process(inv_dir, args.arm)
    load_extensions(inv)
    units = [u for u in inv["units"] if not u["comm"]]
    if args.only:
        units = [u for u in units if args.only in u["site"] or args.only in u["name"]]
    stem = inv_dir / f"replay-{args.arm}-rank{args.rank}{args.tag}"
    log = Path(f"{stem}.jsonl")
    done = {}
    if args.start and log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if "unit" in r and "start" not in r:
                done[r["unit"]] = r
        crashed = [json.loads(x)["unit"] for x in log.read_text().splitlines() if '"start"' in x]
        for i in crashed:
            if i not in done and i < args.start:
                done[i] = dict(unit=i, error="killed the CUDA context (illegal access) in an earlier pass")
    elif log.exists():
        log.unlink()
    print(f"[SP-REPLAY] {args.arm} rank {args.rank}: {len(units)} single-GPU units from {args.start} "
          f"({sum(1 for u in inv['units'] if u['comm'])} collective units left to the collective replay)", flush=True)

    def record(u):
        return dict(site=u["site"], sig=u["sig"], kind=u["kind"], name=u["name"], count=u["count"],
                    profile_us=u["profile_us"], kernels={k: v["count"] / u["count"] for k, v in u["kernels"].items()})

    with log.open("a") as fh:
        for i, u in enumerate(units):
            if i < args.start or i in done:
                continue
            fh.write(json.dumps(dict(unit=i, start=True)) + "\n")
            fh.flush()
            rec = dict(unit=i)
            sig = inv["sigs"][u["sig"]]
            try:
                if any(_pointer_like(m) for m in sig.get("args", []) + list(sig.get("kwargs", {}).values())):
                    raise Unreplayable("a raw device-pointer argument")
                fn = make_call(sig, ints_all.get(u["sig"]), dev)
                rec.update(time_single(u["site"], fn, args.iters))
            except Exception as exc:  # noqa: BLE001 -- a unit that cannot replay keeps its profile time, flagged
                rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                torch.cuda.synchronize()
            done[i] = rec
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if (i + 1) % 100 == 0:
                print(f"[SP-REPLAY] {i + 1}/{len(units)}", flush=True)
    # one profiled call of each unit that replayed: did it launch the step's kernels?
    from torch.profiler import ProfilerActivity, profile

    from isoexec.models.glm5_3_flash.tests.trainer_sp_profile_gpu import _device_work, _launchers

    calls = {}
    for i, u in enumerate(units):
        if "median_us" in done.get(i, {}):
            calls[i] = make_call(inv["sigs"][u["sig"]], ints_all.get(u["sig"]), dev)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i, fn in calls.items():
            def labelled(i=i, fn=fn):  # the label opens on the thread that runs the unit (autograd's, for bwd)
                with torch.profiler.record_function(f"unit:{i}"):
                    return fn()
            in_scope(units[i]["site"], labelled)
        torch.cuda.synchronize()
    events = list(prof.events())
    _, launcher = _launchers(events)
    seen = {}
    for e in events:
        if not _device_work(e) or e.name.startswith("unit:"):
            continue
        p = launcher(e)
        while p is not None and not p.name.startswith("unit:"):
            p = p.cpu_parent
        if p is not None:
            d = seen.setdefault(int(p.name[5:]), {})
            d[e.name] = d.get(e.name, 0) + 1
    out = []
    for i, u in enumerate(units):
        rec = dict(record(u), **{k: v for k, v in done.get(i, dict(error="not run")).items() if k != "unit"})
        if i in calls:
            got = seen.get(i, {})
            rec["replay_kernels"] = got
            rec["same_kernels"] = {k: round(v) for k, v in rec["kernels"].items()} == got
        out.append(rec)
    path = Path(f"{stem}.json")
    path.write_text(json.dumps(dict(arm=args.arm, rank=args.rank, iters=args.iters,
                                    device=torch.cuda.get_device_name(), visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
                                    units=out)))
    bad = sum(1 for r in out if "error" in r)
    diff = sum(1 for r in out if r.get("same_kernels") is False)
    print(f"[SP-REPLAY] wrote {path}: {len(out)} units, {bad} not replayable, {diff} with other kernels than the step",
          flush=True)


# ---------------------------------------------------------------------------------------------- collectives
def replay_collectives(inv_dir: Path, arm: str, iters: int, model=None):
    """Replay the step's outermost collective calls on the TP group (torch.distributed and Megatron's parallel state
    already set up). With the trainer's ``model`` built in this process, the row-parallel projections (GEMM + AR /
    RS closures) replay too, on the real weights."""
    import gc

    import megatron.core.parallel_state as mpu
    import torch.distributed as dist

    from isoexec.models.glm5_3_flash import bf16
    from isoexec.models.glm5_3_flash.parallel import DistTp

    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", torch.cuda.current_device())
    group = mpu.get_tensor_model_parallel_group()
    tp = DistTp(group)
    params = {n: p for n, p in model.named_parameters()} if model is not None else {}
    projections = [o for o in gc.get_objects() if issubclass(type(o), bf16.Bf16CheckpointProjections)]
    mine = json.loads((inv_dir / f"inventory-{arm}-rank{rank}.json").read_text())
    ints = torch.load(inv_dir / f"inventory-{arm}-rank{rank}-ints.pt")
    first = json.loads((inv_dir / f"inventory-{arm}-rank0.json").read_text())
    n = len(first["coll_seq"])
    assert len(mine["coll_seq"]) == n, f"rank {rank}: {len(mine['coll_seq'])} collective calls, rank 0 {n}"
    groups = {}  # one group per rank-0 signature; its first position is the representative
    for i, s in enumerate(first["coll_seq"]):
        groups.setdefault(s, []).append(i)
    site_of = {u["sig"]: u["site"] for u in first["units"] if u["kind"] == "coll"}
    res = []
    for s0, pos in groups.items():
        i = pos[0]
        sig = mine["sigs"][mine["coll_seq"][i]]
        rec = dict(name=first["sigs"][s0]["name"], sig0=s0, count=len(pos), site=site_of.get(s0, "~not in a kernel"),
                   arguments=describe(first["sigs"][s0]))
        try:
            fn = make_call(sig, ints.get(mine["coll_seq"][i]), dev, group=group, tp=tp, params=params,
                           projections=projections)
            ok = True
        except Unreplayable as exc:
            rec["error"] = str(exc)
            ok = False
        flags = torch.tensor([int(ok)], device=dev)
        dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=group)
        if not flags.item():
            rec.setdefault("error", "another rank cannot replay it")
            res.append(rec)
            continue
        with torch.no_grad():
            for _ in range(5):
                fn()
            ts = []
            for _ in range(iters):
                dist.barrier(group=group)
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                fn()
                b.record()
                torch.cuda.synchronize()
                ts.append(a.elapsed_time(b) * 1000)
        rec.update(median_us=statistics.median(ts), min_us=min(ts))
        res.append(rec)
    allres = [None] * world
    dist.all_gather_object(allres, res)
    if rank == 0:
        merged = []
        for k, rec in enumerate(res):
            per = [allres[r][k] for r in range(world)]
            m = dict(rec)
            if "median_us" in rec:
                m["rank_median_us"] = [p["median_us"] for p in per]
                m["rank_min_us"] = [p["min_us"] for p in per]
                m["wire_us"] = min(m["rank_median_us"])
                m["skew_us"] = max(m["rank_median_us"]) - min(m["rank_median_us"])
            merged.append(m)
        path = inv_dir / f"coll-{arm}{os.environ.get('ISOEXEC_SP_REPLAY_TAG', '')}.json"
        path.write_text(json.dumps(dict(arm=arm, world=world, iters=iters, visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
                                        collectives=merged)))
        bad = sum(1 for m in merged if "error" in m)
        print(f"[SP-REPLAY] wrote {path}: {len(merged)} collective signatures ({bad} not replayable), {n} calls",
              flush=True)


# ------------------------------------------------------------------------------------------------ inventory
_SHORT = {"bfloat16": "bf16", "float32": "f32", "float16": "f16", "int64": "i64", "int32": "i32", "bool": "b8",
          "uint8": "u8", "int8": "i8", "float8_e4m3fn": "e4m3"}


def describe(sig) -> str:
    """One line of a unit's arguments: dtype[shape] (param name) for tensors, values for scalars."""
    if sig["kind"] in ("prof", "none"):
        return " ".join(f"{d}{s}" for s, d in zip(sig.get("shapes", []), sig.get("dtypes", [])) if s)

    def one(m):
        if "shape" in m:
            t = f"{_SHORT.get(m['dtype'], m['dtype'])}{m['shape']}"
            return t + (f"({m['param']})" if "param" in m else "")
        if "seq" in m:
            inner = [one(v) for v in m["seq"]]
            return "[" + ", ".join(inner[:6]) + (", ..." if len(inner) > 6 else "") + "]"
        if "v" in m:
            return repr(m["v"])
        if "group" in m:
            return f"group{m['group']}"
        return m.get("type", "?")

    return ", ".join([one(m) for m in sig["args"]] + [f"{k}={one(m)}" for k, m in sig["kwargs"].items()])


def inventory_table(inv_dir: Path, rank: int):
    """Per site, each arm's units (name, arguments, calls per step, kernels per call, profile time), and the
    signatures only one arm has (the rest are the same work in both arms)."""
    inv = {a: json.loads((inv_dir / f"inventory-{a}-rank{rank}.json").read_text()) for a in ("tp", "sp")}
    keyed = {a: {(u["site"], u["sig"]): u for u in inv[a]["units"]} for a in inv}
    summary = {}
    print(f"# kernel inventory, one step, rank {rank}: microbatches {inv['tp']['lengths']}; rows per rank TP "
          f"{inv['tp']['rows_per_rank']}, SP {inv['sp']['rows_per_rank']}\n")
    for a in ("tp", "sp"):
        k = sum(u["kernels"][n]["count"] for u in inv[a]["units"] for n in u["kernels"])
        print(f"{a}: {len(inv[a]['units'])} (site, unit) rows, {sum(u['count'] for u in inv[a]['units'])} unit calls, "
              f"{k} kernels, {len(inv[a]['coll_seq'])} outermost collective calls; profile kernel time "
              f"{sum(u['profile_us'] for u in inv[a]['units']) / 1000:.1f} ms")
    same = set(keyed["tp"]) & set(keyed["sp"])
    same_n = [x for x in same if keyed["tp"][x]["count"] == keyed["sp"][x]["count"]]
    print(f"\n{len(same_n)} (site, signature) rows are the same in both arms (same calls per step); they cancel in "
          f"TP vs SP. Rows that differ, per site:\n")
    print("| site | arm | unit | arguments | calls | kernels per call | profile us |\n|---|---|---|---|---:|---|---:|")
    for a in ("tp", "sp"):
        for key, u in sorted(keyed[a].items()):
            if key in same_n:
                continue
            sig = inv[a]["sigs"][u["sig"]]
            ks = "; ".join(f"{v['count'] // max(u['count'], 1)}x {n[:50]}" for n, v in u["kernels"].items())
            print(f"| {u['site']} | {a} | {u['kind']} {u['name'].rsplit('.', 2)[-2] if u['kind'] == 'aten' else u['name'].rsplit('.', 1)[-1]} "
                  f"| {describe(sig)[:160]} | {u['count']} | {ks[:200]} | {u['profile_us']:.0f} |")
    for a in ("tp", "sp"):
        summary[a] = [dict(u, arguments=describe(inv[a]["sigs"][u["sig"]]),
                           same_in_other_arm=(u["site"], u["sig"]) in same_n) for u in inv[a]["units"]]
    (inv_dir / f"summary-rank{rank}.json").write_text(json.dumps(summary, indent=1))


# ---------------------------------------------------------------------------------------------------- model
def model(inv_dir: Path, rank: int):
    """count x per-call time, summed per site. Per-call time: single-GPU units, the min over the replay repeats of each
    repeat's median; collectives, the min over repeats of the wire time (min over ranks of the per-rank median).
    A unit that did not replay keeps its inventory-step profile time (flagged). The harness's own step barrier is
    left out."""
    arms = ("tp", "sp")
    inv = {a: json.loads((inv_dir / f"inventory-{a}-rank{rank}.json").read_text()) for a in arms}
    reps = {a: [json.loads(f.read_text()) for f in sorted(inv_dir.glob(f"replay-{a}-rank{rank}*.json"))] for a in arms}
    cols = {a: [json.loads(f.read_text()) for f in sorted(inv_dir.glob(f"coll-{a}*.json"))] for a in arms}
    rows = {a: {} for a in arms}
    for a in arms:
        rep = {}
        for r in reps[a]:
            for u in r["units"]:
                rep.setdefault((u["site"], u["sig"]), []).append(u)
        for u in inv[a]["units"]:
            if u["comm"] or u["site"] == "fwd ~STEP":
                continue
            got = [x for x in rep.get((u["site"], u["sig"]), []) if "median_us" in x]
            row = dict(site=u["site"], sig=u["sig"], kind=u["kind"], name=u["name"], count=u["count"], coll=False)
            if got:
                row.update(per=min(x["median_us"] for x in got), src="replay",
                           other_kernels=any(x.get("same_kernels") is False for x in got))
            else:
                row.update(per=u["profile_us"] / u["count"], src="profile")
            rows[a][(u["site"], u["sig"])] = row
        best = {}
        for c in (c for r in cols[a] for c in r["collectives"]):
            b = best.setdefault(c["sig0"], dict(c, wires=[]))
            if "wire_us" in c:
                b["wires"].append(c["wire_us"])
        prof_of = {}
        for u in inv[a]["units"]:
            if u["kind"] == "coll":
                prof_of.setdefault(u["sig"], [0.0, 0])
                prof_of[u["sig"]][0] += u["profile_us"]
                prof_of[u["sig"]][1] += u["count"]
        for sig, c in best.items():
            if c["site"] == "fwd ~STEP":
                continue
            row = dict(site=c["site"], sig=sig, kind="coll", name=c["name"], count=c["count"], coll=True,
                       arguments=c.get("arguments", ""))
            if c["wires"]:
                row.update(per=min(c["wires"]), src="replay", skew=c.get("skew_us"))
            else:
                pu, pn = prof_of.get(sig, [0.0, 1])
                row.update(per=pu / max(pn, 1), src="profile", error=c.get("error"))
            rows[a][(c["site"], sig)] = row
    same = {k for k in rows["tp"] if k in rows["sp"] and rows["tp"][k]["count"] == rows["sp"][k]["count"]}
    site_t = {a: {} for a in arms}
    for a in arms:
        for k, r in rows[a].items():
            t = site_t[a].setdefault(r["site"], [0.0, 0.0])
            t[1 if r["coll"] else 0] += r["count"] * r["per"]
    print(f"# step model, rank {rank}: count x per-call time (single-GPU units: min over {len(reps['tp'])} / "
          f"{len(reps['sp'])} replay repeats of the median; collectives: min over {len(cols['tp'])} / "
          f"{len(cols['sp'])} repeats of the wire time)\n")
    print("| site | TP compute ms | TP collective ms | SP compute ms | SP collective ms | SP - TP ms |\n"
          "|---|---:|---:|---:|---:|---:|")
    out = []
    for site in set(site_t["tp"]) | set(site_t["sp"]):
        t, s_ = site_t["tp"].get(site, [0.0, 0.0]), site_t["sp"].get(site, [0.0, 0.0])
        out.append((site, t, s_, sum(s_) - sum(t)))
    for site, t, s_, d in sorted(out, key=lambda r: -abs(r[3])):
        if abs(d) < 10 and max(sum(t), sum(s_)) < 300:
            continue
        print(f"| {site} | {t[0] / 1000:.3f} | {t[1] / 1000:.3f} | {s_[0] / 1000:.3f} | {s_[1] / 1000:.3f} | "
              f"{d / 1000:+.3f} |")
    tot = {a: [sum(v[0] for v in site_t[a].values()), sum(v[1] for v in site_t[a].values())] for a in arms}
    print(f"| **total** | {tot['tp'][0] / 1000:.2f} | {tot['tp'][1] / 1000:.2f} | {tot['sp'][0] / 1000:.2f} | "
          f"{tot['sp'][1] / 1000:.2f} | {(sum(tot['sp']) - sum(tot['tp'])) / 1000:+.2f} |")
    same_t = {a: sum(rows[a][k]["count"] * rows[a][k]["per"] for k in same) for a in arms}
    print(f"\nTP {sum(tot['tp']) / 1000:.2f} ms, SP {sum(tot['sp']) / 1000:.2f} ms per step (device time, no host "
          f"gaps). Units with the same signature and calls in both arms: TP {same_t['tp'] / 1000:.2f} ms, SP "
          f"{same_t['sp'] / 1000:.2f} ms (the same work; the difference is the replay repeats' noise).")
    for a in arms:
        fb = [r for r in rows[a].values() if r["src"] == "profile"]
        ok = [r for r in rows[a].values() if r["src"] == "replay"]
        ok_t = sum(r['count'] * r['per'] for r in ok)
        fb_t = sum(r['count'] * r['per'] for r in fb)
        bad = sum(1 for r in ok if r.get("other_kernels"))
        print(f"{a}: {len(ok)} rows replayed ({ok_t / 1000:.2f} ms; {bad} launched other kernels than the step), "
              f"{len(fb)} rows on profile time ({fb_t / 1000:.2f} ms)")
    print("\n## the rows only one arm has, or with other calls per step (the TP - SP difference), by per-step time\n")
    print("| arm | site | unit | arguments | calls | us per call | ms per step | source |\n|---|---|---|---|---:|---:|---:|---|")
    diff = [(a, r) for a in arms for k, r in rows[a].items() if k not in same]
    for a, r in sorted(diff, key=lambda x: -x[1]["count"] * x[1]["per"]):
        if r["count"] * r["per"] < 20:
            continue
        sig = inv[a]["sigs"].get(r["sig"])
        args = r.get("arguments") or (describe(sig) if sig else "")
        print(f"| {a} | {r['site']} | {r['kind']} {r['name'].rsplit('.', 2 if r['kind'] == 'aten' else 1)[-2 if r['kind'] == 'aten' else -1]} "
              f"| {args[:110]} | {r['count']} | {r['per']:.1f} | {r['count'] * r['per'] / 1000:.3f} | {r['src']} |")
    (inv_dir / f"model-rank{rank}.json").write_text(json.dumps(
        {a: [dict(r, key=list(k), same=k in same) for k, r in rows[a].items()] for a in arms}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", help="inventory directory: replay the single-GPU units on cuda:0")
    ap.add_argument("--model", help="inventory directory: print the step model")
    ap.add_argument("--inventory-table", help="inventory directory: print the TP / SP inventory and its differences")
    ap.add_argument("--arm", choices=("tp", "sp"))
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--only", default="", help="replay only units whose site or name contains this")
    ap.add_argument("--tag", default="", help="suffix of the output file name (one per repeat)")
    ap.add_argument("--start", type=int, default=0, help="resume the single replay at this unit (after a crash)")
    args = ap.parse_args()
    if args.single:
        single(args)
    elif args.model:
        model(Path(args.model), args.rank)
    elif args.inventory_table:
        inventory_table(Path(args.inventory_table), args.rank)
    else:
        ap.error("--single, --model or --inventory-table")


if __name__ == "__main__":
    sys.exit(main())
