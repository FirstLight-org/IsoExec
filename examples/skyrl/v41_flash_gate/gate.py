#!/usr/bin/env python3
"""Live gate of one run_v41_flash.sh arm: checks what every process built against RUN/launch.json, stage by stage,
and kills the arm on the first FAIL (RUN/gate.json).

    gate.py live   --run RUN --pid ROOT_PID     beside a running arm; exit 0 PASS, 1 FAIL
    gate.py replay --run RUN                    the same checks on a finished run directory
    gate.py accept --run RUN                    acceptance checks on a finished arm's logs
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spec  # noqa: E402

FLAG_FIELD = re.compile(r"fusion|fused|recompute|mlp_chunks|^sequence_parallel$|^deterministic_mode$"
                        r"|^moe_router_bias_update_rate$|^moe_router_enable_expert_bias$|^gradient_accumulation")
STAGES = ("config", "engine", "sleep", "trainer", "runtime")
DEADLINES = dict(config=900, engine=4200, sleep=900, trainer=3600, runtime=3600)
PATH_KEYS = re.compile(r"trainer\.(ckpt_path|log_path|export_path)|.*optimizer_offload_to_disk\.dir")


class Evidence:
    def __init__(self, run: Path, launch: dict):
        self.run, self.launch = run, launch
        self.probe = run / "probe"
        self.events: list[dict] = []
        self._seen: set[str] = set()
        self.procs: dict[int, dict] = {}

    def refresh(self) -> None:
        if not self.probe.is_dir():
            return
        for path in sorted(self.probe.glob("*.json")):
            if path.name in self._seen:
                continue
            try:
                self.events.append(json.loads(path.read_text()))
                self._seen.add(path.name)
            except (OSError, ValueError):
                pass        # read race with the rename; next poll

    def kind(self, name: str) -> list[dict]:
        return [e for e in self.events if e.get("kind") == name]

    def config(self):
        path = self.run / "resolved-config.json"
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return None

    def policy(self) -> list[dict]:
        by_rank = {}
        for e in self.kind("trainer_built"):
            if e.get("role") == "policy":
                by_rank[e.get("grid", {}).get("rank")] = e
        return [by_rank[r] for r in sorted(by_rank, key=lambda r: (r is None, r))]

    def workers(self) -> list[dict]:
        """One record per engine worker process (each engine has its own ranks 0..TP-1)."""
        by_pid = {}
        for e in self.kind("engine_worker"):
            by_pid[(e.get("host"), e.get("pid"))] = e
        return sorted(by_pid.values(), key=lambda e: (str(dig(e, "grid.cuda_uuid")), e.get("rank") or 0))

    def runtime(self) -> list[dict]:
        by_rank = {}
        for e in self.kind("train_runtime"):
            if e.get("call") == 1:
                by_rank[e.get("grid", {}).get("rank")] = e
        return list(by_rank.values())

    def sleeps(self) -> list[dict]:
        return [e for e in self.kind("engine_sleep") if e.get("call") == "sleep"]

    def scan(self, root: int | None, run_id: str) -> None:
        par = {}
        for d in os.listdir("/proc"):
            if d.isdigit():
                try:
                    with open(f"/proc/{d}/stat") as f:
                        s = f.read()
                    par[int(d)] = int(s[s.rfind(")") + 2:].split()[1])
                except (OSError, ValueError, IndexError):
                    pass
        tree = descendants(root, par) if root else set()
        for pid in par:
            if pid in tree or (pid not in self.procs and run_id and run_id_of(pid) == run_id):
                tree.add(pid)
        for pid in tree:
            rec = self.procs.get(pid)
            if rec is None:
                rec = self.procs[pid] = dict(pid=pid, exe=readlink(f"/proc/{pid}/exe"), cmd=cmdline(pid),
                                             env=environ(pid), maps=set())
            rec["cmd"] = cmdline(pid) or rec["cmd"]     # Ray workers retitle themselves after start
            rec["maps"] |= mapped(pid)

    def remote(self) -> dict:
        """Other nodes' processes of the arm, from their watchers (RUN/nodes/<host>/procs.json)."""
        out = {}
        for path in sorted(self.run.glob("nodes/*/procs.json")):
            try:
                for rec in json.loads(path.read_text()):
                    out[f"{path.parent.name}:{rec['pid']}"] = dict(rec, host=path.parent.name)
            except (OSError, ValueError, KeyError, TypeError):
                pass        # read race with the watcher's rename
        return out


def descendants(root, par):
    kids = {}
    for pid, ppid in par.items():
        kids.setdefault(ppid, []).append(pid)
    out, stack = {root}, [root]
    while stack:
        for c in kids.get(stack.pop(), []):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def readlink(path):
    try:
        return os.path.realpath(os.readlink(path))
    except OSError:
        return None


def cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace").strip()[:300]
    except OSError:
        return ""


def environ(pid):
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            raw = f.read()
    except OSError:
        return None
    out = {}
    for item in raw.split(b"\0"):
        if b"=" in item:
            k, _, v = item.partition(b"=")
            out[k.decode(errors="replace")] = v.decode(errors="replace")
    return out


def run_id_of(pid):
    env = environ(pid)
    return env.get("V41_RUN_ID") if env else None


def mapped(pid):
    try:
        with open(f"/proc/{pid}/maps") as f:
            return {line.split(None, 5)[5].strip() for line in f if line.count(" ") >= 5 and ".so" in line}
    except (OSError, IndexError):
        return set()


def kill_tree(root: int | None, run_id: str, log) -> list[int]:
    """SIGTERM every process of the arm (descendants of root, and anything carrying the run id), 45 s, SIGKILL."""
    def members():
        par = {}
        for d in os.listdir("/proc"):
            if d.isdigit():
                try:
                    with open(f"/proc/{d}/stat") as f:
                        s = f.read()
                    state, ppid = s[s.rfind(")") + 2:].split()[:2]
                    if state not in ("Z", "X"):
                        par[int(d)] = int(ppid)
                except (OSError, ValueError, IndexError):
                    pass
        found = descendants(root, par) if root else set()
        found |= {p for p in par if run_id and run_id_of(p) == run_id and not helper(p, par)}
        found.discard(os.getpid())
        return found

    launcher = int(os.environ.get("V41_LAUNCHER_PID") or 0)

    def helper(pid, par):
        """The launcher and its own helpers (reached without passing the arm's root): spared so it can clean up."""
        seen = 0
        while pid and seen < 64:
            if pid == root:
                return False
            if pid == launcher:
                return True
            pid, seen = par.get(pid, 0), seen + 1
        return False
    victims = sorted(members())
    log(f"GATE killing {len(victims)} processes of the arm: {victims[:40]}")
    for sig, wait in ((signal.SIGTERM, 45), (signal.SIGKILL, 15)):
        for pid in members():
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        end = time.time() + wait
        while time.time() < end and members():
            time.sleep(1)
    return victims


def dig(d, path, default=None):
    for part in path.split("."):
        if isinstance(d, dict) and part in d:
            d = d[part]
        else:
            return default
    return d


def first(d, *paths):
    for p in paths:
        v = dig(d, p, KeyError)
        if v is not KeyError:
            return v
    return None


def parse_value(text: str):
    low = text.strip()
    if low in ("true", "True"):
        return True
    if low in ("false", "False"):
        return False
    if low in ("null", "None", "~"):
        return None
    try:
        return int(low)
    except ValueError:
        pass
    try:
        return float(low)
    except ValueError:
        pass
    try:
        return json.loads(low)
    except ValueError:
        return low


def same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or (isinstance(a, bool) and isinstance(b, bool) and a == b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(a)))
    if isinstance(a, str) and isinstance(b, str):
        return a == b or a.split(".")[-1] == b.split(".")[-1]       # enum rendered "Cls.NAME" vs "NAME"
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def tcs(event) -> list[dict]:
    return [t["fields"] for t in event.get("transformer_configs", [])]


def provider_tc(event):
    entries = event.get("transformer_configs", [])
    for t in entries:
        if any(w == "worker.provider" for w in t["where"]):
            return t["fields"]
    return entries[0]["fields"] if entries else None


def under(path, root) -> bool:
    if not path or not root:
        return False
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root.rstrip("/") + "/")


def engine_count(launch: dict) -> tuple[int, int]:
    """(engines, engine TP) of the launch."""
    return int(launch["engines"]), int(launch["engine_tp"])


def trainer_ranks(launch: dict) -> int:
    t = launch["trainer"]
    return int(t["tp"]) * int(t["dp"]) * int(t.get("pp", 1)) * int(t.get("cp", 1))


class Gate:
    def __init__(self, ev: Evidence, launch: dict, log):
        self.ev, self.launch, self.log = ev, launch, log
        self.arm = launch["arm"]
        self.native = self.arm in spec.NATIVE_ARMS
        self.results: dict[str, dict] = {}

    def want(self) -> dict:
        """What the arm must build: the declaration's placement and engine settings, its resolved trainer settings."""
        launch = self.launch
        cfg = self.ev.config() or {}
        mc = "trainer.policy.megatron_config"
        tk = f"{mc}.transformer_config_kwargs"
        return dict(trainer=launch["trainer"], ranks=trainer_ranks(launch),
                    sequence_parallel=bool(dig(cfg, f"{tk}.sequence_parallel", False)),
                    recompute=bool(dig(cfg, "trainer.gradient_checkpointing", False)),
                    mlp_chunks=dig(cfg, f"{tk}.mlp_chunks_for_training", 1) or 1,
                    native_gaf=dig(cfg, f"{tk}.gradient_accumulation_fusion", None),
                    remove_microbatch_padding=bool(dig(cfg, "trainer.remove_microbatch_padding", False)),
                    indexer_frozen=True if not self.native else bool(dig(cfg, f"{mc}.freeze_dsa_indexer", False)),
                    lr=dig(cfg, "trainer.policy.optimizer_config.lr"),
                    max_grad_norm=dig(cfg, "trainer.policy.optimizer_config.max_grad_norm"),
                    engine=launch["engine"], manifest=launch.get("checkpoint_manifest"))

    def record(self, cid, ok, observed, expected, note=""):
        if ok is None:
            status, note = "FAIL", note or "no evidence"
        else:
            status = "PASS" if ok else "FAIL"
        self.results[cid] = dict(id=cid, status=status, observed=observed, expected=expected, note=note)
        self.log(f"GATE {status:7s} {cid}: observed {short(observed)}; expected {short(expected)}"
                 + (f" [{note}]" if note else ""))
        return status

    def stage_config(self):
        cfg = self.ev.config()
        if cfg is None:
            return self.record("config.resolved", None, None, "RUN/resolved-config.json")
        expected_overrides = self.launch.get("overrides", [])
        wrong, checked = [], 0
        for item in expected_overrides:
            deleted = item.startswith("~")
            key, _, value = item.lstrip("~+").partition("=")
            if PATH_KEYS.fullmatch(key):
                continue
            want = None if deleted else parse_value(value)
            got = dig(cfg, key, KeyError)
            checked += 1
            if deleted:
                if got is not KeyError and got is not None:
                    wrong.append((key, got, "<absent>"))
            elif got is KeyError or not same(got, want):
                wrong.append((key, None if got is KeyError else got, want))
        self.record("config.overrides", not wrong, {k: g for k, g, _ in wrong} or f"{checked} overrides as launched",
                    {k: w for k, _, w in wrong} or "every launch override")
        env = dig(cfg, "trainer.extra_runtime_env_vars", {}) or {}
        self.check_env("config.worker_env", env)
        self.check_checkpoint(cfg)

    def check_checkpoint(self, cfg):
        """The pinned checkpoint manifest, and every model path is the checkpoint inputs.json records."""
        path = self.ev.run / "inputs.json"
        prov = json.loads(path.read_text()) if path.is_file() else {}
        got = dig(prov, "checkpoint.manifest_sha256", None)
        want = self.want()["manifest"]
        if want is None and not self.launch.get("final"):
            self.record("checkpoint.manifest", True, got, "none pinned", note="a non-final launch without a manifest")
        else:
            self.record("checkpoint.manifest", got is not None and got == want
                        and got == self.launch.get("checkpoint_manifest"), got, f"{want} (as launched)")
        where = dig(prov, "model", None)
        paths = {k: dig(cfg, k, None) for k in ("trainer.policy.model.path", "trainer.ref.model.path",
                                                "generator.inference_engine.model_path")}
        paths = {k: v for k, v in paths.items() if v is not None}
        real = {k: os.path.realpath(v) for k, v in paths.items()}
        self.record("checkpoint.path", bool(where) and bool(real) and all(v == os.path.realpath(where)
                                                                          for v in real.values()),
                    real, f"every model path = {where} (inputs.json)")

    def check_env(self, cid, env, *, trainer=True):
        problems = []
        if env is None:
            return self.record(cid, None, None, "an environment")
        fq = env.get(spec.FAKE_QUANT_ENV, "")
        if trainer:
            want_fq = spec.FAKE_QUANT_VALUE if self.arm == "native-fq" else ""
            if fq != want_fq:
                problems.append(f"{spec.FAKE_QUANT_ENV}={fq!r} (want {want_fq!r})")
        elif self.arm != "native-fq" and fq:
            problems.append(f"{spec.FAKE_QUANT_ENV}={fq!r}")
        plugins = env.get("VLLM_PLUGINS")
        if self.native:
            iso = sorted(k for k in env if k.startswith("ISOEXEC_"))
            if iso:
                problems.append(f"IsoExec variables {iso[:6]}")
            if plugins is not None and "isoexec" in plugins:
                problems.append(f"VLLM_PLUGINS={plugins}")
            if env.get("VLLM_ISOEXEC_REGISTERED", "0") not in ("0", ""):
                problems.append("VLLM_ISOEXEC_REGISTERED set")
        return self.record(cid, not problems, problems or "clean", f"the {self.arm} environment")

    def stage_engine(self):
        cores, workers = self.ev.kind("engine_kv_ready"), self.ev.workers()
        n_eng, tp = engine_count(self.launch)
        pids = sorted({(c.get("host"), c.get("pid")) for c in cores})
        self.record("engine.count", len(pids) == n_eng, f"{len(pids)} engine cores (pids {pids})", n_eng)
        if not cores:
            return
        for i, core in enumerate(sorted(cores, key=lambda c: (str(c.get("host")), c.get("pid")))):
            self.engine_settings(f"engine{i}", core, tp)
        self.check_env("engine.core_env", cores[-1].get("environment"), trainer=False)
        self.check_modules("engine.core_modules", cores, engine=True)
        uuids = [dig(w, "grid.cuda_uuid") for w in workers]
        ranks = sorted(w.get("rank") for w in workers)
        want_ranks = sorted(list(range(tp)) * n_eng)
        self.record("engine.workers", ranks == want_ranks and len(set(uuids)) == n_eng * tp and None not in uuids,
                    dict(ranks=ranks, distinct_cards=len(set(uuids))), dict(ranks=want_ranks, distinct_cards=n_eng * tp))
        if workers:
            root = self.launch["isoexec_root"]
            files = {(w.get("host"), w.get("pid")): w.get("model_file") for w in workers}
            classes = sorted({w.get("model_cls") for w in workers})
            if self.native:
                ok = all(f and not under(f, root) and "/vllm/" in f for f in files.values())
                self.record("engine.model", ok, dict(classes=classes, files=sorted(set(files.values()))),
                            "vLLM's own V4.1 model from the venv")
            else:
                ok = all(under(f, root) for f in files.values())
                self.record("engine.model", ok, dict(classes=classes, files=sorted(set(files.values()))),
                            f"IsoExec's engine model from {root}")
            self.check_env("engine.worker_env", workers[0].get("environment"), trainer=False)
            self.check_modules("engine.worker_modules", workers, engine=True)

    def engine_settings(self, name, core, tp):
        vc = core["vllm_config"]
        e = self.want()["engine"]
        want = {
            "parallel_config.tensor_parallel_size": tp, "parallel_config.pipeline_parallel_size": 1,
            "parallel_config.data_parallel_size": 1, "parallel_config.enable_expert_parallel": True,
            "model_config.max_model_len": e["max_model_len"], "scheduler_config.max_num_seqs": e["max_num_seqs"],
            "scheduler_config.max_num_batched_tokens": e["max_num_batched_tokens"],
            "cache_config.enable_prefix_caching": True, "cache_config.kv_cache_memory_bytes": e["kv_cache_memory_bytes"],
            "cache_config.gpu_memory_utilization": float(e["gpu_memory_utilization"]),
            "compilation_config.cudagraph_mode": e["cudagraph_mode"],
            "compilation_config.max_cudagraph_capture_size": e["max_cudagraph_capture_size"],
        }
        got = {k: dig(vc, k, "<absent>") for k in want}
        chunked = first(vc, "scheduler_config.enable_chunked_prefill", "scheduler_config.chunked_prefill_enabled")
        got["scheduler_config.enable_chunked_prefill"], want["scheduler_config.enable_chunked_prefill"] = chunked, True
        bad = {k: got[k] for k in want if not same(got[k], want[k])}
        self.record(f"{name}.settings", not bad, bad or f"{len(want)} settings as specified (pid {core.get('pid')})",
                    {k: want[k] for k in bad} or "the declaration's engine settings")

    def stage_sleep(self):
        sleeps = self.ev.sleeps()
        n_eng, tp = engine_count(self.launch)
        n = n_eng * tp
        levels = {}
        for s in sleeps:
            levels.setdefault(f"{s.get('host')}:{s.get('pid')}", set()).add(s.get("level"))
        slept = sorted(p for p, lv in levels.items() if 2 in lv)
        self.record("engine.sleep_level2", len(slept) == n if sleeps else None,
                    {str(p): sorted(lv, key=str) for p, lv in levels.items()}, f"level 2 in all {n} engine workers")

    def check_modules(self, cid, events, *, engine=False):
        root, sky = self.launch["isoexec_root"], self.launch["skyrl_src"]
        venv = os.path.dirname(os.path.dirname(os.path.realpath(self.launch["python"])))
        venv_site = self.launch.get("venv_site") or venv
        problems = []
        for e in events:
            key = dig(e, "modules.key", {}) or {}
            iso = key.get("isoexec")
            if self.native and (iso or dig(e, "modules.isoexec_count", 0)):
                problems.append(f"pid {e.get('pid')}: isoexec loaded ({iso}, {dig(e, 'modules.isoexec_count')} modules)")
            if not self.native and iso and not under(iso, root):
                problems.append(f"pid {e.get('pid')}: isoexec from {iso}, not {root}")
            if not self.native and not iso:
                problems.append(f"pid {e.get('pid')}: isoexec not loaded")
            sk = key.get("skyrl")
            if (sk or not engine) and not under(sk, sky):
                problems.append(f"pid {e.get('pid')}: skyrl from {sk}, not {sky}")
            for name in ("vllm", "megatron.core", "torch", "transformer_engine"):
                p = key.get(name)
                if p and not under(p, venv_site):
                    problems.append(f"pid {e.get('pid')}: {name} from {p}")
            exe = e.get("executable")
            if exe and os.path.realpath(exe) != os.path.realpath(self.launch["python"]):
                problems.append(f"pid {e.get('pid')}: python {exe}")
        return self.record(cid, not problems if events else None, problems or f"{len(events)} processes",
                           "pinned checkouts and the venv")

    def stage_trainer(self):
        ev = self.ev.policy()
        ranks = sorted(e.get("grid", {}).get("rank") for e in ev)
        w = self.want()
        n = w["ranks"]
        self.record("trainer.ranks", ranks == list(range(n)), ranks, list(range(n)))
        if not ev:
            return
        t = w["trainer"]
        grid_want = dict(tensor_model_parallel=t["tp"], pipeline_model_parallel=t.get("pp", 1),
                         context_parallel=t.get("cp", 1), expert_model_parallel=t["ep"],
                         expert_tensor_parallel=t.get("etp", 1), data_parallel=t["dp"])
        bad = {}
        for e in ev:
            for name, size in grid_want.items():
                got = dig(e, f"grid.{name}.size")
                if got != size:
                    bad[f"rank{dig(e, 'grid.rank')}.{name}"] = got
        self.record("trainer.grid", not bad, bad or f"{grid_want} on every rank", grid_want)
        all_tcs = [tc for e in ev for tc in tcs(e)]
        if not all_tcs:
            self.record("trainer.transformer_config", None, None, "a built TransformerConfig")
            return

        def every(field, want, cid, note=""):
            vals = sorted({json.dumps(tc.get(field, "<absent>"), default=str) for tc in all_tcs})
            ok = all(same(tc.get(field, "<absent>"), want) for tc in all_tcs)
            return self.record(cid, ok, [json.loads(v) for v in vals], want, note)

        every("sequence_parallel", w["sequence_parallel"], "trainer.sequence_parallel")
        fields = ("recompute_granularity", "recompute_method", "recompute_num_layers")
        rec = sorted({json.dumps({f: tc.get(f) for f in fields}) for tc in all_tcs})
        gc = {dig(e, "skyrl_cfg.gradient_checkpointing") for e in ev}
        scans = {dig(e, "grid.rank"): e.get("recompute") for e in ev}
        active = {r: s["active"] for r, s in scans.items() if isinstance(s, dict) and s.get("active")}
        complete = all(isinstance(s, dict) and s.get("modules_scanned", 0) > 0 for s in scans.values())
        observed = dict(ranks=len(scans), modules_scanned={r: (s or {}).get("modules_scanned") for r, s in scans.items()},
                        active=active)
        if not w["recompute"]:
            self.record("trainer.no_recompute_config",
                        all(tc.get(f) is None for tc in all_tcs for f in fields) and gc == {False},
                        dict(built=[json.loads(r) for r in rec], gradient_checkpointing=sorted(gc, key=str)),
                        dict(built={f: None for f in fields}, gradient_checkpointing=[False]))
            self.record("trainer.no_recompute_built", complete and not active and len(scans) >= n, observed,
                        f"no module of the built model on {n} ranks turns activation recompute on")
        else:
            self.record("trainer.recompute_config",
                        all(tc.get("recompute_granularity") is not None for tc in all_tcs) and gc == {True},
                        dict(built=[json.loads(r) for r in rec], gradient_checkpointing=sorted(gc, key=str)),
                        dict(built="a recompute granularity", gradient_checkpointing=[True]))
            self.record("trainer.recompute_built", complete and len(active) == len(scans) >= n, observed,
                        f"activation recompute on in the built model of all {n} ranks")
        every("mlp_chunks_for_training", w["mlp_chunks"], "trainer.mlp_chunks_for_training")
        sw = [e.get("switches", {}) for e in ev]
        gaf = sorted({json.dumps(tc.get("gradient_accumulation_fusion")) for tc in all_tcs})
        if self.native:
            # megatron-core's linears refuse to build with the flag on but no kernel, so the built flag is honoured.
            kernel = {s.get("mcore_grad_accum_fusion_available") for s in sw}
            want_gaf = w["native_gaf"]
            ok = want_gaf is None or all(tc.get("gradient_accumulation_fusion") is want_gaf for tc in all_tcs)
            obs = dict(built=[json.loads(g) for g in gaf], mcore_kernel=sorted(kernel, key=str))
        else:
            # IsoExec refuses megatron-core's flag; its own wgrad fusion (ISOEXEC_WGRAD_FUSION) must resolve on.
            kernel = {s.get("isoexec_wgrad_fusion_enabled") for s in sw}
            asked = {dig(e, "skyrl_cfg.policy.megatron_config.transformer_config_kwargs.gradient_accumulation_fusion")
                     for e in ev}
            ok = kernel == {True} and asked == {False}
            obs = dict(megatron_kwarg=sorted(asked, key=str), isoexec_wgrad_fusion=sorted(kernel, key=str),
                       built_megatron_flag=[json.loads(g) for g in gaf])
        self.record("trainer.gradient_accumulation_fusion", ok, obs,
                    f"native: megatron-core's fusion built as resolved ({w['native_gaf']}); isoexec: IsoExec's own "
                    f"resolved on (megatron-core's kwarg off)")
        # The bias moves only with expert bias enabled and a nonzero update rate.
        bias = sorted({json.dumps([tc.get("moe_router_enable_expert_bias"), tc.get("moe_router_bias_update_rate")])
                       for tc in all_tcs})
        updates = [json.loads(b) for b in bias if json.loads(b)[0] and json.loads(b)[1] not in (0, 0.0, None)]
        self.record("trainer.router_bias_frozen", not updates,
                    dict(enable_expert_bias_and_update_rate=[json.loads(b) for b in bias]),
                    "no TransformerConfig updates the expert bias (rate 0 where it is enabled)")
        census = [e.get("params", {}) for e in ev]
        rb = sum(dig(c, "by_category.router_bias.trainable", 0) or 0 for c in census)
        self.record("trainer.router_bias_not_trained", rb == 0, f"{rb} trainable router-bias elements", 0)
        idx_total = sum(dig(c, "by_category.indexer.total", 0) or 0 for c in census)
        idx_train = sum(dig(c, "by_category.indexer.trainable", 0) or 0 for c in census)
        idx_buf = sum(dig(c, "buffers.indexer.numel", 0) or 0 for c in census)
        frozen = w["indexer_frozen"]
        self.record("trainer.indexer_frozen", (idx_train == 0) is frozen and (idx_total + idx_buf) > 0,
                    dict(trainable=idx_train, frozen_params=idx_total - idx_train, buffers=idx_buf),
                    f"{'0' if frozen else 'some'} trainable indexer elements (and an indexer present)")
        rmp = {dig(e, "skyrl_cfg.remove_microbatch_padding") for e in ev}
        want_rmp = w["remove_microbatch_padding"]
        self.record("trainer.remove_microbatch_padding", rmp == {want_rmp}, sorted(rmp, key=str), [want_rmp])
        ecc = {dig(e, "skyrl_cfg.policy.megatron_config.empty_cuda_cache") for e in ev}
        resolved = sorted({json.dumps(e.get("worker_resolved", {}), sort_keys=True) for e in ev})
        # Both arms empty the allocator cache after each pass so NCCL's own allocations fit (run_v41_gsm8k.py).
        self.record("trainer.empty_cuda_cache_default", ecc == {True},
                    dict(config=sorted(ecc, key=str), resolved=[json.loads(r) for r in resolved]),
                    dict(config=[True]))
        problems = []
        for e in ev:
            opts = [o for o in e.get("optimizers", []) if isinstance(o.get("config"), dict)]
            if not opts:
                problems.append(f"rank {dig(e, 'grid.rank')}: no OptimizerConfig")
            for o in opts:
                c = o["config"]
                checks = dict(optimizer="adam", lr=w["lr"], clip_grad=w["max_grad_norm"],
                              use_precision_aware_optimizer=False, bf16=True, optimizer_cpu_offload=False)
                for name in ("main_grads_dtype", "main_params_dtype", "exp_avg_dtype", "exp_avg_sq_dtype"):
                    if name in c:
                        checks[name] = "torch.float32"
                for name, want in checks.items():
                    if name in c and not same(c[name], want):
                        problems.append(f"rank {dig(e, 'grid.rank')} {o['where']}: {name}={c[name]} (want {want})")
                    elif name not in c:
                        problems.append(f"rank {dig(e, 'grid.rank')} {o['where']}: no {name}")
            for d in e.get("ddp", []):
                cfg = d.get("ddp_config") or {}
                if cfg.get("grad_reduce_in_fp32") is not True:
                    problems.append(f"rank {dig(e, 'grid.rank')} chunk {d['chunk']}: grad_reduce_in_fp32="
                                    f"{cfg.get('grad_reduce_in_fp32')}")
            if not e.get("ddp"):
                problems.append(f"rank {dig(e, 'grid.rank')}: no DDP chunk")
        self.record("trainer.optimizer", not problems, problems or f"Adam lr {w['lr']} FP32 states, "
                    "disk offload, FP32 grad reduce", "Adam with FP32 states on disk, FP32 grad reduce")
        fq = {json.dumps(dig(s, "skyrl_dsv41_fake_quant.ENABLED")) for s in sw}
        want = [True] if self.arm == "native-fq" else [False]
        got = sorted(json.loads(v) if v != "null" else False for v in fq)
        self.record("trainer.fake_quant", got == want if self.native else True not in got, got,
                    want if self.native else "not True")
        cls = {e.get("worker_cls", "") for e in ev}
        ok = all(c.startswith("skyrl.") for c in cls) if self.native else all(c.startswith("isoexec.") for c in cls)
        self.record("trainer.worker_class", ok, sorted(cls), "SkyRL's worker" if self.native else "IsoExec's worker")
        self.check_env("trainer.env", ev[0].get("environment"))
        self.check_modules("trainer.modules", ev)
        flags = {}
        for e in ev[:1]:
            for entry in e.get("transformer_configs", []):
                where = entry["where"][0]
                flags[where] = {k: v for k, v in sorted(entry["fields"].items()) if FLAG_FIELD.search(k)}
        self.flags = flags
        for where, fields in flags.items():
            self.log(f"GATE FLAGS {where} ({len(fields)} fields)")
            for k, v in fields.items():
                self.log(f"    {k} = {v}")

    def stage_runtime(self):
        ev = self.ev.runtime()
        w = self.want()
        n = w["ranks"]
        if not ev:
            return self.record("runtime.first_forward_backward", None, None, f"the first forward_backward on {n} ranks")
        rc = {dig(e, "grid.rank"): dig(e, "counters.recompute", {}) for e in ev}
        if not w["recompute"]:
            self.record("runtime.no_recompute_calls", all(not any(v.values()) for v in rc.values()) and len(rc) == n,
                        rc, f"no recompute call on any of {n} ranks")
        else:      # asserted by trainer.recompute_built; counts only recorded
            self.record("runtime.recompute_calls", len(rc) == n, rc, f"the counters of {n} ranks",
                        note="recompute expected (gradient_checkpointing=true); counts recorded")
        ps = {dig(e, "grid.rank"): dig(e, "counters.packed_seq_params", {}) for e in ev}
        if w["remove_microbatch_padding"]:
            ok = len(ps) == n and all(v.get("thd", 0) > 0 and set(v) == {"thd"} for v in ps.values())
            self.record("runtime.thd", ok, ps, "packed THD microbatches only")
        else:
            self.record("runtime.padded", len(ps) == n and all(not v.get("thd") for v in ps.values()), ps,
                        "padded microbatches (remove_microbatch_padding=false), no THD")
        if self.arm == "isoexec":
            # "tree": the symmetric-memory reducer; "all_gather:<reason>": the NCCL fallback.
            tp = {dig(e, "grid.rank"): dig(e, "transports.tp_reducer") for e in ev}
            ok = len(tp) == n and all(v and set(v.values()) == {"tree"} for v in tp.values())
            self.record("runtime.tp_reducer_tree", ok, tp,
                        f"the trainer's V4.1 TP reducer receipt is \"tree\" for every group on all {n} ranks")

    def proc_checks(self):
        remote = self.ev.remote()
        here = __import__("socket").gethostname()
        local = {f"{here}:{p['pid']}": dict(p, host=here) for p in self.ev.procs.values()}
        procs = list({**remote, **local}.values())
        if not procs:
            return self.record("procs.tree", None, None, "the arm's live processes")
        nodes = int(self.launch["nodes"])
        hosts = sorted({p["host"] for p in procs})
        self.record("procs.nodes", len(hosts) >= nodes, hosts, f"the arm's processes read on all {nodes} nodes")
        py = os.path.realpath(self.launch["python"])
        pythons = [p for p in procs if p["exe"] and os.path.basename(p["exe"]).startswith("python")]
        wrong = sorted({p["exe"] for p in pythons if p["exe"] != py})
        self.record("procs.python", not wrong, wrong or f"{len(pythons)} python processes on {py}", py)
        problems = []
        for p in procs:
            p = dict(p, pid=f"{p['host']}:{p['pid']}")
            env = p.get("env") or {}
            fq = env.get(spec.FAKE_QUANT_ENV, "")
            if self.arm != "native-fq" and fq:
                problems.append(f"pid {p['pid']} {p['cmd'][:60]}: {spec.FAKE_QUANT_ENV}={fq}")
            if self.native:
                iso = [k for k in env if k.startswith("ISOEXEC_")]
                if iso:
                    problems.append(f"pid {p['pid']} {p['cmd'][:60]}: {iso[:4]}")
                if "isoexec" in env.get("VLLM_PLUGINS", ""):
                    problems.append(f"pid {p['pid']}: VLLM_PLUGINS={env['VLLM_PLUGINS']}")
                libs = sorted(m for m in p["maps"] if "isoexec" in os.path.basename(m).lower()
                              or under(m, self.launch["isoexec_root"]))
                if libs:
                    problems.append(f"pid {p['pid']} {p['cmd'][:60]}: maps {libs[:3]}")
        self.record("procs.environment_and_maps", not problems, problems or f"{len(procs)} processes clean",
                    f"no IsoExec library or variable{' or fake quant' if self.arm != 'native-fq' else ''} in any "
                    f"{self.arm} process" if self.native else "no fake quant in any IsoExec process")

    def probe_errors(self):
        errs = self.ev.kind("probe_error")
        if errs:
            self.record("probe.errors", False, [f"{e.get('event')}: {e.get('error')}" for e in errs[:5]], "none")


def short(v, n=400):
    text = json.dumps(v, default=str) if not isinstance(v, str) else v
    return text if len(text) <= n else text[:n] + "..."


STAGE_READY = {
    "config": lambda ev: ev.config() is not None,
    "engine": lambda ev: len({(c.get("host"), c.get("pid")) for c in ev.kind("engine_kv_ready")})
    >= engine_count(ev.launch)[0] and len(ev.workers()) >= engine_count(ev.launch)[0] * engine_count(ev.launch)[1],
    "sleep": lambda ev: len({(s.get("host"), s.get("pid")) for s in ev.sleeps()})
    >= engine_count(ev.launch)[0] * engine_count(ev.launch)[1],
    "trainer": lambda ev: len(ev.policy()) >= trainer_ranks(ev.launch),
    "runtime": lambda ev: len(ev.runtime()) >= trainer_ranks(ev.launch),
}


def load_launch(run: Path) -> dict:
    launch = json.loads((run / "launch.json").read_text())
    if launch.get("arm") not in spec.ARMS:
        raise SystemExit(f"unknown arm {launch.get('arm')!r} in {run / 'launch.json'}")
    return launch


def write(run: Path, gate: Gate, verdict: str, extra: dict):
    out = dict(arm=gate.arm, verdict=verdict, final=bool(gate.launch.get("final")),
               checks=list(gate.results.values()), flags=getattr(gate, "flags", {}), **extra)
    tmp = run / ".gate.json.tmp"
    tmp.write_text(json.dumps(out, indent=1, default=str) + "\n")
    tmp.replace(run / "gate.json")


def summary(gate: Gate):
    counts = {}
    for r in gate.results.values():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return counts


def live(a) -> int:
    run = Path(a.run)
    launch = load_launch(run)
    log_file = open(run / "gate.log", "a")

    def log(line):
        stamp = time.strftime("%H:%M:%S")
        print(f"{stamp} {line}", flush=True)
        log_file.write(f"{stamp} {line}\n")
        log_file.flush()

    ev = Evidence(run, launch)
    gate = Gate(ev, launch, log)
    run_id = launch.get("run_id", "")
    deadlines = dict(DEADLINES, **json.loads(a.deadlines or "{}"))
    stage_start = time.time()
    done_stages = []
    verdict = None
    while verdict is None:
        stage = next((s for s in STAGES if s not in done_stages), None)
        if stage is None:
            break
        ev.refresh()
        try:
            ev.scan(a.pid, run_id)
        except Exception as exc:  # noqa: BLE001
            log(f"GATE process scan error {exc!r}")
        gate.probe_errors()
        alive = os.path.exists(f"/proc/{a.pid}")
        if STAGE_READY[stage](ev):
            log(f"GATE stage {stage}: evidence complete after {time.time() - stage_start:.0f} s")
            getattr(gate, f"stage_{stage}")()
            done_stages.append(stage)
            stage_start = time.time()
        elif not alive:
            ev.refresh()
            if STAGE_READY[stage](ev):
                continue
            gate.record(f"stage.{stage}", None, f"the arm exited before its {stage} evidence", stage)
        elif time.time() - stage_start > deadlines[stage]:
            gate.record(f"stage.{stage}", False, f"no {stage} evidence after {deadlines[stage]} s", stage)
        else:
            time.sleep(a.poll)
        if any(r["status"] == "FAIL" for r in gate.results.values()):
            verdict = "FAIL"
        write(run, gate, verdict or "RUNNING", dict(stages_done=done_stages))
    if verdict is None:
        gate.proc_checks()
        verdict = "FAIL" if any(r["status"] == "FAIL" for r in gate.results.values()) else "PASS"
    killed = []
    if verdict == "FAIL" and os.path.exists(f"/proc/{a.pid}"):
        killed = kill_tree(a.pid, run_id, log)
    write(run, gate, verdict, dict(stages_done=done_stages, killed=killed,
                                   processes=[dict(pid=p["pid"], exe=p["exe"], cmd=p["cmd"]) for p in ev.procs.values()]))
    counts = summary(gate)
    log(f"GATE VERDICT {verdict} {counts}" + (f"; killed {len(killed)} processes" if killed else ""))
    return 0 if verdict == "PASS" else 1


def replay(a) -> int:
    run = Path(a.run)
    launch = load_launch(run)
    lines = []
    ev = Evidence(run, launch)
    gate = Gate(ev, launch, lambda line: lines.append(line) or print(line, flush=True))
    ev.refresh()
    for stage in STAGES:
        if STAGE_READY[stage](ev):
            getattr(gate, f"stage_{stage}")()
        else:
            gate.record(f"stage.{stage}", None, f"no {stage} evidence in {run}", stage)
            if stage == "config":
                continue
    gate.probe_errors()
    gate.record("procs.tree", None, "a finished run: no live process to read", "the arm's live processes")
    verdict = "FAIL" if any(r["status"] == "FAIL" for r in gate.results.values()) else "PASS"
    out = Path(a.output) if a.output else run / "gate-replay.json"
    tmp = dict(arm=gate.arm, verdict=verdict, replayed=str(run), checks=list(gate.results.values()),
               flags=getattr(gate, "flags", {}))
    out.write_text(json.dumps(tmp, indent=1, default=str) + "\n")
    print(f"GATE VERDICT {verdict} {summary(gate)} (replay of {run}; {out})")
    return 0 if verdict == "PASS" else 1


ANSI = re.compile(r"\x1b\[[0-9;]*m")
AUDIT = re.compile(r"Rollout audit step (\d+): (\d+) of (\d+) differ; mean=(\S+) max=(\S+)")


def accept(a) -> int:
    run = Path(a.run)
    launch = load_launch(run)
    arm = launch["arm"]
    results = []

    findings = []

    def rec(cid, ok, observed, expected):
        status = "PASS" if ok else "FAIL"
        results.append(dict(id=cid, status=status, observed=observed, expected=expected))
        print(f"ACCEPT {status:4s} {cid}: observed {short(observed)}; expected {short(expected)}")

    def finding(cid, observed, why):
        """A fact worth fixing that does not decide the verdict."""
        findings.append(dict(id=cid, observed=observed, why=why))
        print(f"ACCEPT NOTE {cid}: observed {short(observed)}; {why}")

    # skyrl.log plus logs/*.log, where the Ray workers' (engines') output lands
    log = "\n".join(ANSI.sub("", p.read_text(errors="replace")) for p in
                    [run / "skyrl.log", *sorted((run / "logs").glob("*.log"))] if p.is_file())
    steps = [json.loads(l) for l in (run / "steps.jsonl").read_text().splitlines() if l.strip()] \
        if (run / "steps.jsonl").is_file() else []
    rc = (run / "rc.txt").read_text().strip() if (run / "rc.txt").is_file() else None
    rec("run.exit", rc == "0", rc, "0")
    rec("run.steps", len(steps) == launch["steps"], len(steps), launch["steps"])
    dumps = run / "rollouts"
    dumped = sorted(int(p.name[5:8]) for p in dumps.glob("step_*.jsonl.gz")) if dumps.is_dir() else []
    notes = [json.loads(x) for x in (dumps / "timing.jsonl").read_text().splitlines() if x.strip()] \
        if (dumps / "timing.jsonl").is_file() else []
    errors = [n["error"] for n in notes if "error" in n]
    rec("run.rollouts_every_step", dumped == list(range(1, len(steps) + 1)) and not errors,
        dict(dumped=dumped, errors=errors[:3]), f"RUN/rollouts/step_<N>.npz + .jsonl.gz for steps 1..{len(steps)}, no error")
    gate = json.loads((run / "gate.json").read_text()) if (run / "gate.json").is_file() else {}
    rec("run.gate", gate.get("verdict") == "PASS", gate.get("verdict"), "PASS")
    audit = [m.groups() for m in AUDIT.finditer((run / "coordinator.log").read_text(errors="replace"))] \
        if (run / "coordinator.log").is_file() else []
    # Every engine worker finished the same number (>= steps) of weight updates, and every engine served tokens.
    n_eng, tp = engine_count(launch)
    n_workers = n_eng * tp
    ev = Evidence(run, launch)
    ev.refresh()
    syncs = {}
    for e in ev.kind("engine_weight_sync"):
        key = f"pid {e.get('pid')} rank {e.get('rank')} {str(e.get('cuda_uuid'))[-8:]}"
        syncs[key] = max(syncs.get(key, 0), int(dig(e, "counts.finish_weight_update", 0) or 0))
    steps_run = len(steps)
    rec("engines.weight_sync_every_worker", len(syncs) == n_workers and len(set(syncs.values())) == 1
        and min(syncs.values() or [0]) >= steps_run, syncs or "no weight-sync record",
        f"{n_workers} engine workers, the same count each, >= {steps_run}")
    served = {}
    for path in sorted((run / "vllm-steps").glob("engine*.jsonl")) if (run / "vllm-steps").is_dir() else []:
        out = 0
        for line in path.read_text().splitlines():
            try:
                out += int(json.loads(line).get("out_tokens", 0) or 0)
            except ValueError:
                pass
        served[path.name] = out
    rec("engines.every_engine_served", len([v for v in served.values() if v > 0]) >= n_eng, served or "no step records",
        f"{n_eng} engines with output tokens")
    if arm == "isoexec":
        differing = sum(int(g[1]) for g in audit)
        rec("isoexec.zero_differing_tokens", audit and differing == 0, f"{differing} of "
            f"{sum(int(g[2]) for g in audit)} over {len(audit)} audited steps", "0 differing")
        # Matched anywhere in the text: two processes may share a line.
        verdicts, bad = {}, {}
        for kind, pattern, good in TRANSPORT_VERDICTS:
            for m in re.finditer(pattern, log):
                form = m.group("form")
                seen = verdicts.setdefault(kind, {})
                seen[form] = seen.get(form, 0) + 1
                if not re.fullmatch(good, form):
                    off = bad.setdefault(kind, {})
                    off[form] = off.get(form, 0) + 1
        rec("isoexec.transport_verdicts", "tp_reducer" in verdicts and not bad,
            dict(verdicts=verdicts, not_symmetric=bad),
            "every TP reducer verdict the symmetric-memory tree, every EP exchange MegaMoE symmetric memory, every "
            "pik P2P peer verdict ADMITTED, every pik TRANSPORT RESOLVED p2p with 0 NCCL calls and 0 fallbacks")
        receipts = sorted((run / "receipts").glob("trainer-ep-grad-sum-rank*.json")) \
            if (run / "receipts").is_dir() else []
        # ep_step_sum's per-rank receipt: {"ep_grad_sum": "per_step" | ..., "sums_per_step": N, ...}
        modes = sorted({str(json.loads(p.read_text()).get("ep_grad_sum")) for p in receipts})
        rec("isoexec.ep_sum_receipts", len(receipts) >= trainer_ranks(launch) and modes == ["per_step"],
            dict(receipts=len(receipts), modes=modes), f"{trainer_ranks(launch)} ranks, per_step")
        # Every prebuilt store entry but jit_warm's signature log (dg-shapes.jsonl) unchanged, and no seal line.
        def entries(p):
            return dict(l.split("\t", 1) for l in p.read_text().splitlines() if "\t" in l) if p.is_file() else None
        before, after = entries(run / "prebuilt-before.tsv"), entries(run / "prebuilt-after.tsv")
        log_name = "dg-shapes.jsonl"
        shapes = (before or {}).get(log_name), (after or {}).get(log_name)
        compiled_same = before is not None and after is not None and \
            {k: v for k, v in before.items() if k != log_name} == {k: v for k, v in after.items() if k != log_name}
        compiles = [l.strip()[:200] for l in log.splitlines() if re.search(r"post-seal|sealed.*compil|JIT seal", l)]
        rec("isoexec.no_post_seal_compiles", compiled_same and not compiles,
            dict(compiled_artifacts_unchanged=compiled_same, lines=compiles[:3]),
            f"every prebuilt store entry but {log_name} unchanged, no seal line")
        if shapes[0] != shapes[1]:
            envs = {}
            for p in sorted((run / "probe").glob("*.json")) if (run / "probe").is_dir() else []:
                e = json.loads(p.read_text())
                env = e.get("environment") or {}
                side = "trainer" if e.get("kind", "").startswith("train") else "engine"
                key = (side, env.get("ISOEXEC_PREBUILT_ONLY", "absent"), env.get("ISOEXEC_DG_JIT_SEAL", "absent"))
                envs.setdefault(key, set()).add(e.get("pid"))
            if any(seal != "absent" for _, _, seal in envs):     # an unsealed run records by design
                finding("isoexec.signature_log_appended",
                        dict(dg_shapes_bytes=dict(before=shapes[0], after=shapes[1]),
                             processes={f"{side} PREBUILT_ONLY={only} DG_JIT_SEAL={seal}": len(pids)
                                        for (side, only, seal), pids in sorted(envs.items())}),
                        "a sealed run should not record: jit_warm records whenever ISOEXEC_PREBUILT_ONLY is not 1, "
                        "and run_v41_flash.sh --rehearsal sets only ISOEXEC_DG_JIT_SEAL")
    else:
        reload_patch = "Installed DeepSeek-V4/V4.1 weight-sync reload patch" in log
        rec("native.reload_patch_active", reload_patch, reload_patch, True)
        iso = [l.strip()[:200] for l in log.splitlines() if "isoexec" in l.lower()
               and "VLLM_ISOEXEC_REGISTERED" not in l and "/isoexec-runtime" not in l.lower()
               and "isoexec_root" not in l
               and not re.search(r"\bisoexec: null\s*$", l)]          # SkyRL's config dump of the unset section
        rec("native.no_isoexec_line", not iso, iso[:5] or "none", "no IsoExec log line")
        tuned = "Running FlashInfer autotune with" in log or "[Autotuner]: Saved" in log
        cached = "Using FlashInfer autotune cache file" in log
        rec("native.autotune_cache_warm", cached and not tuned, dict(cache_used=cached, autotuned=tuned),
            "cache used, no autotune run")
        if audit:
            rec("native.audited", True, f"{len(audit)} audited steps", "audit lines present")
    out = dict(arm=arm, verdict="PASS" if all(r["status"] == "PASS" for r in results) else "FAIL", checks=results,
               findings=findings)
    (Path(a.output) if getattr(a, "output", None) else run / "acceptance.json").write_text(
        json.dumps(out, indent=1, default=str) + "\n")
    print(f"ACCEPT VERDICT {out['verdict']}")
    return 0 if out["verdict"] == "PASS" else 1


# (kind, verdict-line pattern with a "form" group, fast-path forms)
_GROUP = r"for group \([0-9, ]*\)"
TRANSPORT_VERDICTS = [
    ("tp_reducer", rf"\[ISOEXEC-V41\] TP reducer {_GROUP}: (?P<form>symmetric-memory tree|NCCL all-gather form)",
     r"symmetric-memory tree"),
    ("ep_exchange", rf"\[ISOEXEC-V41\] EP exchange {_GROUP}: (?P<form>(low-bit )?(MegaMoE symmetric memory|"
     r"fixed-order NCCL exchange))", r"(low-bit )?MegaMoE symmetric memory"),
    ("pik_peers", rf"\[ISOEXEC-PIK\] P2P peers {_GROUP}: (?P<form>[A-Z]+)", r"ADMITTED"),
    ("pik_resolved", r"\[ISOEXEC-[A-Z]+\] pik tree all-reduce TRANSPORT RESOLVED: (?P<form>\S+ via \S+ "
     r"\(p2p=\d+ nccl=\d+ fallbacks=\d+\))", r"p2p via \S+ \(p2p=\d+ nccl=0 fallbacks=0\)"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("live")
    lv.add_argument("--run", required=True)
    lv.add_argument("--pid", type=int, required=True)
    lv.add_argument("--poll", type=float, default=5.0)
    lv.add_argument("--deadlines", help='JSON overrides of the per-stage deadlines in seconds, e.g. {"engine": 600}')
    rp = sub.add_parser("replay")
    rp.add_argument("--run", required=True)
    rp.add_argument("--output")
    ac = sub.add_parser("accept")
    ac.add_argument("--run", required=True)
    ac.add_argument("--output", help="where to write the verdict (default RUN/acceptance.json)")
    a = ap.parse_args()
    return dict(live=live, replay=replay, accept=accept)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
