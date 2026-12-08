#!/usr/bin/env python3
"""Cross-arm diff of the values the three arms resolved, every difference classified.

    config_diff.py RUN_ROOT [--arms native-bf16,isoexec,native-fq] [--output-dir DIR] [--final]
        RUN_ROOT/<arm>/ for each arm: resolved-config.json, probe/*.json, launch.json, provenance.json
    config_diff.py RUN_ROOT --arms native,isoexec       the multi-node comparison (examples/skyrl/run_v41_flash.sh):
        each arm's launch.json names it (native-bf16 or native-fq by its native precision, isoexec), its overrides
        are the settings it fixes, and its inputs.json and cluster.json stand for provenance.json
        -> DIR/config-diff.json and DIR/config-diff.md (DIR defaults to RUN_ROOT); exit 1 if any difference is
           class c (a setting the SPEC fixes, accidentally different) or d (unexplained), or with --final any pending

Flattened per arm (rank 0 where a value is per rank): cfg.* (the driver's validated SkyRL config), wcfg.* (the trainer
worker's own config), tc.* (the provider's built TransformerConfig), ddp.*, opt.* (built DDP and optimizer configs),
params.*, switches.*, worker.* (worker class and resolved flags), engine.* (the first engine core's VllmConfig;
engine.count and engine.cores_differ, the keys on which the arm's engines differ from each other, "none" expected),
engine_worker.* (the first engine worker; engine_worker.differ likewise over all of them), env.<trainer|engine_core|engine_worker>.* (process environments),
modules.<...>.* (where packages came from), behavior.* (spec.BEHAVIOR: how the arm realizes a shared
setting whose resolved values are equal), launch.overrides (the overrides the launcher passed), prov.* (the provenance
fields every arm must share).

Every key whose value differs between two arms gets a class per pair, in this order: volatile (run names, paths,
pids: listed, not counted), pending (a relaxation of a setting a dev lane has not landed; only in non-final launches),
spec.SPECIFIC (a or b with its reason, or fq for native-bf16 vs native-fq), c (a setting the SPEC fixes), spec.BROAD
(a, pairs involving isoexec only), else d. native-bf16 vs native-fq may differ only by fq and volatile keys. In the
multi-node comparison a key that would be c or d is b when the comparison's report gives its written reason
(report_v41_flash_gsm8k.py CONFIG_DIFFERENCES, the differences the comparison's owners decided), matched on the
resolved configuration's key (cfg.*, wcfg.*, launch.overrides.*, and tc.<field> as its transformer_config_kwargs key).
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spec  # noqa: E402
from gate import FLAG_FIELD, Evidence, provider_tc  # noqa: E402

ENGINE_SPEC = {"parallel_config.tensor_parallel_size", "parallel_config.pipeline_parallel_size",
               "parallel_config.data_parallel_size", "parallel_config.enable_expert_parallel",
               "model_config.max_model_len", "model_config.seed", "model_config.dtype", "scheduler_config.max_num_seqs",
               "scheduler_config.max_num_batched_tokens", "scheduler_config.enable_chunked_prefill",
               "scheduler_config.chunked_prefill_enabled", "cache_config.enable_prefix_caching",
               "cache_config.kv_cache_memory_bytes", "cache_config.gpu_memory_utilization",
               "cache_config.enable_sleep_mode", "compilation_config.cudagraph_mode",
               "compilation_config.max_cudagraph_capture_size", "compilation_config.cudagraph_capture_sizes",
               "model_config.max_logprobs_count"}
TRAINER_SPEC = re.compile(r"(tc\.(tensor_model_parallel_size|pipeline_model_parallel_size|context_parallel_size"
                          r"|expert_model_parallel_size|expert_tensor_parallel_size|bf16|params_dtype|num_layers"
                          r"|num_moe_experts|moe_router_topk))|opt\.(?!cls$|inner$|where$).*|worker\.resolved\..*"
                          r"|launch\.overrides\..*|prov\..*")


ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


def flatten(value, prefix, out, depth=0):
    if isinstance(value, dict) and depth < 12:
        if not value:
            out[prefix] = {}
        for k, v in value.items():
            if k == "__class__":
                out[f"{prefix}.__class__"] = v
                continue
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out, depth + 1)
    elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value) and depth < 12:
        for i, v in enumerate(value[:64]):
            flatten(v, f"{prefix}[{i}]", out, depth + 1)
    elif isinstance(value, str):
        out[prefix] = ADDRESS.sub("", value)      # an object's repr carries its address: not a value
    else:
        out[prefix] = value


def arm_values(run: Path) -> tuple[dict, dict]:
    launch = json.loads((run / "launch.json").read_text()) if (run / "launch.json").is_file() else {}
    ev = Evidence(run, launch)
    ev.refresh()
    out = {}
    cfg = ev.config()
    if cfg is not None:
        flatten(cfg, "cfg", out)
    pol = ev.policy()
    if pol:
        e = pol[0]
        flatten(e.get("skyrl_cfg"), "wcfg", out)
        tc = provider_tc(e)
        if tc:
            flatten(tc, "tc", out)
        if e.get("ddp"):
            flatten(e["ddp"][0].get("ddp_config"), "ddp", out)
        opts = [o for o in e.get("optimizers", []) if o.get("config")]
        if opts:
            flatten(opts[0]["config"], "opt", out)
            out["opt.cls"], out["opt.inner"] = opts[0].get("cls"), opts[0].get("inner")
        flatten({k: dict(total=v["total"], trainable=v["trainable"]) for k, v in
                 e.get("params", {}).get("by_category", {}).items()}, "params", out)
        out["params.trainable"], out["params.total"] = e.get("params", {}).get("trainable"), e.get("params", {}).get("total")
        flatten(e.get("switches"), "switches", out)
        out["worker.worker_cls"] = e.get("worker_cls")
        flatten(e.get("worker_resolved"), "worker.resolved", out)
        flatten(e.get("environment"), "env.trainer", out)
        flatten(e.get("modules", {}).get("key"), "modules.trainer.key", out)
        out["modules.trainer.isoexec_count"] = e.get("modules", {}).get("isoexec_count")
    cores = sorted({c.get("pid"): c for c in ev.kind("engine_kv_ready")}.values(), key=lambda c: c.get("pid"))
    out["engine.count"] = len(cores)
    core_records = [c.get("vllm_config") for c in cores]
    worker_records = [dict(environment=w.get("environment"), **{k: w.get(k) for k in (
        "runner_cls", "model_cls", "model_file", "inner_model_cls")}) for w in ev.workers()]
    out["engine.cores_differ"] = asymmetry(core_records, "engine")
    out["engine_worker.count"] = len(ev.workers())
    out["engine_worker.differ"] = asymmetry(worker_records, "engine_worker")
    if (run / "inputs.json").is_file():     # a multi-node arm: the comparison's decided engine asymmetries
        out["engine.cores_differ"], out["engine_worker.differ"], ENGINE_JUSTIFIED[str(run)] = engine_asymmetries(
            core_records, worker_records)
    if cores:
        flatten(cores[-1].get("vllm_config"), "engine", out)
        flatten(cores[-1].get("kv_cache"), "engine.kv_cache_built", out)
        flatten(cores[-1].get("environment"), "env.engine_core", out)
        flatten(cores[-1].get("modules", {}).get("key"), "modules.engine_core.key", out)
        out["modules.engine_core.isoexec_count"] = cores[-1].get("modules", {}).get("isoexec_count")
    workers = ev.workers()
    if workers:
        w = workers[0]
        for k in ("runner_cls", "model_cls", "model_file", "inner_model_cls"):
            out[f"engine_worker.{k}"] = w.get(k)
        flatten(w.get("environment"), "env.engine_worker", out)
        flatten(w.get("modules", {}).get("key"), "modules.engine_worker.key", out)
        out["modules.engine_worker.isoexec_count"] = w.get("modules", {}).get("isoexec_count")
    for item in launch.get("overrides", []):
        key, _, value = item.lstrip("~+").partition("=")
        out[f"launch.overrides.{key}"] = "<deleted>" if item.startswith("~") else value
    prov = run / "provenance.json"
    if prov.is_file():
        p = json.loads(prov.read_text())
        from provenance import SHARED, dig
        for field in SHARED:
            out[f"prov.{field}"] = dig(p, field)
    elif (run / "inputs.json").is_file():
        out.update(flash_provenance(run))
    kind = "isoexec" if launch.get("arm") == "isoexec" else "native"
    for name, holds, text in spec.BEHAVIOR:
        if holds(out):
            out[f"behavior.{name}"] = text[kind]
    return out, launch


# The multi-node launcher's records of what every arm must share (v41_flash_run_record.py inputs and cluster).
FLASH_SHARED = ("code.isoexec.commit", "code.isoexec.dirty", "code.skyrl.commit", "code.skyrl.dirty",
                "checkpoint.manifest_sha256", "model_config_sha256", "model_index_sha256", "data_sha256",
                "deployment_sha256", "program_sha256", "launcher_sha256", "entry_sha256", "runtime.packages",
                "runtime.torch", "runtime.torch_cuda", "runtime.nccl", "runtime.cudnn", "runtime.nvcc", "runtime.driver",
                "settings")


def flash_provenance(run: Path) -> dict:
    """prov.* of a multi-node arm: its inputs record's shared fields and, per node, the cluster record's source
    trees, venv RECORD summary and checkpoint verification."""
    from provenance import dig

    inputs = json.loads((run / "inputs.json").read_text())
    out = {f"prov.{field}": dig(inputs, field) for field in FLASH_SHARED}
    out["prov.checkpoint.manifest_sha256"] = dig(inputs, "checkpoint.manifest_sha256")
    cluster = json.loads((run / "cluster.json").read_text()) if (run / "cluster.json").is_file() else {}
    for n in cluster.get("nodes", []):
        host = n.get("host")
        for module in ("isoexec", "skyrl"):
            src = dig(n, f"sources.{module}") or {}
            out[f"prov.nodes.{host}.{module}"] = [src.get("commit"), src.get("dirty")]
        out[f"prov.nodes.{host}.venv_record"] = dig(n, "venv_record.summary")
        out[f"prov.nodes.{host}.checkpoint_problems"] = len(dig(n, "checkpoint_verified.problems") or []) \
            if n.get("checkpoint_verified") is not None else None
    return out


ENGINE_JUSTIFIED: dict = {}     # arm directory -> [(per-engine key, reason)] of the decided asymmetries it shows


def engine_asymmetries(cores: list, workers: list) -> tuple[str, str, list]:
    """A multi-node arm's engine asymmetries less those report_v41_flash_gsm8k.py ENGINE_ASYMMETRIES decides, each
    only under its condition: LD_LIBRARY_PATH may differ only by INERT_LIBRARY_ENTRIES, and the KV keys only while
    the engines' num_gpu_blocks spread is at most KV_BLOCKS_SPREAD of the largest. Returns the remaining
    (engine.cores_differ, engine_worker.differ) and the [(key, reason)] it removed."""
    import copy

    report = report_module()
    reasons = dict(report.ENGINE_ASYMMETRIES)
    before = set(asymmetry(cores, "engine").split(",")) | set(asymmetry(workers, "engine_worker").split(","))
    cores, workers = copy.deepcopy(cores), copy.deepcopy(workers)
    blocks = [((c or {}).get("cache_config") or {}).get("num_gpu_blocks") for c in cores]
    if blocks and all(isinstance(b, int) and b > 0 for b in blocks) and (
            max(blocks) - min(blocks)) <= report.KV_BLOCKS_SPREAD * max(blocks):
        for c in cores:
            for k in ("num_gpu_blocks", "kv_cache_size_tokens", "kv_cache_max_concurrency"):
                c["cache_config"].pop(k, None)
    for w in workers:
        env = w.get("environment") or {}
        env.pop("NODE_IP", None)
        env.pop("_CUDA_COMPAT_STATUS", None)
        if isinstance(env.get("LD_LIBRARY_PATH"), str):
            env["LD_LIBRARY_PATH"] = ":".join(e for e in env["LD_LIBRARY_PATH"].split(":")
                                              if e not in report.INERT_LIBRARY_ENTRIES)
    left_cores, left_workers = asymmetry(cores, "engine"), asymmetry(workers, "engine_worker")
    removed = sorted(before - set(left_cores.split(",")) - set(left_workers.split(",")) - {"none"})
    assert all(k in reasons for k in removed), removed     # normalization touches only the table's keys
    return left_cores, left_workers, [(k, reasons[k]) for k in removed]


def asymmetry(records: list, prefix: str) -> str:
    """The non-volatile keys on which an arm's engines (or engine workers) differ from each other: none expected."""
    flat = []
    for r in records:
        f = {}
        flatten(r, prefix, f)
        flat.append(f)
    keys = sorted({k for f in flat for k in f if not re.fullmatch(spec.VOLATILE, k)
                   and len({json.dumps(g.get(k), sort_keys=True, default=str) for g in flat}) > 1})
    return ",".join(keys) or "none"


def pending_keys(launch: dict) -> dict[str, str]:
    """Flattened keys a pending relaxation of this arm moves, with the relaxation's name and lane."""
    out = {}
    tc_of = {"sequence_parallel": "sequence_parallel", "mlp_chunks_for_training": "mlp_chunks_for_training",
             "gradient_accumulation_fusion": "gradient_accumulation_fusion",
             "moe_router_bias_update_rate": "moe_router_bias_update_rate"}
    for key in launch.get("pending", []):
        arms, lane, what, overrides, _checks = spec.PENDING[key]
        if launch.get("arm") not in arms:
            continue
        label = f"{key} (lane {lane}): {what}"
        for item in overrides:
            path = item.lstrip("~+").partition("=")[0]
            out[re.escape(f"cfg.{path}")] = label
            out[re.escape(f"launch.overrides.{path}")] = label
            if path.startswith("trainer."):
                out[re.escape("wcfg." + path[len("trainer."):])] = label
            leaf = path.rsplit(".", 1)[-1]
            if leaf in tc_of:
                out[re.escape(f"tc.{tc_of[leaf]}")] = label
            if path == "trainer.gradient_checkpointing":
                out[r"tc\.recompute_.*|tc\.mhc_recompute_layer_num|tc\.moe_layer_recompute|wcfg\.gradient_checkpointing"
                    r"|cfg\.trainer\.policy\.megatron_config\.transformer_config_kwargs\.recompute_.*"] = label
            if path == "trainer.remove_microbatch_padding":
                out[r"(wcfg|cfg\.trainer)\.remove_microbatch_padding"] = label
            if leaf == "gradient_accumulation_fusion":
                out[r"switches\.mcore_grad_accum_fusion_available"] = label
    return out


# Built TransformerConfig fields IsoExec's own modules honour (the gate asserts them in every arm); its other megatron-
# core flags (fusions, router bias rate) select megatron-core kernels its modules do not run.
ISOEXEC_TC = re.compile(r"tc\.(sequence_parallel|recompute_(granularity|method|num_layers)|mlp_chunks_for_training"
                        r"|tensor_model_parallel_size|expert_model_parallel_size|expert_tensor_parallel_size"
                        r"|pipeline_model_parallel_size|context_parallel_size)")


def report_module():
    """report_v41_flash_gsm8k.py, loaded once: the multi-node comparison's written decisions."""
    global _REPORT
    if _REPORT is None:
        import importlib.util

        path = HERE.parent / "report_v41_flash_gsm8k.py"
        loader = importlib.util.spec_from_file_location("report_v41_flash_gsm8k", path)
        _REPORT = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(_REPORT)
    return _REPORT


_REPORT = None


def report_justifications():
    """The multi-node comparison's justified configuration differences: (pattern on the resolved key, reason)."""
    return report_module().CONFIG_DIFFERENCES


def resolved_key(key: str) -> str | None:
    """The resolved SkyRL configuration's key a flattened key stands for (the report's patterns match these)."""
    if key.startswith("cfg."):
        return key[4:]
    if key.startswith("wcfg."):
        return "trainer." + key[5:]
    if key.startswith("tc."):
        return "trainer.policy.megatron_config.transformer_config_kwargs." + key[3:]
    if key.startswith("launch.overrides."):
        return key[len("launch.overrides."):]       # an arm's own launch setting (isoexec.*, the native precision)
    return None


# The recipe's workload settings (deployment.RECIPE_WORKLOAD) and their resolved keys.
WORKLOAD_KEYS = {"max_generate_length": "cfg.generator.sampling_params.max_generate_length",
                 "max_tokens_per_microbatch": "cfg.trainer.max_tokens_per_microbatch"}


def workload_rows(arms, values, launches, counts) -> list:
    """The multi-node arms against the recipe's workload. Every arm runs its launch's workload (the declaration's,
    launch.json), the same in every arm, else class c; a declared deviation from the recipe is class b with the
    declaration's label and reason."""
    rows = []
    works = {arm: launches[arm].get("workload") or {} for arm in arms}
    agree = len({json.dumps(w, sort_keys=True) for w in works.values()}) == 1
    for name, key in WORKLOAD_KEYS.items():
        vals = {arm: values[arm].get(key, "<absent>") for arm in arms}
        declared = [works[arm].get(name) for arm in arms]
        classes = {}
        for arm in arms:
            w = works[arm]
            if not agree or vals[arm] != w.get(name):
                classes[f"{arm} workload"] = dict(cls="c", reason=f"the launches declare {declared}, the arm "
                                                                    f"resolved {vals[arm]}")
            elif name in (w.get("deviations") or {}):
                classes[f"{arm} workload"] = dict(cls="b", reason=f"the declaration's labelled workload "
                                                                    f"{w.get('label')!r}: {w.get('reason')}")
        if classes:
            recipe = sorted({str((works[arm].get("deviations") or {}).get(name, [works[arm].get(name)])[0])
                             for arm in arms})
            rows.append(dict(key=f"{key} (recipe {' / '.join(recipe)})", values=vals, classes=classes))
            for c in classes.values():
                counts[c["cls"]] = counts.get(c["cls"], 0) + 1
    return rows


def is_spec_key(key: str, spec_cfg_keys: set, pair=()) -> bool:
    if key.startswith("cfg.") and key[4:] in spec_cfg_keys:
        return True
    if key.startswith("wcfg.") and ("trainer." + key[5:]) in spec_cfg_keys:
        return True
    if key.startswith("tc.") and "isoexec" in pair:
        return bool(ISOEXEC_TC.fullmatch(key))
    if key.startswith("tc.") and FLAG_FIELD.search(key[3:]):
        return True
    if key.startswith("engine.") and key[7:] in ENGINE_SPEC:
        return True
    return bool(TRAINER_SPEC.fullmatch(key))


def classify(key, pair, pend, spec_cfg_keys, justified=(), same_launch=frozenset()):
    if re.fullmatch(spec.VOLATILE, key):
        return "volatile", "differs between any two launches"
    for arm in pair:
        for pattern, label in pend.get(arm, {}).items():
            if re.fullmatch(pattern, key):
                return "pending", f"{arm}: {label}"
    if resolved_key(key) in same_launch:
        return "c", "both arms are launched with the same value (the declaration, the launcher), yet it differs"
    match_key = "cfg.trainer." + key[5:] if key.startswith("wcfg.") else key
    for pattern, cls, reason, arms in spec.SPECIFIC:
        if justified and cls == "b":
            continue        # the four-card SPEC's forced reasons; the multi-node comparison has its own (justified)
        if re.fullmatch(pattern, match_key) or re.fullmatch(pattern, key):
            if arms is None and "isoexec" in pair or arms is not None and set(arms) == set(pair):
                return cls, reason
    fixed = is_spec_key(key, spec_cfg_keys, pair)
    broad = None
    if "isoexec" in pair:
        broad = next(((cls, reason) for pattern, cls, reason, arms in spec.BROAD
                      if (re.fullmatch(pattern, match_key) or re.fullmatch(pattern, key))
                      and (arms is None or set(arms) == set(pair))), None)
    resolved = resolved_key(key)
    if justified and resolved and (fixed or broad is None):
        for pattern, reason in justified:
            if re.fullmatch(pattern, resolved):
                return "b", f"the multi-node comparison's written reason (report_v41_flash_gsm8k.py): {reason}"
    if fixed:
        return "c", "a setting the SPEC fixes differs"
    return broad or ("d", "unexplained")


def short(v, n=120):
    text = json.dumps(v, default=str)
    return text if len(text) <= n else text[:n] + "..."


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_root")
    ap.add_argument("--arms", default=",".join(spec.ARMS))
    ap.add_argument("--output-dir")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    root = Path(a.run_root)
    dirs = [x for x in a.arms.split(",") if (root / x).is_dir()]
    if len(dirs) < 2:
        print(f"need at least two arm directories under {root}", file=sys.stderr)
        return 2
    values, launches = {}, {}
    for d in dirs:
        v, launch = arm_values(root / d)
        arm = launch.get("arm", d)       # the multi-node launcher's directory native holds native-bf16 or native-fq
        values[arm], launches[arm] = v, launch
    arms = list(values)
    if len(arms) < len(dirs):
        print(f"two of {dirs} are the same arm ({arms})", file=sys.stderr)
        return 2
    multinode = all("deployment" in launches[arm] for arm in arms)
    if multinode:
        # the settings every arm is launched with: each launch's overrides (the declaration's placement, the workload)
        spec_cfg_keys = {item.lstrip("~+").partition("=")[0] for arm in arms for item in launches[arm]["overrides"]}
    else:
        spec_cfg_keys = {item.lstrip("~+").partition("=")[0]
                         for item in spec.launch_overrides(spec.STEPS, "cpu", "", "")} | {
            f"trainer.policy.megatron_config.{k}" for k in ("transformer_config_kwargs.sequence_parallel",)}
    pend = {arm: pending_keys(launches[arm]) for arm in arms}
    justified = report_justifications() if multinode else ()
    launched = {arm: dict(item.lstrip("~+").partition("=")[::2] for item in launches[arm].get("overrides", []))
                for arm in arms}
    keys = sorted(set().union(*[set(v) for v in values.values()]))
    rows, counts = [], {}
    for key in keys:
        vals = {arm: values[arm].get(key, "<absent>") for arm in arms}
        if len({json.dumps(v, sort_keys=True, default=str) for v in vals.values()}) == 1:
            continue
        classes = {}
        for x, y in itertools.combinations(arms, 2):
            if json.dumps(vals[x], sort_keys=True, default=str) != json.dumps(vals[y], sort_keys=True, default=str):
                same = {k for k, v in launched[x].items() if launched[y].get(k) == v} if multinode else set()
                cls, reason = classify(key, (x, y), pend, spec_cfg_keys, justified, same)
                classes[f"{x} vs {y}"] = dict(cls=cls, reason=reason)
                counts[cls] = counts.get(cls, 0) + 1
        rows.append(dict(key=key, values=vals, classes=classes))
    # Within an arm, its engines (and engine workers) must agree with each other: an asymmetry is class d.
    for key in ("engine.cores_differ", "engine_worker.differ"):
        odd = {arm: values[arm].get(key) for arm in arms if values[arm].get(key) not in ("none", None)}
        if odd:
            rows.append(dict(key=key, values={arm: values[arm].get(key) for arm in arms},
                             classes={f"{arm} engines": dict(cls="d", reason="the arm's engines differ from each other")
                                      for arm in odd}))
            counts["d"] = counts.get("d", 0) + len(odd)
    # The decided engine asymmetries each multi-node arm showed: class b, with the report's reason.
    for arm, d in zip(arms, dirs):
        for k, reason in ENGINE_JUSTIFIED.get(str(root / d), []):
            rows.append(dict(key=f"{k} (across {arm}'s engines)", values={x: ("differs" if x == arm else "-")
                                                                           for x in arms},
                             classes={f"{arm} engines": dict(cls="b", reason="the multi-node comparison's decided "
                                                             f"engine asymmetry (report_v41_flash_gsm8k.py): {reason}")}))
            counts["b"] = counts.get("b", 0) + 1
    # Every arm trains the pinned slice: a manifest other than spec.CHECKPOINT_MANIFEST is class d even when the arms
    # agree with each other.
    key = "prov.checkpoint.manifest_sha256"
    pinned = {launches[arm].get("checkpoint_manifest") for arm in arms} if multinode else {spec.CHECKPOINT_MANIFEST}
    expected = pinned.pop() if len(pinned) == 1 else None
    off = {arm: values[arm].get(key) for arm in arms if expected is None or values[arm].get(key) != expected}
    if off:
        rows.append(dict(key=f"{key} (expected {str(expected)[:16]})",
                         values={arm: values[arm].get(key) for arm in arms},
                         classes={f"{arm} checkpoint": dict(cls="d", reason="not the pinned checkpoint "
                                                                           "(launch.json or spec.CHECKPOINT_MANIFEST)")
                                  for arm in off}))
        counts["d"] = counts.get("d", 0) + len(off)
    if multinode:
        rows += workload_rows(arms, values, launches, counts)
    bad = [r for r in rows if any(c["cls"] in ("c", "d") for c in r["classes"].values())]
    pend_rows = [r for r in rows if any(c["cls"] == "pending" for c in r["classes"].values())]
    verdict = "FAIL" if bad or (a.final and pend_rows) else "PASS"
    out_dir = Path(a.output_dir) if a.output_dir else root
    out_dir.mkdir(parents=True, exist_ok=True)
    result = dict(run_root=str(root), arms=arms, verdict=verdict, counts=counts, keys_compared=len(keys),
                  differences=rows)
    (out_dir / "config-diff.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
    lines = [f"# Resolved-config diff of {root.name} ({', '.join(arms)}): {verdict}", "",
             f"{len(keys)} keys compared; differences per pair by class: {counts}", ""]
    order = {"d": 0, "c": 1, "pending": 2, "b": 3, "fq": 4, "a": 5, "volatile": 6}
    rows.sort(key=lambda r: (min(order[c["cls"]] for c in r["classes"].values()), r["key"]))
    lines += ["| key | " + " | ".join(arms) + " | class per pair | reason |", "|---|" + "---|" * len(arms) + "---|---|"]
    for r in rows:
        if all(c["cls"] == "volatile" for c in r["classes"].values()):
            continue
        cls = "; ".join(f"{p}: {c['cls']}" for p, c in r["classes"].items())
        reasons = sorted({c["reason"] for c in r["classes"].values()})
        lines.append(f"| `{r['key']}` | " + " | ".join(short(r["values"][x], 60).replace("|", "\\|") for x in arms)
                     + f" | {cls} | {' / '.join(reasons)[:300]} |")
    lines += ["", "Logging only, identical in every arm (not behavioral; spec.LOGGING):", ""]
    for name, text in spec.LOGGING:
        lines.append(f"- {name}: {text}")
    dumped = {arm: len(list((root / d / "rollouts").glob("step_*.npz"))) for arm, d in zip(arms, dirs)}
    lines += ["", "Rollout dumps per arm: " + ", ".join(f"{arm} {n} steps" for arm, n in dumped.items())]
    vol = sum(1 for r in rows if all(c["cls"] == "volatile" for c in r["classes"].values()))
    lines += ["", f"{vol} volatile keys (run names, paths, pids, ports) omitted; see config-diff.json."]
    (out_dir / "config-diff.md").write_text("\n".join(lines) + "\n")
    print(f"CONFIG DIFF {verdict}: {counts} over {len(keys)} keys; {len(bad)} keys with class c/d"
          + (f", {len(pend_rows)} pending" if pend_rows else "") + f" ({out_dir / 'config-diff.md'})")
    for r in bad[:40]:
        print(f"  {r['key']}: " + ", ".join(f"{x}={short(r['values'][x], 80)}" for x in arms)
              + " [" + "; ".join(f"{p}: {c['cls']}" for p, c in r["classes"].items()) + "]")
    return 1 if verdict == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
