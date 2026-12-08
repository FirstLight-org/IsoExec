"""Summarize a multi-node, ten-update DeepSeek-V4.1-Flash low-bit GSM8K comparison (the GLM-5.3-Flash four-node
report's metrics and checks, on V4.1's records).

    report_v41_flash_gsm8k.py RUN_ROOT [--csv steps.csv] [--markdown steps.md] [--output comparison.json]
    report_v41_flash_gsm8k.py --diff-configs NATIVE_CONFIG.json ISOEXEC_CONFIG.json

The JSON on stdout is the authoritative comparison: per-arm step records, the paper's per-step table, the
performance gate, each arm's log evidence and per-node memory, and every check that the two arms ran the same
workload on the same hosts and runtime.
"""
import argparse
import csv
import datetime as dt
from decimal import Decimal
import io
import json
import math
from pathlib import Path
import re
import statistics
import sys

PHASES = ("generate", "policy_train", "sync_weights")
# The paper's per-step table: column, tracker key (SkyRL's step payload).
PAPER_COLUMNS = (
    ("step_s", "timing/step"),
    ("step_without_logprob_forward_s", None),          # step_s - logprob_forward_s
    ("generate_s", "timing/generate"),
    ("fwd_logprobs_values_reward_s", "timing/fwd_logprobs_values_reward"),
    ("logprob_forward_s", "timing/policy_logprob_forward"),
    ("forward_backward_s", "timing/policy_forward_backward"),
    ("optimizer_s", "timing/policy_optim_step"),
    ("policy_train_s", "timing/policy_train"),
    ("weight_sync_s", "timing/sync_weights"),
    ("weight_transfer_s", "timing/sync_weights_only_transfer"),
    ("generated_tokens", "generate/returned_response_tokens"),
    ("responses", "generate/returned_response_count"),
    ("response_length_max", "generate/response_length_max"),
    ("response_length_p50", "generate/response_length_p50"),
    ("response_length_p90", "generate/response_length_p90"),
    ("responses_at_length_cap", "generate/responses_at_length_cap"),
    ("responses_stopped_by_length", "generate/responses_stopped_by_length"),
    ("generate_tokens_per_s", "generate/tokens_per_second"),
    ("train_tokens", "trainer/policy_train_tokens"),
    ("train_tokens_per_s", "trainer/policy_train_tokens_per_second"),
    ("reward", "reward/avg_raw_reward"),
    ("logprob_max_abs_diff", "policy/rollout_train_logprobs_abs_diff_max"),
    ("logprob_mean_abs_diff", "policy/rollout_train_logprobs_abs_diff_mean"),
    ("differing_tokens", "policy/rollout_train_mismatched_tokens"),
    ("audited_tokens", "policy/rollout_train_audited_tokens"),
    ("grad_norm", "policy/grad_norm"),
    ("trainer_peak_allocated_gb", "policy/peak_mem_allocated_gb_max"),
)
# IsoExec's worker environment: the names isoexec.runtimes.environment.resolved_environment forwards from the node
# environment both arms launch from (library path, caches, build parallelism, W&B directory), and its own settings.
ISOEXEC_WORKER_ENV = ("LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_LIB_PATH", "HF_HOME", "XDG_CACHE_HOME", "UV_CACHE_DIR",
                      "TMPDIR", "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "TORCHINDUCTOR_CACHE_DIR",
                      "CUDA_CACHE_PATH", "TORCH_HOME", "PYTHONPYCACHEPREFIX", "PIK_CACHE", "FLASHINFER_WORKSPACE_BASE",
                      "SGLANG_CACHE_DIR", "NVTE_FLASH_ATTN", "CPATH", "MAX_JOBS", "WANDB_DIR", "TRITON_CACHE_MANAGER",
                      "CUTE_DSL_CACHE_DIR", "CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE")
# Resolved SkyRL configuration keys that may differ between the arms, and why. Everything else must be equal.
CONFIG_DIFFERENCES = (
    (r"isoexec(\..*)?", "the IsoExec plugin's own configuration (None in stock SkyRL)"),
    (r"trainer\.extra_runtime_env_vars\.(ISOEXEC.*|VLLM_ISOEXEC_REGISTERED|VLLM_BATCH_INVARIANT|"
     + "|".join(map(re.escape, ISOEXEC_WORKER_ENV)) + ")",
     "IsoExec's resolved worker environment (its kernels, deterministic cuBLAS workspace, prebuilt store, and the "
     "caches, toolkit and library path it forwards from the node environment); no numerics of the native arm"),
    (r"trainer\.extra_runtime_env_vars\.V41_3ARM_RUN_ID",
     "the three-arm harness's per-arm run identifier (time, arm, random suffix); selects nothing"),
    (r"trainer\.extra_runtime_env_vars\.VLLM_PLUGINS",
     "IsoExec loads its own vLLM plugins; native loads every installed plugin except IsoExec's"),
    (r"trainer\.extra_runtime_env_vars\.VLLM_USE_(V2_MODEL_RUNNER|BREAKABLE_CUDAGRAPH|AOT_COMPILE)",
     "IsoExec's engines run vLLM's Model Runner V2; native runs stock vLLM's runner and compile defaults "
     "(run_v41_lowbit.sh's native arm)"),
    (r"trainer\.gradient_checkpointing",
     "recomputation until the static-memory work (lane L7) lands: IsoExec checkpoints each of its own layers (full, "
     "uniform, one layer; its HBM left for activations at 3x8 TP4), native runs none; the target is none in both "
     "(a declaration with trainer.recompute=false runs it). Both arms run one MLP chunk (the declaration's "
     "mlp_chunks_for_training), not a justified difference"),
    (r"trainer\.policy\.megatron_config\.transformer_config_kwargs\.recompute_(granularity|method|modules|num_layers)",
     "each arm's recompute fields, which apply only under trainer.gradient_checkpointing=true (SkyRL clears them "
     "otherwise; IsoExec derives its own from it): native sets them None, IsoExec keeps SkyRL's full / uniform / 1"),
    (r"trainer\.policy\.megatron_config\.transformer_config_kwargs\.disable_parameter_transpose_cache",
     "native's transpose-cache option applies to megatron-core's TE layers, which IsoExec does not build"),
    (r"trainer\.policy\.megatron_config\.transformer_config_kwargs\.gradient_accumulation_fusion",
     "native runs Megatron's fused wgrad accumulation in both precisions (SkyRL 51beca54); IsoExec fuses its own "
     "(ISOEXEC_WGRAD_FUSION)"),
    (r"trainer\.policy\.megatron_config\.freeze_dsa_indexer",
     "native states its frozen V4.1 indexer explicitly (it trains no indexer loss, so the indexer never gets a "
     "gradient); IsoExec's trained set freezes it as well"),
    (r"trainer\.policy\.megatron_config\.transformer_config_kwargs\.moe_router_bias_update_rate",
     "native freezes the router's selection biases (no aux-loss-free update), as IsoExec's trained set does"),
    (r"trainer\.policy\.megatron_config\.transformer_config_kwargs\.deterministic_mode",
     "stock Megatron runs native SkyRL's V4.1 default (off); IsoExec builds its own modules"),
    (r"trainer\.remove_microbatch_padding",
     "native SkyRL's V4.1 pads sequences per microbatch; IsoExec packs them (THD)"),
    (r"trainer\.extra_runtime_env_vars\.SKYRL_DSV41_FAKE_QUANT",
     "native's precision recipe: native SkyRL's fake quantization at the engine's quantization points with a BF16 "
     "straight-through backward; IsoExec's trainer reads the release's codes with the engine's program"),
)

# Asymmetries among one arm's own engines that the comparison's owners decided (config_diff.py applies them to a
# multi-node arm only, each under its condition; any other per-engine difference stays class d). Per-engine key and
# reason; the conditions are INERT_LIBRARY_ENTRIES and KV_BLOCKS_SPREAD below.
ENGINE_ASYMMETRIES = (
    ("engine_worker.environment.NODE_IP", "each engine worker's own node address (an identity, like HOSTNAME)"),
    ("engine_worker.environment._CUDA_COMPAT_STATUS",
     "the pod's CUDA-compat check ran in one node's daemon environment ('CUDA Driver OK': the host driver is used)"),
    ("engine_worker.environment.LD_LIBRARY_PATH",
     "that check prepends INERT_LIBRARY_ENTRIES; the values must differ by nothing else. On the 3x8 site the entry is "
     "on ray-worker-1, which has no /usr/local/cuda/compat directory, so libcuda is the host's 580.126.09 driver on "
     "every node"),
    ("engine.cache_config.num_gpu_blocks",
     "vLLM's KV profile per engine; the engines' block counts may differ by at most KV_BLOCKS_SPREAD of the largest. "
     "On the 3x8 run06 IsoExec arm 753,826-754,211 blocks (about 4.5 M tokens each) against at most 128 sequences of "
     "512 + 384 tokens per engine: nothing is preempted, so the capacity reaches neither timing nor bits"),
    ("engine.cache_config.kv_cache_size_tokens", "follows num_gpu_blocks (same condition)"),
    ("engine.cache_config.kv_cache_max_concurrency", "follows num_gpu_blocks (same condition)"),
)
INERT_LIBRARY_ENTRIES = ("/usr/local/cuda/compat/lib.real",)
KV_BLOCKS_SPREAD = 0.001
FAKE_QUANT_ENV = "SKYRL_DSV41_FAKE_QUANT"
REFUSALS = ("WEIGHTS_DISCARDED", "ISOEXEC_DG_JIT_SEALED", "JitSealed", "ISOEXEC_PREBUILT_MISSING",
            "ISOEXEC_EP_GRAD_SUM_REFUSED")
# The sealed rehearsal's greps (TP4 / EP4): transport fallbacks, EP row agreement, sampler kernels V2 draws itself.
ISOEXEC_GREPS = {
    "pik_fallbacks": (r"\[ISOEXEC-PIK\] WARNING|REFUSED|P2P peer probe raised|vec/fused kernel raised"
                      r"|narrowing-root path raised"),
    "pik_unavailable": r"ISOEXEC-PIK.*(unavailable|DISABLED)",
    "ep_forward_rows": r"ISOEXEC_EP_FORWARD_ROWS",
    "sampler_kernels": r"(ISOEXEC_DG_JIT_SEALED|JitSealed).*(_gumbel_sample_kernel|topk_topp)",   # refusals naming them
}
NATIVE_PATCH = "Installed DeepSeek-V4/V4.1 weight-sync reload patch"
# An engine worker's copy of a line (the driver logs NATIVE_PATCH too, at import, in either arm).
ENGINE_WORKER = re.compile(r"\(RayWorkerProc pid=(\d+)(?:, ip=([0-9a-fA-F.:]+))?\)")
AUTOTUNE_RUN = "Running FlashInfer autotune with"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
TIMER = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+) \|.*(Started|Finished): '([^']+)'")
GIB_PER_KIB = 1 << 20


def finite(value, field):
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"Expected finite {field}, got {value!r}")
    return float(value)


def count(value, field):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid {field}: {value!r}")
    return value


def from_records(data):
    times = [finite(r["timing/step"], "step time") for r in data]
    gradients = [finite(r["policy/grad_norm"], "grad_norm") for r in data]
    components = {k: [finite(r[f"timing/{k}"], k) for r in data] for k in PHASES}
    lengths = []
    for r in data:
        tokens = count(r["generate/returned_response_tokens"], "returned response tokens")
        responses = count(r["generate/returned_response_count"], "returned responses")
        lengths.append(response_length(tokens, responses, r.get("generate/min_num_tokens"),
                                       r.get("generate/max_num_tokens")))
    return times, gradients, components, lengths


def response_length(tokens, responses, low, high):
    if not tokens or not responses:
        raise ValueError("Expected generated tokens and returned responses for this update")
    if (low is None) != (high is None):
        raise ValueError("Incomplete response-length extrema")
    if low is not None:
        low, high = count(low, "min response length"), count(high, "max response length")
        if not (low <= high and low * (responses - 1) + high <= tokens <= high * (responses - 1) + low):
            raise ValueError("Response-length extrema disagree with the returned token count")
    return dict(generated_response_tokens=tokens, returned_responses=responses,
                mean_response_tokens=tokens / responses, min_response_tokens=low, max_response_tokens=high)


def read_steps(path, steps=10):
    """SkyRL's per-step JSONL (SKYRL_STEP_METRICS_JSONL): the tracker payload of updates 1 through ``steps``."""
    data = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if [r.get("step") for r in data] != list(range(1, steps + 1)):
        raise ValueError(f"Expected one record for each update 1 through {steps} in {path}")
    return data


def audit_rows(log, records):
    rows = [
        dict(step=int(step), different_tokens=int(different), audited_tokens=int(total),
             mean_abs_diff_nats=finite(mean, "mean logprob difference"),
             max_abs_diff_nats=finite(maximum, "maximum logprob difference"))
        for step, different, total, mean, maximum in re.findall(
            r"Rollout audit step (\d+): (\d+) of (\d+) differ; mean=(\S+) max=(\S+)", log)
    ]
    keys = ("policy/rollout_train_mismatched_tokens", "policy/rollout_train_audited_tokens",
            "policy/rollout_train_logprobs_abs_diff_mean", "policy/rollout_train_logprobs_abs_diff_max")
    recorded = [dict(step=r["step"], different_tokens=count(r[keys[0]], "differing tokens"),
                     audited_tokens=count(r[keys[1]], "audited tokens"),
                     mean_abs_diff_nats=finite(r[keys[2]], "mean logprob difference"),
                     max_abs_diff_nats=finite(r[keys[3]], "maximum logprob difference"))
                for r in records if all(k in r for k in keys)]
    by_step = {r["step"]: r for r in recorded}
    for row in rows:              # the log is a cross-check: every line it holds must match its step's record
        if by_step.get(row["step"]) != row:
            raise ValueError(f"The coordinator's audit line for update {row['step']} disagrees with the step records")
    return recorded


# The step records of a recorded launch carry every one of these (SkyRL's audited step); weight_transfer_s,
# grad_norm and the trainer's peak depend on the weight-sync, optimizer and allocator paths.
REQUIRED_PAPER_COLUMNS = tuple(column for column, key in PAPER_COLUMNS
                               if key and column not in ("weight_transfer_s", "grad_norm", "trainer_peak_allocated_gb"))


def paper_rows(records):
    rows = []
    for record in records:
        row = dict(step=record["step"], **{column: record.get(key) for column, key in PAPER_COLUMNS if key})
        step, forward = row["step_s"], row["logprob_forward_s"]
        row["step_without_logprob_forward_s"] = (step - forward if isinstance(step, (int, float))
                                                 and isinstance(forward, (int, float)) else None)
        rows.append({column: row.get(column) for column in ("step", *(c for c, _ in PAPER_COLUMNS))})
    return rows


def missing_paper_columns(rows):
    return sorted({column for row in rows for column in REQUIRED_PAPER_COLUMNS
                   if not isinstance(row.get(column), (int, float))})


def log_lines(path):
    """The arm's driver log and SkyRL's per-process logs, without terminal colors."""
    for f in [path / "skyrl.log", *sorted((path / "logs").glob("*.log"))]:
        if f.is_file():
            with f.open(errors="replace") as stream:
                for line in stream:
                    yield ANSI.sub("", line)


def log_evidence(path, iso):
    """What the arm's logs show it ran. Native: SkyRL's DeepSeek V4.1 reload patch in its engine workers (SkyRL's
    worker extension), no IsoExec log line, and whether the engines autotuned FlashInfer (they load the pre-warmed
    cache instead). IsoExec: no refusal, and the sealed rehearsal's greps."""
    patterns = {"refusals": "|".join(REFUSALS), "isoexec_tagged": r"\[ISOEXEC-", "native_reload_patch": NATIVE_PATCH,
                "flashinfer_autotune_runs": AUTOTUNE_RUN, **ISOEXEC_GREPS}
    compiled = {k: re.compile(v) for k, v in patterns.items()}
    hits, examples, cache, patched = {k: 0 for k in patterns}, {}, set(), set()
    for line in log_lines(path):
        for name, pattern in compiled.items():
            if pattern.search(line):
                hits[name] += 1
                examples.setdefault(name, line.strip()[:300])
        found = re.search(r"Using FlashInfer autotune cache file: (\S+?)\.? Pass", line)
        if found:
            cache.add(found[1])
        worker = ENGINE_WORKER.search(line)
        if worker and NATIVE_PATCH in line:
            patched.add((worker[2] or "", worker[1]))
    out = dict(counts=hits, examples=examples)
    if not iso:
        out["flashinfer_autotune_cache_files"] = sorted(cache)
        out["reload_patched_engine_workers"] = len(patched)
    return out


# jit_warm's DeepGEMM signature log in the prebuilt store: an unsealed process appends the signatures it calls (a
# record, not a compiled artifact).
SIGNATURE_LOG = "dg-shapes.jsonl"


def prebuilt_compiles(path):
    """Compiled artifacts the arm added to the prebuilt store or rewrote while it ran (none when the swept store covered
    the run); the signature log is not one."""
    before, after = path / "prebuilt-before.tsv", path / "prebuilt-after.tsv"
    if not before.is_file():
        return None
    if not after.is_file():
        return dict(error="prebuilt-after.tsv missing")
    entries = lambda f: dict(line.split("\t", 1) for line in f.read_text().splitlines() if "\t" in line)  # noqa: E731
    old, new = entries(before), entries(after)
    changed = sorted(name for name, size in new.items() if name != SIGNATURE_LOG and old.get(name) != size)
    by_kind = {}
    for name in changed:
        by_kind[name.split("/")[0]] = by_kind.get(name.split("/")[0], 0) + 1
    return dict(files_added=len(changed), by_top_directory=by_kind, examples=changed[:20])


def cold_start_compiles(folder):
    """What the IsoExec processes built or compiled instead of loading, from their cold-start records
    (ISOEXEC_LOAD_TIMERS_DIR): extension builds, DeepGEMM JIT and Triton compiles, per side."""
    if not folder.is_dir():
        return None
    sides = {}
    for f in sorted(folder.glob("*.json")):
        record = json.loads(f.read_text())
        side = sides.setdefault(record.get("side", "?"), dict(processes=0, compiles={}))
        side["processes"] += 1
        for name in ("ext.build", "dg_jit.compile", "triton.compile"):
            timer = (record.get("timers") or {}).get(name)
            if timer:
                total = side["compiles"].setdefault(name, dict(count=0, seconds=0.0))
                total["count"] += timer.get("n", 0)
                total["seconds"] += timer.get("s", 0.0)
    return sides


def ep_gradient_sum(path, iso):
    """The trainer's EP gradient-sum mode, from the receipt each IsoExec trainer rank writes (ISOEXEC_RUN_RECEIPTS).
    Stock Megatron writes none; the native arm reduces those gradients with its data-parallel reduction."""
    files = sorted((path / "receipts").glob("trainer-ep-grad-sum-rank*.json"))
    if not files:
        return dict(mode=None if iso else "megatron_ddp", ranks=0)
    receipts = [json.loads(f.read_text()) for f in files]
    modes = sorted({str(r.get("ep_grad_sum")) for r in receipts})
    return dict(mode=modes[0] if len(modes) == 1 else "mixed", ranks=len(receipts), modes=modes,
                reasons=sorted({str(r.get("reason")) for r in receipts}),
                sums_per_step=sorted({r.get("sums_per_step") for r in receipts}, key=str))


def phase_windows(path):
    """SkyRL's Timer windows (``Started: 'generate'`` ... ``Finished: 'generate'``) in the driver log, as epoch
    seconds of the head's clock."""
    open_, out = {}, []
    log = path / "skyrl.log"
    for line in (log.read_text(errors="replace").splitlines() if log.is_file() else ()):
        m = TIMER.search(ANSI.sub("", line))
        if not m:
            continue
        t = dt.datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S.%f").timestamp()
        if m[2] == "Started":
            open_[m[3]] = t
        elif m[3] in open_:
            out.append((m[3], open_.pop(m[3]), t))
    return out


def memory_summary(path):
    """Per node, from the arm's memory samplers (RUN/memory/<host>.jsonl): the peak host memory in use (MemTotal -
    MemAvailable), the peak Shmem and page cache, and each GPU's peak used memory, over the arm and per phase."""
    files = sorted((path / "memory").glob("*.jsonl"))
    if not files:
        return None
    windows = [(name, a, b) for name, a, b in phase_windows(path) if name in PHASES]
    nodes = {}
    for f in files:
        samples = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        if not samples:
            continue

        def peaks(rows):
            if not rows:
                return None
            gpus = [r["gpu_used_mib"] for r in rows if r.get("gpu_used_mib")]
            return dict(samples=len(rows),
                        host_used_gib=max(r["MemTotal"] - r["MemAvailable"] for r in rows),
                        min_available_gib=min(r["MemAvailable"] for r in rows),
                        shmem_gib=max(r.get("Shmem", 0) for r in rows),
                        cached_gib=max(r.get("Cached", 0) for r in rows),
                        gpu_used_mib=[max(g) for g in zip(*gpus, strict=True)] if gpus else None)

        by_phase = {name: peaks([r for r in samples if any(n == name and a <= r["t"] <= b for n, a, b in windows)])
                    for name in PHASES}
        nodes[f.stem] = dict(total_gib=samples[0]["MemTotal"], whole_arm=peaks(samples), phases=by_phase)
    return nodes


def read_arm(path, iso):
    """One arm's evidence: its steps from steps.jsonl (SkyRL's per-step tracker payload); coordinator.log only
    cross-checks them, and any line it holds must agree."""
    log_file = path / "coordinator.log"
    log = ANSI.sub("", log_file.read_text(errors="replace")) if log_file.is_file() else ""
    rc = int((path / "rc.txt").read_text())
    inputs = json.loads((path / "inputs.json").read_bytes())
    profile = inputs.get("profile")
    records = read_steps(path / "steps.jsonl", int(inputs["settings"]["steps"]))
    times, gradients, components, lengths = from_records(records)
    logged = re.findall(r"Rollout step metrics (\d+): ([^\r\n]*)", log, flags=re.MULTILINE)
    for step, payload in logged:
        row = records[int(step) - 1] if 0 < int(step) <= len(records) else {}
        if any(row.get(k) != v for k, v in json.loads(payload).items()):
            raise ValueError(f"Coordinator metrics for update {step} disagree with the step records")
    rows = audit_rows(log, records)
    steps = len(records)
    approved = (rc == 0 and len(times) == len(gradients) == len(rows) == steps
                and [r["step"] for r in rows] == list(range(1, steps + 1)) and all(t > 0 for t in times)
                and all(0 <= r["different_tokens"] <= r["audited_tokens"] and r["audited_tokens"] > 0
                        and 0 <= r["mean_abs_diff_nats"] <= r["max_abs_diff_nats"] for r in rows))
    if iso:
        approved = approved and all(r["different_tokens"] == r["mean_abs_diff_nats"] == r["max_abs_diff_nats"] == 0
                                    for r in rows)
    evidence = log_evidence(path, iso)
    counts = evidence["counts"]
    approved = approved and counts["refusals"] == 0
    if iso:
        approved = approved and counts["pik_fallbacks"] == 0
    else:
        # A timed native arm loads the FlashInfer tactics its rehearsal autotuned (a fresh autotune picks its own).
        engine = inputs["deployment"]["engine"]
        # SkyRL's worker extension installs the reload patch in every engine worker (bare vLLM fails the first sync).
        approved = (approved and evidence["reload_patched_engine_workers"] == engine["count"] * engine["tp"]
                    and counts["isoexec_tagged"] == 0
                    and (profile != "lowbit" or counts["flashinfer_autotune_runs"] == 0))
    table = paper_rows(records)
    missing = missing_paper_columns(table)
    cluster = json.loads((path / "cluster.json").read_bytes())
    config = json.loads((path / "resolved-config.json").read_bytes())
    approved = (approved and not inputs.get("problems") and not cluster.get("problems") and not missing
                and all(len(v) == steps and all(t > 0 for t in v) for v in components.values()))
    # The rows per microbatch: SkyRL's token budget is the recipe's (the launcher's settings), and the IsoExec
    # trainer's capture bound is the declaration's trainer_max_tokens (the prebuilt sweep's --trainer-max-tokens),
    # which covers the budget plus TP - 1 alignment rows per packed sequence (the inputs check).
    approved = approved and config["trainer"]["max_tokens_per_microbatch"] == inputs["settings"].get(
        "max_tokens_per_microbatch")
    if iso:
        approved = approved and ((config.get("isoexec") or {}).get("trainer_capture_max_tokens")
                                 == inputs["deployment"]["trainer_max_tokens"])
    # Native's precision recipe (fake quant at the engine's quantization points) reaches its workers; IsoExec has none.
    # V41_NATIVE_PRECISION=bf16 (recorded in both arms' settings) runs native without it, a labelled variant.
    fake_quant = (config["trainer"].get("extra_runtime_env_vars") or {}).get(FAKE_QUANT_ENV)
    native_precision = inputs["settings"].get("native_precision", "fake_quant")
    if iso or native_precision == "bf16":
        approved = approved and fake_quant is None and native_precision in ("fake_quant", "bf16")
    else:
        approved = approved and native_precision == "fake_quant" and bool(fake_quant) and not str(
            fake_quant).startswith("PLACEHOLDER")
    ep_sum = ep_gradient_sum(path, iso)
    world = inputs["deployment"]["nodes"] * inputs["deployment"]["gpus_per_node"]
    approved = approved and (ep_sum["mode"] == "per_step" and ep_sum["ranks"] == world if iso else ep_sum["ranks"] == 0)
    for row, measured in zip(rows, lengths, strict=True):
        row.update(measured)
    settings = inputs["settings"]
    expected = count(settings["train_batch_size"], "train batch size") * count(settings["samples_per_prompt"],
                                                                                 "samples per prompt")
    limit = count(settings["max_generate_length"], "response length limit")
    approved = approved and all(
        r["returned_responses"] == expected and r["generated_response_tokens"] <= expected * limit
        and (r["max_response_tokens"] is None or r["max_response_tokens"] <= limit)
        and r["audited_tokens"] <= r["generated_response_tokens"] for r in rows)
    workload = None
    if approved and steps > 1 and sum(components["generate"][1:]) > 0:
        tokens = sum(r["generated_response_tokens"] for r in rows[1:])
        samples = sum(r["returned_responses"] for r in rows[1:])
        workload = dict(generated_response_tokens=tokens, returned_responses=samples,
                        mean_generated_tokens_per_step=tokens / (steps - 1), mean_tokens_per_response=tokens / samples,
                        generated_response_tokens_per_generate_second=tokens / sum(components["generate"][1:]))
    series = {"step": times, **components}
    for i, row in enumerate(rows):
        row["timing_seconds"] = {key: values[i] for key, values in series.items() if len(values) == steps}
    mean_seconds = {key: statistics.mean(values[1:]) for key, values in series.items()
                    if len(values) == steps and steps > 1}
    backend = set()
    for line in log_lines(path):
        found = re.search(r"Using ([A-Za-z0-9_]+) MoE backend", line)
        if found:
            backend.add(found[1])
    return dict(exit_code=rc, profile=profile, native_precision=inputs["settings"].get("native_precision", "fake_quant"),
                complete_steps=approved, steps=rows, step_seconds=times,
                grad_norm=gradients, paper_table=table, missing_paper_columns=missing, log_evidence=evidence,
                ep_gradient_sum=ep_sum, prebuilt_compiles=prebuilt_compiles(path),
                cold_start_compiles=cold_start_compiles(path / "load-timers"), memory=memory_summary(path),
                resolved_config=config, hosts=sorted(n["host"] for n in cluster["nodes"]),
                gate=verdict(path / "gate.json"), config_diff=verdict(path.parent / "config-diff.json"),
                generated_workload_steps_2_on=workload, mean_seconds_steps_2_on=mean_seconds, inputs=inputs,
                step_components_seconds=components, rollout_moe_backends=sorted(backend),
                median_step_seconds_2_on=statistics.median(times[1:]) if approved and steps > 1 else None,
                mean_step_seconds_2_on=statistics.mean(times[1:]) if approved and steps > 1 else None)


def flatten(value, prefix=""):
    if isinstance(value, dict) and value:
        out = {}
        for key, item in value.items():
            out.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def arm_neutral(value):
    """The arm's own output paths and run name, with the arm replaced (the arms write to RUN_ROOT/<arm>)."""
    return re.sub(r"(?<=[/-])(native|isoexec)(?=$|/)", "<arm>", value) if isinstance(value, str) else value


def config_differences(native, iso):
    """Every resolved-configuration difference between the arms, with its justification (None: unexplained)."""
    a, b = flatten(native), flatten(iso)
    found, plugin = [], []
    for key in sorted(set(a) | set(b)):
        x, y = arm_neutral(a.get(key, "<absent>")), arm_neutral(b.get(key, "<absent>"))
        if x == y:
            continue
        reason = next((why for pattern, why in CONFIG_DIFFERENCES if re.fullmatch(pattern, key)), None)
        if key == "isoexec" or key.startswith("isoexec."):
            plugin.append(key)
            continue
        found.append(dict(key=key, native=x, isoexec=y, justification=reason))
    if plugin:
        found.insert(0, dict(key="isoexec", native=a.get("isoexec", "<absent>"), isoexec=f"{len(plugin)} keys",
                             justification=CONFIG_DIFFERENCES[0][1]))
    return found


def deployment_module():
    """isoexec.models.deepseek_v4_1_flash.deployment, from this checkout."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from isoexec.models.deepseek_v4_1_flash import deployment

    return deployment


def workload_of(inputs):
    """The workload the arm's declaration fixes: the recipe's, or its labelled deviation (deployment.workload)."""
    D = deployment_module()
    w = D.workload(D.parse(inputs["deployment"]))
    return dict({k: w[k] for k in D.RECIPE_WORKLOAD}, workload=w["label"] or "recipe")


def arm_workload(inputs):
    D = deployment_module()
    return {k: inputs["settings"].get(k) for k in (*D.RECIPE_WORKLOAD, "workload")}


def verdict(path):
    """The verdict a JSON record holds (the arm's live gate, the cross-arm diff), None when it is missing."""
    try:
        return json.loads(path.read_text()).get("verdict")
    except (OSError, ValueError, AttributeError):
        return None


def environment_checks(a, b, native, iso):
    """The two arms ran one code revision, runtime, checkpoint, program and host set."""
    ra, rb = a["runtime"], b["runtime"]
    checks = dict(
        entry=a.get("entry_sha256") == b.get("entry_sha256"),
        deployment_file=a.get("deployment_sha256") == b.get("deployment_sha256"),
        program=a.get("program_sha256") is not None and a.get("program_sha256") == b.get("program_sha256"),
        checkpoint_manifest=bool(a.get("checkpoint")) and (a["checkpoint"] or {}).get("manifest_sha256")
        == (b.get("checkpoint") or {}).get("manifest_sha256"),
        isoexec_commit=a["code"]["isoexec"].get("commit") == b["code"]["isoexec"].get("commit"),
        skyrl_commit=a["code"]["skyrl"].get("commit") == b["code"]["skyrl"].get("commit"),
        runtime=all(ra.get(k) == rb.get(k) for k in ("packages", "python", "torch", "torch_cuda", "nccl", "cudnn",
                                                      "vllm_cumem_allocator", "nvcc", "driver")),
        hosts=native.get("hosts") is not None and native.get("hosts") == iso.get("hosts"),
        # each arm's live gate passed (examples/skyrl/v41_3arm/gate.py: it ran its launch on every node), and the
        # cross-arm diff classified every difference (v41_3arm/config_diff.py RUN_ROOT --arms native,isoexec: no
        # class c or d)
        gate_native=native.get("gate") == "PASS", gate_isoexec=iso.get("gate") == "PASS",
        cross_arm_diff=native.get("config_diff") == "PASS",
        # both arms ran the declaration's workload: the recipe's, or its labelled deviation (deployment.workload)
        workload=all(arm_workload(x) == workload_of(x) for x in (a, b)),
    )
    differences = config_differences(native["resolved_config"], iso["resolved_config"])
    checks["configuration"] = all(d["justification"] for d in differences)
    return checks, differences


def means(rows, column):
    values = [r[column] for r in rows[1:] if isinstance(r.get(column), (int, float))]
    return statistics.mean(values) if values and len(values) == len(rows) - 1 else None


def paper_summary(native, iso):
    summary = {}
    for column, _ in PAPER_COLUMNS:
        a, b = means(native["paper_table"], column), means(iso["paper_table"], column)
        summary[column] = dict(native_mean_2_on=a, isoexec_mean_2_on=b,
                               iso_over_native=b / a if a and b is not None else None)
    return summary


def compare(root):
    arms = {}
    for arm in ("native", "isoexec"):
        try:
            arms[arm] = read_arm(root / arm, arm == "isoexec")
        except (OSError, ValueError, TypeError, KeyError, AssertionError) as exc:
            arms[arm] = dict(complete_steps=False, error=str(exc))
    native, iso = arms["native"], arms["isoexec"]
    valid = all(r["complete_steps"] for r in arms.values())
    input_checks = config_diff = None
    same_inputs = False
    if valid:
        a, b = native["inputs"], iso["inputs"]
        keys = ("profile", "deployment", "settings", "data_sha256", "launcher_sha256", "model_index_sha256",
                "model_config_sha256")
        same_inputs = all(a.get(k) is not None and a.get(k) == b.get(k) for k in keys) and a["profile"] == "lowbit"
        input_checks, config_diff = environment_checks(a, b, native, iso)
        same_inputs = same_inputs and all(input_checks.values())
    valid = valid and same_inputs
    ratios, targets, paired_steps = {}, {}, []
    if valid:
        def compare_time(name, a, b):
            # Strict decimal comparison distinguishes exactly 10 percent from a pass
            # even when the binary float quotient rounds to a neighboring value.
            iso_total = sum(Decimal(str(v)) for v in a[1:])
            native_total = sum(Decimal(str(v)) for v in b[1:])
            ratios[name] = float(iso_total / native_total)
            targets[name] = iso_total * 10 < native_total * 11
        compare_time("step", iso["step_seconds"], native["step_seconds"])
        for k in ("generate", "policy_train"):
            compare_time(k, iso["step_components_seconds"][k], native["step_components_seconds"][k])
        for i in range(1, len(iso["steps"])):
            iso_step, native_step = iso["steps"][i], native["steps"][i]
            paired_steps.append(dict(
                step=i + 1, iso_over_native_time={name: iso_step["timing_seconds"][name]
                                                  / native_step["timing_seconds"][name] for name in ratios},
                iso_generated_response_tokens=iso_step["generated_response_tokens"],
                native_generated_response_tokens=native_step["generated_response_tokens"]))
    declared = (native.get("inputs") or iso.get("inputs") or {}).get("deployment") or {}
    target = all(targets.values()) if valid else None
    # A declaration's reduced workload is a labelled deviation from the recipe (its reason travels with the numbers).
    deviation = None
    if declared.get("workload"):
        D = deployment_module()
        w = D.workload(D.parse(declared))
        deviation = dict(label=w["label"], reason=w["reason"], recipe_vs_declared=w["deviations"])
    return dict(model="DeepSeek-V4.1-Flash", recipe="sm100_lowbit_native", deployment=declared.get("name"),
                workload_deviation=deviation,
                nodes=declared.get("nodes"), gpus_per_node=declared.get("gpus_per_node"),
                same_comparison_inputs=same_inputs, valid_measurement=bool(valid),
                iso_over_native_time_steps_2_on=ratios.get("step"),
                iso_over_native_median_steps_2_on=(iso["median_step_seconds_2_on"] / native["median_step_seconds_2_on"]
                                                   if valid else None),
                iso_over_native_generate_time_steps_2_on=ratios.get("generate"),
                iso_over_native_policy_train_time_steps_2_on=ratios.get("policy_train"),
                paired_steps_2_on=paired_steps, paper_means_steps_2_on=paper_summary(native, iso) if valid else None,
                input_checks=input_checks, config_differences=config_diff,
                performance_target_checks=targets if valid else None, performance_target_met=target,
                accepted=bool(valid and target is not False), **arms)


TABLE = (("Step", "step"), ("Step s", "step_s"), ("Step s w/o logprob fwd", "step_without_logprob_forward_s"),
         ("Generate s", "generate_s"), ("Logprob fwd s", "logprob_forward_s"), ("Fwd/bwd s", "forward_backward_s"),
         ("Optimizer s", "optimizer_s"), ("Weight sync s", "weight_sync_s"), ("Generated tokens", "generated_tokens"),
         ("Resp. max", "response_length_max"), ("Resp. p50", "response_length_p50"),
         ("Resp. p90", "response_length_p90"), ("At cap", "responses_at_length_cap"),
         ("Gen tok/s", "generate_tokens_per_s"), ("Train tok/s", "train_tokens_per_s"), ("Reward", "reward"),
         ("Max abs logprob diff", "logprob_max_abs_diff"), ("Mean abs logprob diff", "logprob_mean_abs_diff"),
         ("Differing tokens", "differing_tokens"), ("Audited tokens", "audited_tokens"),
         ("Trainer peak GB", "trainer_peak_allocated_gb"))


def cell(value):
    if isinstance(value, float):
        return f"{value:.4g}" if abs(value) < 1e-2 and value else f"{value:.3f}".rstrip("0").rstrip(".")
    return "" if value is None else str(value)


def write_tables(result, csv_path=None, markdown_path=None):
    rows = [dict(arm=arm, **row) for arm in ("native", "isoexec") for row in (result[arm].get("paper_table") or [])]
    if csv_path:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=["arm", "step", *(c for c, _ in PAPER_COLUMNS)])
        writer.writeheader()
        writer.writerows(rows)
        Path(csv_path).write_text(buffer.getvalue())
    if markdown_path:
        deviation = result.get("workload_deviation")
        lines = [f"Workload deviation from the recipe ({deviation['label']}): "
                 + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in deviation["recipe_vs_declared"].items())
                 + f". {deviation['reason']}", ""] if deviation else []
        lines += ["| Arm | " + " | ".join(title for title, _ in TABLE) + " |",
                 "| --- |" + " ---: |" * len(TABLE)]
        lines += ["| " + r["arm"] + " | " + " | ".join(cell(r.get(key)) for _, key in TABLE) + " |" for r in rows]
        summary = result.get("paper_means_steps_2_on") or {}
        for label, field in (("native mean from step 2", "native_mean_2_on"), ("isoexec mean from step 2", "isoexec_mean_2_on"),
                             ("IsoExec / native", "iso_over_native")):
            values = (cell((summary.get(key) or {}).get(field)) for _, key in TABLE[1:])
            lines.append(f"| {label} | | " + " | ".join(values) + " |")
        lines.append("")
        for arm in ("native", "isoexec"):
            for host, node in sorted((result[arm].get("memory") or {}).items()):
                whole = node["whole_arm"] or {}
                lines.append(f"{arm} {host}: host peak {cell(whole.get('host_used_gib'))} of "
                             f"{cell(node['total_gib'])} GiB (Shmem {cell(whole.get('shmem_gib'))} GiB), GPU peak "
                             f"{max(whole.get('gpu_used_mib') or [0])} MiB")
        Path(markdown_path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("comparison", type=Path, nargs="?")
    parser.add_argument("--csv", type=Path, help="write the per-step table of both arms as CSV")
    parser.add_argument("--markdown", type=Path, help="write the per-step table of both arms as Markdown")
    parser.add_argument("--output", type=Path, help="also write the comparison JSON here")
    parser.add_argument("--diff-configs", nargs=2, type=Path, metavar=("NATIVE", "ISOEXEC"),
                        help="list the differences of two resolved configurations and exit (1: one is unexplained)")
    args = parser.parse_args()
    if args.diff_configs:
        found = config_differences(*(json.loads(p.read_bytes()) for p in args.diff_configs))
        print(json.dumps(found, indent=2, default=str))
        raise SystemExit(0 if all(d["justification"] for d in found) else 1)
    if args.comparison is None:
        parser.error("give the comparison's RUN_ROOT")
    result = compare(args.comparison)
    write_tables(result, args.csv, args.markdown)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)
    raise SystemExit(0 if result["accepted"] else 1)
