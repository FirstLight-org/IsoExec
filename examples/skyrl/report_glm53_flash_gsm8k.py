"""Summarize a GLM-5.3-Flash GSM8K comparison of the native and IsoExec arms (GLM53_STEPS updates, default 5).

    report_glm53_flash_gsm8k.py RUN_ROOT [--require-profile bf16] [--csv steps.csv] [--markdown steps.md]
    report_glm53_flash_gsm8k.py --diff-configs NATIVE_CONFIG.json ISOEXEC_CONFIG.json

The JSON on stdout is the authoritative comparison: per-arm step records, the paper's per-step table, the
performance gate, and every check that the two arms ran the same workload on the same hosts and runtime.
"""
import argparse
import csv
from decimal import Decimal
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys

from glm53_flash_observer.check_events import check
from glm53_flash_observer.check_placement import read as actual_placement

# The report judges a comparison with the IsoExec checkout it ships in, never another isoexec the runtime may resolve.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isoexec.runtimes.environment import NODE_ENVIRONMENT  # noqa: E402


BF16_INDEX = "e6007bd58fb7e07f9fe69544257ee2713f252ef5855bbf685b48c991d524ef0f"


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
)
# Updates per arm (the launcher's GLM53_STEPS). Means and ratios cover steps 2 to STEPS; step 1 warms up.
STEPS = int(os.environ.get("GLM53_STEPS", "5"))
# Resolved SkyRL configuration keys that may differ between the arms, and why. Everything else must be equal.
CONFIG_DIFFERENCES = (
    (r"isoexec(\..*)?", "the IsoExec plugin's own configuration (None in stock SkyRL)"),
    (r"trainer\.extra_runtime_env_vars\.(ISOEXEC.*|VLLM_ISOEXEC_REGISTERED|VLLM_BATCH_INVARIANT|CUBLAS_WORKSPACE_CONFIG"
     r"|CUBLASLT_WORKSPACE_SIZE|TRITON_CACHE_DIR|TRITON_CACHE_MANAGER|TORCHINDUCTOR_CACHE_DIR|LD_LIBRARY_PATH|CUDA_HOME"
     r"|TORCH_EXTENSIONS_DIR|XDG_CACHE_HOME|HF_HOME|TMPDIR|CUDA_CACHE_PATH)",
     "IsoExec's resolved worker environment (its kernels, deterministic cuBLAS workspace, prebuilt store, and the "
     "caches and library path the driver resolved); stock SkyRL forwards LD_LIBRARY_PATH through its own export"),
    (r"trainer\.extra_runtime_env_vars\.(" + "|".join(map(re.escape, NODE_ENVIRONMENT)) + ")",
     "a name IsoExec's workers take as it is from the node environment both arms launch from (library path, caches, "
     "build parallelism, W&B directory: isoexec.runtimes.environment.NODE_ENVIRONMENT); no numerics"),
    (r"trainer\.extra_runtime_env_vars\.VLLM_PLUGINS",
     "IsoExec loads its own vLLM plugins; native loads every installed plugin except IsoExec's"),
    (r"generator\.inference_engine\.engine_init_kwargs\.(kv_cache_dtype|prefix_match_unit)",
     "stock vLLM is told the BF16 cache and 64-token prefix unit; IsoExec's registration sets both from its declaration"),
    (r"(generator\.inference_engine|trainer\.policy)\.language_model_only",
     "stock vLLM and Megatron-Bridge skip the vision tower by flag; IsoExec builds only the language tower"),
    (r"trainer\.policy\.megatron_config\.moe_router_score_function",
     "stock Megatron's GLM router setting; IsoExec runs its own router"),
    (r"trainer\.policy\.megatron_config\.transformer_config_kwargs\.(gradient_accumulation_fusion|moe_permute_fusion)",
     "stock Megatron's fused wgrad accumulation and MoE permutation; IsoExec fuses wgrad accumulation itself "
     "(ISOEXEC_WGRAD_FUSION) and runs its own expert exchange"),
    (r"trainer\.policy\.megatron_config\.transformer_config_kwargs\.deterministic_mode",
     "IsoExec's bitwise contract needs deterministic kernels; the stock baseline runs without that cost"),
    (r"trainer\.policy\.megatron_config\.freeze_dsa_indexer",
     "stock Megatron-Bridge freezes the DSA indexer by flag; IsoExec's sparse layer never trains it"),
    (r"generator\.inference_engine\.engine_init_kwargs\.compilation_config\.mode",
     "stock vLLM compiles with its default torch.compile; IsoExec's registration runs its own program (mode 0)"),
    (r"trainer\.extra_runtime_env_vars\.(VLLM_USE_V2_MODEL_RUNNER|VLLM_USE_BREAKABLE_CUDAGRAPH|VLLM_USE_AOT_COMPILE)",
     "IsoExec's engines need Model Runner V2's breakable piecewise graphs; stock vLLM runs its defaults"),
    (r"trainer\.policy\.megatron_config\.transformer_config_kwargs\.sequence_parallel",
     "stock MoELayer requires sequence parallelism at TP > 1; an IsoExec declaration without it keeps replicated rows"),
    (r"trainer\.policy\.megatron_config\.transformer_config_kwargs\.recompute_(granularity|method|num_layers)",
     "no recomputation in either arm: trainer.gradient_checkpointing=false clears these in stock SkyRL and IsoExec "
     "builds without recomputation from the same flag"),
)
NUMBER = r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"


def finite(value, field):
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"Expected finite {field}, got {value!r}")
    return float(value)


def count(value, field):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid {field}: {value!r}")
    return value


def step_measurements(log, production):
    # The coordinator writes these before optional external tracking. A partial stream cannot be
    # combined with rounded legacy timings from different update indices.
    records = re.findall(r"Rollout step metrics (\d+): ([^\r\n]*)", log, flags=re.MULTILINE)
    if "Rollout step metrics" in log:
        if [int(step) for step, _ in records] != list(range(1, STEPS + 1)):
            raise ValueError(f"Expected one coordinator metrics record for each update 1 through {STEPS}")
        return from_records([json.loads(payload) for _, payload in records], production) + ("coordinator_json",)
    return legacy_measurements(log, production)


def from_records(data, production):
    times = [finite(r["timing/step"], "step time") for r in data]
    gradients = [finite(r["policy/grad_norm"], "grad_norm") for r in data]
    components = {k: [finite(r[f"timing/{k}"], k) for r in data] for k in PHASES}
    lengths = []
    for r in data:
        if not production and "generate/returned_response_tokens" not in r:
            lengths.append(None)
            continue
        tokens = count(r["generate/returned_response_tokens"], "returned response tokens")
        responses = count(r["generate/returned_response_count"], "returned responses")
        lengths.append(response_length(tokens, responses, r.get("generate/min_num_tokens"),
                                       r.get("generate/max_num_tokens")))
    return times, gradients, components, lengths


def legacy_measurements(log, production):
    times = [finite(v, "step time") for v in re.findall(r"Finished: 'step', time cost: (" + NUMBER + r")s", log)]
    gradients = [finite(v, "grad_norm") for v in re.findall(r"'grad_norm': (" + NUMBER + r")", log)]
    components = {k: [finite(v, k) for v in re.findall(r"'timing/" + k + r"': '?(" + NUMBER + r")", log)]
                  for k in PHASES}
    lengths = []
    # Pinned SkyRL logs len(response_ids) before padding and prints the unrounded Python
    # average of the actual response-ID lengths. Under the one-turn synchronous recipe
    # these count the returned samples, including tokens that the subsequent loss mask removes.
    if production:
        counts = re.findall(r"Number of sequences before padding: (\d+)", log)
        means = re.findall(r"avg_response_length: (" + NUMBER + r")", log)
        extrema = [[int(v) for v in re.findall(r"'generate/" + key + r"_num_tokens': (\d+)", log)]
                   for key in ("min", "max")]
        if len(counts) != STEPS or len(means) != STEPS or any(v and len(v) != STEPS for v in extrema):
            raise ValueError("Missing or ambiguous actual returned response lengths in the BF16 coordinator log")
        for i, (n, avg) in enumerate(zip(counts, means, strict=True)):
            total = Decimal(avg) * int(n)
            tokens = round(total)
            if abs(total - tokens) > Decimal("0.0000001"):
                raise ValueError("Unrounded response-length mean does not recover an integer token count")
            lengths.append(response_length(tokens, int(n), *(v[i] if v else None for v in extrema)))
    return times, gradients, components, lengths, "coordinator_text"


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


def read_steps(path):
    """SkyRL's per-step JSONL (SKYRL_STEP_METRICS_JSONL): the tracker payload of every update."""
    data = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if [r.get("step") for r in data] != list(range(1, STEPS + 1)):
        raise ValueError(f"Expected one record for each update 1 through {STEPS} in {path}")
    return data


def audit_rows(log, records):
    rows = [
        dict(step=int(step), different_tokens=int(different), audited_tokens=int(total),
             mean_abs_diff_nats=finite(mean, "mean logprob difference"),
             max_abs_diff_nats=finite(maximum, "maximum logprob difference"))
        for step, different, total, mean, maximum in re.findall(
            r"Rollout audit step (\d+): (\d+) of (\d+) differ; mean=(\S+) max=(\S+)", log)
    ]
    if records is None:
        return rows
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


# The step records of a recorded launch carry every one of these (SkyRL's audited step); weight_transfer_s and
# grad_norm depend on the weight-sync and optimizer paths.
REQUIRED_PAPER_COLUMNS = tuple(column for column, key in PAPER_COLUMNS
                               if key and column not in ("weight_transfer_s", "grad_norm"))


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


def isoexec_imports(events_dir):
    """Native-arm processes that report an imported isoexec module: engine workers after model load and at each
    sleep, and every engine and trainer worker at placement. A stock run has none."""
    found, reported = [], 0
    for f in sorted(Path(events_dir).glob("*.jsonl")):
        for line in f.read_text().splitlines():
            if "isoexec_modules" not in line:
                continue
            r = json.loads(line)
            if r.get("event") in ("loaded_model", "engine_modules", "runtime_placement"):
                reported += 1
                if r.get("isoexec_modules"):
                    found.append(dict(file=f.name, event=r["event"], side=r.get("side"), modules=r["isoexec_modules"],
                                      examples=r.get("isoexec_examples")))
    return dict(records=reported, importing=found)


def loaded_models(events_dir, iso):
    """Every engine worker's loaded model, read after load by the observer: stock vLLM classes in the native arm,
    IsoExec's GLM binding in the IsoExec arm."""
    rows = [json.loads(line) for f in Path(events_dir).glob("*.jsonl") for line in f.read_text().splitlines()
            if '"loaded_model"' in line]
    rows = [r for r in rows if r.get("event") == "loaded_model"]
    package = "isoexec.models.glm5_3_flash"
    wrong = []
    for r in rows:
        providers = list(r.get("expert_providers") or {})
        if iso:
            ok = (str(r.get("model", "")).startswith("isoexec.runtimes.vllm.factory.") and r.get("package") == package
                  and providers and all(p.startswith(package + ".") for p in providers))
        else:
            ok = (str(r.get("model", "")).startswith("vllm.") and r.get("package") is None
                  and not r.get("worker_model_source") and providers and all(p.startswith("vllm.") for p in providers))
        ok = ok and r.get("isoexec_modules", 0 if iso else None) is not None and (iso or r["isoexec_modules"] == 0)
        if not ok:
            wrong.append({k: r.get(k) for k in ("rank", "model", "package", "expert_providers", "isoexec_modules")})
    return dict(workers=len(rows), models=sorted({str(r.get("model")) for r in rows}),
                programs=sorted({str(r.get("program")) for r in rows}), unexpected=wrong)


def prebuilt_compiles(path):
    """Kernels added to the prebuilt store while the arm ran (none when the swept store covered the run)."""
    before, after = path / "prebuilt-before.tsv", path / "prebuilt-after.tsv"
    if not before.is_file():
        return None
    if not after.is_file():
        return dict(error="prebuilt-after.tsv missing")
    names = lambda f: {line.split("\t")[0] for line in f.read_text().splitlines() if line}  # noqa: E731
    added = sorted(names(after) - names(before))
    by_kind = {}
    for name in added:
        by_kind[name.split("/")[0]] = by_kind.get(name.split("/")[0], 0) + 1
    return dict(files_added=len(added), by_top_directory=by_kind, examples=added[:20])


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
                sums_per_step=sorted({r.get("sums_per_step") for r in receipts}, key=str),
                elements=sorted({r.get("elements") for r in receipts}, key=str))


def read_arm(path, iso):
    """One arm's evidence. A recorded launch reads its steps from steps.jsonl (SkyRL's per-step tracker payload);
    coordinator.log then only cross-checks them, and any line it holds must agree. Older runs parse the log."""
    log_file = path / "coordinator.log"
    log = re.sub(r"\x1b\[[0-9;]*m", "", log_file.read_text(errors="replace")) if log_file.is_file() else ""
    rc = int((path / "rc.txt").read_text())
    input_file = path / "inputs.json"
    inputs = json.loads(input_file.read_bytes()) if input_file.is_file() else None
    if inputs is not None and not isinstance(inputs, dict):
        raise ValueError("Expected an object in inputs.json")
    profile = inputs.get("profile") if inputs else None
    # A launch of the recorded recipe (its inputs.json carries the code and runtime) must leave every record.
    recorded = bool(inputs and "code" in inputs)
    records = read_steps(path / "steps.jsonl") if recorded or (path / "steps.jsonl").is_file() else None
    if records is not None:
        times, gradients, components, lengths = from_records(records, profile == "bf16")
        source = "steps_jsonl"
        logged = re.findall(r"Rollout step metrics (\d+): ([^\r\n]*)", log, flags=re.MULTILINE)
        for step, payload in logged:
            row = records[int(step) - 1] if 0 < int(step) <= STEPS else {}
            if any(row.get(k) != v for k, v in json.loads(payload).items()):
                raise ValueError(f"Coordinator metrics for update {step} disagree with the step records")
    else:
        times, gradients, components, lengths, source = step_measurements(log, profile == "bf16")
    rows = audit_rows(log, records)
    # All step records exist only if the loop finished its last update; an older run's log must say so.
    finished = records is not None or "Training done!" in log
    approved = (rc == 0 and finished and len(times) == len(gradients) == len(rows) == STEPS
                and [r["step"] for r in rows] == list(range(1, STEPS + 1))
                and all(t > 0 for t in times)
                and all(0 <= r["different_tokens"] <= r["audited_tokens"] and r["audited_tokens"] > 0
                        and 0 <= r["mean_abs_diff_nats"] <= r["max_abs_diff_nats"] for r in rows))
    if iso:
        approved = approved and all(r["different_tokens"] == r["mean_abs_diff_nats"] == r["max_abs_diff_nats"] == 0
                                    for r in rows)
    events, observed = check(path / "events")
    models = loaded_models(path / "events", iso)
    imports = None if iso else isoexec_imports(path / "events")
    table = paper_rows(records) if records is not None else None
    missing = missing_paper_columns(table) if table is not None else None
    if recorded:
        cluster = json.loads((path / "cluster.json").read_bytes())
        config = json.loads((path / "resolved-config.json").read_bytes())
        engines = inputs["deployment"]["engine"]
        approved = (approved and not inputs.get("problems") and not cluster.get("problems")
                    and models["workers"] == engines["count"] * engines["tp"] and not models["unexpected"]
                    and not missing and (iso or not imports["importing"]))
    else:
        cluster = config = None
    ep_sum = ep_gradient_sum(path, iso)
    if recorded and profile != "fp8-control":
        # Every IsoExec trainer rank (the colocated trainer holds every GPU) resolved the per-step EP sum the
        # launcher requires; the native arm ran none.
        world = inputs["deployment"]["nodes"] * inputs["deployment"]["gpus_per_node"]
        approved = approved and (ep_sum["mode"] == "per_step" and ep_sum["ranks"] == world if iso
                                 else ep_sum["ranks"] == 0)
    placement = None
    if profile in ("bf16", "bf16-smoke"):
        try:
            placement = dict(verified=True, **actual_placement(path / "events", inputs["deployment"]))
        except (OSError, ValueError, KeyError) as exc:
            placement = dict(verified=False, error=str(exc))
        approved = approved and all(len(v) == STEPS and all(t > 0 for t in v) for v in components.values())
    workload = None
    if lengths and len(lengths) == len(rows) and all(r is not None for r in lengths):
        for row, measured in zip(rows, lengths, strict=True):
            row.update(measured)
        tokens = sum(r["generated_response_tokens"] for r in rows[1:])
        samples = sum(r["returned_responses"] for r in rows[1:])
        if profile == "bf16":
            settings = inputs["settings"]
            expected = count(settings["train_batch_size"], "train batch size") * count(
                settings["samples_per_prompt"], "samples per prompt")
            limit = count(settings["max_generate_length"], "response length limit")
            approved = (approved and expected > 0 and limit > 0 and all(
                r["returned_responses"] == expected and r["generated_response_tokens"] <= expected * limit
                and (r["max_response_tokens"] is None or r["max_response_tokens"] <= limit)
                and r["audited_tokens"] <= r["generated_response_tokens"] for r in rows))
        if approved and len(components["generate"]) == STEPS and sum(components["generate"][1:]) > 0:
            workload = dict(generated_response_tokens=tokens, returned_responses=samples,
                            mean_generated_tokens_per_step=tokens / (STEPS - 1),
                            mean_tokens_per_response=tokens / samples,
                            generated_response_tokens_per_generate_second=tokens / sum(components["generate"][1:]))
    series = {"step": times, **components}
    for i, row in enumerate(rows):
        row["timing_seconds"] = {key: values[i] for key, values in series.items() if len(values) == STEPS}
    mean_seconds = {key: statistics.mean(values[1:]) for key, values in series.items() if len(values) == STEPS}
    backend = set()
    for f in (path / "logs").glob("infra-*.log"):
        with f.open(errors="replace") as stream:
            for line in stream:
                found = re.search(r"Using ([A-Za-z0-9_]+) MoE backend", line)
                if found:
                    backend.add(found[1])
    return dict(exit_code=rc, complete_steps=approved, observed_fast_paths=observed,
                steps=rows, step_seconds=times, grad_norm=gradients, runtime_events=events, runtime_placement=placement,
                paper_table=table, missing_paper_columns=missing, native_isoexec_imports=imports,
                loaded_models=models, ep_gradient_sum=ep_sum,
                prebuilt_compiles=prebuilt_compiles(path), cold_start_compiles=cold_start_compiles(path / "load-timers"),
                resolved_config=config,
                hosts=sorted(n["host"] for n in cluster["nodes"]) if cluster else None,
                metrics_source=source, generated_workload=workload,
                mean_seconds=mean_seconds,
                inputs=inputs, step_components_seconds=components, rollout_moe_backends=sorted(backend),
                audited_response_tokens_per_step_second=(
                    sum(r["audited_tokens"] for r in rows[1:]) / sum(times[1:]) if approved else None),
                median_step_seconds=statistics.median(times[1:]) if approved else None,
                mean_step_seconds=statistics.mean(times[1:]) if approved else None)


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


def environment_checks(a, b, native, iso):
    """The two arms ran one code revision, runtime, checkpoint and host set (recorded launches only)."""
    ra, rb = a["runtime"], b["runtime"]
    checks = dict(
        entry=a.get("entry_sha256") == b.get("entry_sha256"),
        deployment_file=a.get("deployment_sha256") == b.get("deployment_sha256"),
        checkpoint_manifest=bool(a.get("checkpoint")) and (a["checkpoint"] or {}).get("manifest_sha256")
        == (b.get("checkpoint") or {}).get("manifest_sha256"),
        isoexec_commit=a["code"]["isoexec"].get("commit") == b["code"]["isoexec"].get("commit"),
        skyrl_commit=a["code"]["skyrl"].get("commit") == b["code"]["skyrl"].get("commit"),
        runtime=all(ra.get(k) == rb.get(k) for k in ("packages", "python", "torch", "torch_cuda", "nccl", "cudnn",
                                                      "vllm_cumem_allocator", "nvcc", "driver")),
        hosts=native.get("hosts") is not None and native.get("hosts") == iso.get("hosts"),
    )
    differences = config_differences(native["resolved_config"], iso["resolved_config"])
    checks["configuration"] = all(d["justification"] for d in differences)
    return checks, differences


def means(rows, column):
    values = [r[column] for r in rows[1:] if isinstance(r.get(column), (int, float))]
    return statistics.mean(values) if len(values) == STEPS - 1 else None


def paper_summary(native, iso):
    if not native.get("paper_table") or not iso.get("paper_table"):
        return None
    summary = {}
    for column, _ in PAPER_COLUMNS:
        a, b = means(native["paper_table"], column), means(iso["paper_table"], column)
        summary[column] = dict(native_mean=a, isoexec_mean=b,
                               iso_over_native=b / a if a and b is not None else None)
    return summary


def compare(root, required_profile=None):
    arms = {}
    for arm in ("native", "isoexec"):
        try:
            arms[arm] = read_arm(root / arm, arm == "isoexec")
        except (OSError, ValueError, TypeError, KeyError, AssertionError) as exc:
            arms[arm] = dict(complete_steps=False, observed_fast_paths=False, error=str(exc))
    valid = all(r["complete_steps"] and r["observed_fast_paths"] for r in arms.values())
    valid = valid and all(r.get("runtime_placement") is None or r["runtime_placement"]["verified"] for r in arms.values())
    native, iso = arms["native"], arms["isoexec"]
    manifests = [arm.get("inputs") for arm in (native, iso)]
    profiles = [m.get("profile") if m else None for m in manifests]
    # Historical FP8-control runs predate input manifests. They still get their measured ratio.
    profile = profiles[0] if profiles[0] == profiles[1] else "mismatched"
    same_inputs = None
    input_checks = config_diff = None
    if any(manifests):
        same_inputs = all(manifests) and profile != "mismatched"
        if same_inputs:
            a, b = manifests
            keys = ("deployment", "settings", "data_sha256", "launcher_sha256")
            same_inputs = all(a.get(k) is not None and a.get(k) == b.get(k) for k in keys)
            if profile in ("bf16", "bf16-smoke"):
                same_inputs = (same_inputs and a.get("model_index_sha256") == b.get("model_index_sha256") == BF16_INDEX
                               and a.get("model_config_sha256") is not None and a.get("model_config_sha256") == b.get("model_config_sha256"))
            if same_inputs and ("code" in a or "code" in b):
                if "code" in a and "code" in b and native.get("resolved_config") and iso.get("resolved_config"):
                    input_checks, config_diff = environment_checks(a, b, native, iso)
                    same_inputs = all(input_checks.values())
                else:
                    same_inputs = False
        valid = valid and same_inputs
    valid = valid and (required_profile is None or required_profile == profile)
    ratios, targets = {}, {}
    paired_steps = []
    if valid:
        def compare_time(name, a, b):
            if len(a) != STEPS or len(b) != STEPS or not all(t > 0 for t in (*a, *b)):
                return
            # Strict decimal comparison distinguishes exactly 10 percent from a pass
            # even when the binary float quotient rounds to a neighboring value.
            iso_total = sum(Decimal(str(v)) for v in a[1:])
            native_total = sum(Decimal(str(v)) for v in b[1:])
            ratios[name] = float(iso_total / native_total)
            targets[name] = iso_total * 10 < native_total * 11
        compare_time("step", iso["step_seconds"], native["step_seconds"])
        for k in ("generate", "policy_train"):
            compare_time(k, iso["step_components_seconds"][k], native["step_components_seconds"][k])
        for i in range(1, STEPS):
            iso_step, native_step = iso["steps"][i], native["steps"][i]
            by_phase = {name: iso_step["timing_seconds"][name] / native_step["timing_seconds"][name]
                        for name in ratios}
            paired = dict(step=i + 1, iso_over_native_time=by_phase)
            if "generated_response_tokens" in iso_step and "generated_response_tokens" in native_step:
                a, b = iso_step["generated_response_tokens"], native_step["generated_response_tokens"]
                paired.update(iso_generated_response_tokens=a, native_generated_response_tokens=b,
                              generated_response_token_difference=a-b)
            paired_steps.append(paired)
    median_ratio = iso["median_step_seconds"] / native["median_step_seconds"] if valid else None
    target = len(targets) == 3 and all(targets.values()) if valid and profile == "bf16" else None
    declared = (manifests[0] or manifests[1] or {}).get("deployment") or {}
    return dict(model="GLM-5.3-Flash", nodes=declared.get("nodes", 4), gpus_per_node=declared.get("gpus_per_node", 8), profile=profile, required_profile=required_profile,
                same_comparison_inputs=same_inputs, valid_measurement=bool(valid), measured_steps=[2, STEPS],
                iso_over_native_time=ratios.get("step"), iso_over_native_median=median_ratio,
                iso_over_native_generate_time=ratios.get("generate"),
                iso_over_native_policy_train_time=ratios.get("policy_train"),
                paired_steps=paired_steps, paper_means=paper_summary(native, iso),
                input_checks=input_checks, config_differences=config_diff,
                performance_target_checks=targets if valid and profile == "bf16" else None,
                performance_target_met=target, accepted=bool(valid and target is not False), **arms)


TABLE = (("Step", "step"), ("Step s", "step_s"), ("Step s w/o logprob fwd", "step_without_logprob_forward_s"),
         ("Generate s", "generate_s"), ("Logprob fwd s", "logprob_forward_s"), ("Fwd/bwd s", "forward_backward_s"),
         ("Optimizer s", "optimizer_s"), ("Weight sync s", "weight_sync_s"), ("Generated tokens", "generated_tokens"),
         ("Resp. max", "response_length_max"), ("Resp. p50", "response_length_p50"),
         ("Resp. p90", "response_length_p90"), ("At cap", "responses_at_length_cap"),
         ("Gen tok/s", "generate_tokens_per_s"), ("Train tok/s", "train_tokens_per_s"), ("Reward", "reward"),
         ("Max abs logprob diff", "logprob_max_abs_diff"), ("Differing tokens", "differing_tokens"),
         ("Audited tokens", "audited_tokens"))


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
        lines = ["| Arm | " + " | ".join(title for title, _ in TABLE) + " |",
                 "| --- |" + " ---: |" * len(TABLE)]
        lines += ["| " + r["arm"] + " | " + " | ".join(cell(r.get(key)) for _, key in TABLE) + " |" for r in rows]
        summary = result.get("paper_means") or {}
        for label, field in ((f"native mean 2-{STEPS}", "native_mean"), (f"isoexec mean 2-{STEPS}", "isoexec_mean"),
                             ("IsoExec / native", "iso_over_native")):
            lines.append(f"| {label} | | " + " | ".join(cell((summary.get(key) or {}).get(field)) for _, key in TABLE[1:])
                         + " |")
        lines.append("")
        lines.append("EP gradient sum of the router and shared experts: " + "; ".join(
            f"{arm} {(result[arm].get('ep_gradient_sum') or {}).get('mode')} "
            f"({(result[arm].get('ep_gradient_sum') or {}).get('ranks')} rank receipts)" for arm in ("native", "isoexec")))
        Path(markdown_path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("comparison", type=Path, nargs="?")
    parser.add_argument("--require-profile", choices=("bf16", "bf16-smoke", "fp8-control"))
    parser.add_argument("--csv", type=Path, help="write the per-step table of both arms as CSV")
    parser.add_argument("--markdown", type=Path, help="write the per-step table of both arms as Markdown")
    parser.add_argument("--diff-configs", nargs=2, type=Path, metavar=("NATIVE", "ISOEXEC"),
                        help="list the differences of two resolved configurations and exit (1: one is unexplained)")
    args = parser.parse_args()
    if args.diff_configs:
        found = config_differences(*(json.loads(p.read_bytes()) for p in args.diff_configs))
        print(json.dumps(found, indent=2, default=str))
        raise SystemExit(0 if all(d["justification"] for d in found) else 1)
    if args.comparison is None:
        parser.error("give the comparison's RUN_ROOT")
    result = compare(args.comparison, args.require_profile)
    write_tables(result, args.csv, args.markdown)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["accepted"] else 1)
