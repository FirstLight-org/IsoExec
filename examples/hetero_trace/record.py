#!/usr/bin/env python3
"""Engine side: a batched, sampled rollout through vLLM, recorded as a trace bundle (``bundle.py``).

vLLM is called directly (``AsyncEngineArgs`` -> ``AsyncLLM`` in this process, vLLM's ``mp`` executor for TP
workers, no HTTP front end, no RL framework, no Ray), as the parallelism-matrix harness's ``infer_vllm.py``
does. Every (prompt, sample) pair is one request with ``logprobs=0`` (the sampled token's logprob alone),
its own seed (``--seed`` + sequence index) and ``--temperature``; all requests are submitted at once and
vLLM runs ``--max-num-seqs`` of them concurrently.

- **Enabled** (``ISOEXEC_OP_CLASS`` set in the shell): the engine arguments go through
  ``isoexec.runtimes.vllm.registration.register_native``. Writes the bundle and ``timing.json``.
- **Native**: IsoExec unimportable (``isolation``), the same arguments to stock vLLM, the same requests.
  Writes ``timing.json`` only: the "inference vs native" number. Native samples its own tokens, so the two
  runs generate different text; compare ``tokens_per_s`` and ``decode_step``, or pass ``--ignore-eos`` to
  both so every request generates exactly ``--max-tokens`` tokens.

How the selected-token logprob reaches this process, and why the recorded value is the engine's fp32:
the worker's sampler output carries it as an fp32 GPU tensor (under IsoExec: the vocab-parallel sampling
head ``ops.logprobs.shard_sample`` for plain temperature-0/1 steps, else the hooked
``compute_token_logprobs`` gather over ``integration.full_logprobs``; both are the op class's log-softmax
recipe). vLLM moves it to the front end as a float32 numpy array (``LogprobsTensors.tolists``, raw bytes
through msgpack), ``LogprobsProcessor`` widens each value to a Python float (``ndarray.tolist()``, exact) and
stores it in ``Logprob.logprob``; ``bundle.exact_fp32`` narrows it back and refuses a value that is not an
fp32. The run also refuses to write a bundle when a worker scored any step with vLLM's own kernel
(``check_logprob_path``).

The recorded logprob is of the raw distribution (``logprobs_mode="raw_logprobs"``, scoring temperature 1.0)
whatever ``--temperature`` draws the token with; the trainer scores at temperature 1.0.

    record.py --mode enabled --model CKPT --prompts prompts.jsonl --out BUNDLE [--tp 1] [--max-num-seqs 64]
    record.py --mode native  --model CKPT --prompts prompts.jsonl --out DIR    (same workload arguments)
    record.py ... --check-only     CPU: resolve the environment and the engine arguments, start nothing
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bundle  # noqa: E402
import isolation  # noqa: E402

CUDAGRAPH_MODE = "FULL_AND_PIECEWISE"
ENGINE_SEED = 0
WARMUP_SEED_OFFSET = 1 << 30


# ------------------------------------------------------------------------------ pure helpers (CPU) ----

def load_prompts(path: Path, vocab: int) -> list[list[int]]:
    """One JSON object per line with ``prompt_ids`` (``make_prompts.py`` writes them)."""
    prompts = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        ids = json.loads(line).get("prompt_ids")
        if not isinstance(ids, list) or not ids or any(type(t) is not int or not 0 <= t < vocab for t in ids):
            raise ValueError(f"{path}:{number}: prompt_ids must be nonempty token ids in the model vocabulary")
        prompts.append(ids)
    if not prompts:
        raise ValueError(f"{path}: no prompts")
    return prompts


def stop_token_ids(model_path: str) -> list[int]:
    """The checkpoint's generation_config EOS ids (vLLM stops at the tokenizer's EOS by itself)."""
    file = Path(model_path) / "generation_config.json"
    eos = json.loads(file.read_text()).get("eos_token_id") if file.is_file() else None
    return sorted({int(i) for i in (eos if isinstance(eos, list) else [eos]) if i is not None})


def base_kwargs(args, max_model_len: int) -> dict:
    """Plain vLLM arguments, the same for both modes (the harness's ``engine_args.base_kwargs`` with the
    batch size and model length of this run)."""
    return {
        "model": args.model, "tokenizer": args.model, "dtype": "bfloat16", "seed": ENGINE_SEED,
        "tensor_parallel_size": args.tp, "max_model_len": max_model_len, "max_num_seqs": args.max_num_seqs,
        "enable_prefix_caching": False, "gpu_memory_utilization": args.gpu_memory_utilization,
        "language_model_only": True, "generation_config": "vllm", "distributed_executor_backend": "mp",
    }


def engine_kwargs(args, max_model_len: int) -> dict:
    kwargs = base_kwargs(args, max_model_len)
    if args.mode == "native":
        if args.native_compile == "mode0":
            kwargs["compilation_config"] = {"mode": 0, "cudagraph_mode": CUDAGRAPH_MODE}
        return kwargs
    from isoexec.integrations.verl.model import source_config  # host-independent: reads config.json only
    from isoexec.runtimes.vllm.registration import register_native

    source, raw = source_config(args.model)
    return register_native(source, raw, checkpoint=args.model, engine_kwargs=kwargs, score_temperature=1.0,
                           cudagraph_mode=CUDAGRAPH_MODE)


def jsonable(value):
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


def percentile(ordered: list[float], q: float) -> float:
    return ordered[min(len(ordered) - 1, int(len(ordered) * q))]


def timing_summary(results: list[dict], wall: float) -> dict:
    """Throughput of one generation phase and the per-output arrival period. ``stamps`` of a request are
    ``(perf_counter, tokens so far)`` at submission and at every output; the first interval holds queueing
    and prefill, every later one is one engine decode step of the batch the request ran in."""
    first, gaps = [], []
    for result in results:
        stamps = result["stamps"]
        per = [(t1 - t0) / (n1 - n0) for (t0, n0), (t1, n1) in zip(stamps, stamps[1:]) if n1 > n0]
        first.extend(per[:1])
        gaps.extend(per[1:])
    tokens = sum(len(r["ids"]) for r in results)
    summary = {"requests": len(results), "generated_tokens": tokens, "generate_wall_s": wall,
               "tokens_per_s": tokens / wall if wall > 0 else None,
               "finish_reasons": {r: sum(1 for x in results if x["finish_reason"] == r) for r in bundle.FINISH_REASONS},
               "generated_tokens_per_request": {"min": min(len(r["ids"]) for r in results),
                                                "median": statistics.median(len(r["ids"]) for r in results),
                                                "max": max(len(r["ids"]) for r in results)}}
    if first:
        summary["first_token_s"] = {"median": statistics.median(first), "max": max(first)}
    if len(gaps) >= 3:
        ordered = sorted(gaps)
        summary["decode_step"] = {"outputs": len(gaps), "median_s": statistics.median(ordered),
                                  "mean_s": statistics.fmean(ordered), "p10_s": percentile(ordered, 0.10),
                                  "p90_s": percentile(ordered, 0.90)}
    return summary


def counter_delta(after: dict, before: dict) -> dict:
    return {group: {k: v - before.get(group, {}).get(k, 0) for k, v in values.items() if type(v) is int}
            for group, values in after.items()}


def check_logprob_path(deltas: list[dict]) -> list[str]:
    """Problems that mean a recorded logprob may not be the op class's recipe (empty: none).

    Over the timed phase, on every worker: no step scored by vLLM's own kernel (``v2_gather.incumbent`` /
    ``partial``) and no decline of IsoExec's producer; and over all workers at least one step served by
    the sampling head or the hooked gather.
    """
    problems = []
    served = 0
    for index, d in enumerate(deltas):
        gather, head, producer = d.get("v2_gather", {}), d.get("shard_head", {}), d.get("logprobs", {})
        served += head.get("served", 0) + gather.get("rowinv_owned", 0)
        if gather.get("incumbent", 0) or gather.get("partial", 0):
            problems.append(f"worker {index}: {gather.get('incumbent', 0)} incumbent and {gather.get('partial', 0)} "
                            f"partial steps were scored by vLLM's own logprob kernel")
        if producer.get("declined", 0):
            problems.append(f"worker {index}: IsoExec's logprobs producer declined {producer['declined']} calls")
    if served < 1:
        problems.append("no step was scored by IsoExec's producer (sampling head or hooked gather) on any worker")
    return problems


# ------------------------------------------------------------------------------ worker probe ---------

def _probe(self, enabled=False):
    """Identity and logprob-path counters of one engine worker (runs on every worker)."""
    import os
    import socket
    import sys

    import torch

    getter = getattr(self, "get_model", None)
    model = getter() if callable(getter) else self.model_runner.get_model()
    report = {
        "host": socket.gethostname(), "pid": os.getpid(), "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "model_type": f"{type(model).__module__}.{type(model).__qualname__}",
        "isoexec_module_count": sum(1 for m in sys.modules if m == "isoexec" or m.startswith("isoexec.")),
    }
    if enabled:
        import isoexec
        from isoexec.ops import _op_class
        from isoexec.ops.logprobs import integration as logprobs_integration
        from isoexec.runtimes.vllm import vllm_patches as patches

        report.update(
            isoexec_file=isoexec.__file__, record=_op_class.record(), side_record=_op_class.side_record(),
            counters={"logprobs": logprobs_integration.stats(), "v2_gather": dict(patches._V2_STATE),
                      "shard_head": dict(patches._SHARD_STATE), "fused_sampler": dict(patches._FUSED_STATE["v2"])},
            shard_head_last_decline=patches._SHARD_STATE["reason"],
            env={k: v for k, v in sorted(os.environ.items()) if k.startswith(("ISOEXEC", "VLLM_"))})
    return report


def resolved_config(vllm_config) -> dict:
    par, comp, model = vllm_config.parallel_config, vllm_config.compilation_config, vllm_config.model_config
    names = ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size", "enable_expert_parallel",
             "prefill_context_parallel_size", "decode_context_parallel_size", "distributed_executor_backend",
             "world_size")
    return {
        "parallel": {n: getattr(par, n, None) for n in names},
        "use_v2_model_runner": getattr(vllm_config, "use_v2_model_runner", None),
        "compilation": {"mode": str(getattr(comp, "mode", None)), "cudagraph_mode": str(getattr(comp, "cudagraph_mode", None)),
                        "cudagraph_capture_sizes": getattr(comp, "cudagraph_capture_sizes", None)},
        "model": {"architectures": getattr(model.hf_config, "architectures", None), "max_model_len": model.max_model_len,
                  "logprobs_mode": str(getattr(model, "logprobs_mode", None)), "dtype": str(model.dtype)},
        "cache": {"enable_prefix_caching": vllm_config.cache_config.enable_prefix_caching},
        "scheduler": {"enable_chunked_prefill": getattr(vllm_config.scheduler_config, "enable_chunked_prefill", None),
                      "max_num_batched_tokens": vllm_config.scheduler_config.max_num_batched_tokens,
                      "max_num_seqs": vllm_config.scheduler_config.max_num_seqs},
        "attention_backend": str(getattr(getattr(vllm_config, "attention_config", None), "backend", None)),
    }


# ------------------------------------------------------------------------------ generation -----------

async def generate_one(engine, request_id: str, prompt_ids: list[int], params) -> dict:
    """One request: its sampled tokens, each one's logprob as vLLM hands it over, and arrival stamps."""
    from vllm.inputs import TokensPrompt

    ids: list[int] = []
    logprobs: list[float] = []
    stamps = [(time.perf_counter(), 0)]
    last = None
    async for output in engine.generate(TokensPrompt(prompt_token_ids=prompt_ids), params, request_id=request_id):
        completion = output.outputs[0]
        new = [int(t) for t in completion.token_ids]
        if new:
            entries = completion.logprobs
            if entries is None or len(entries) != len(new):
                raise RuntimeError(f"{request_id}: {len(new)} new tokens with "
                                   f"{None if entries is None else len(entries)} logprob entries")
            for token, entry in zip(new, entries):
                if len(entry) != 1 or token not in entry:
                    raise RuntimeError(f"{request_id}: logprobs=0 must return the sampled token alone, got "
                                       f"{sorted(entry)[:4]} for token {token}")
                logprobs.append(entry[token].logprob)
            ids.extend(new)
            stamps.append((time.perf_counter(), len(ids)))
        last = output
    if last is None or not last.finished:
        raise RuntimeError(f"{request_id}: generation did not finish")
    completion = last.outputs[0]
    if completion.finish_reason not in bundle.FINISH_REASONS or not ids:
        raise RuntimeError(f"{request_id}: finished with {completion.finish_reason!r} "
                           f"({completion.stop_reason!r}) after {len(ids)} tokens")
    return {"ids": ids, "logprobs": logprobs, "stamps": stamps, "finish_reason": completion.finish_reason}


async def generate_all(engine, tag: str, sequences: list[tuple[int, int]], prompts: list[list[int]], args,
                       stops: list[int], *, max_tokens: int, seed_base: int) -> tuple[list[dict], float]:
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    def params(index: int):
        return SamplingParams(n=1, temperature=args.temperature, max_tokens=max_tokens, logprobs=0,
                              seed=seed_base + index, ignore_eos=args.ignore_eos,
                              stop_token_ids=[] if args.ignore_eos else stops, detokenize=False,
                              output_kind=RequestOutputKind.DELTA)

    start = time.perf_counter()
    results = await asyncio.gather(*(generate_one(engine, f"ht-{tag}-{index}", prompts[prompt], params(index))
                                     for index, (prompt, _) in enumerate(sequences)))
    return list(results), time.perf_counter() - start


async def run(args) -> int:
    enabled = args.mode == "enabled"
    out = Path(args.out)
    if (out / bundle.MANIFEST).exists() or (out / "timing.json").exists():
        sys.exit(f"{out} already holds a result; every run writes a fresh directory")
    isolation.assert_native_clean("engine driver (start)")
    config = json.loads((Path(args.model) / "config.json").read_text())
    vocab = (config.get("text_config") or config)["vocab_size"]
    prompts = load_prompts(args.prompts, vocab)
    sequences = [(p, s) for p in range(len(prompts)) for s in range(args.samples_per_prompt)]
    stops = stop_token_ids(args.model)
    max_model_len = args.max_model_len or max(len(p) for p in prompts) + args.max_tokens
    kwargs = engine_kwargs(args, max_model_len)
    shown = {k: jsonable(v) for k, v in sorted(kwargs.items()) if k != "additional_config"}
    plan = {"mode": args.mode, "prompts": len(prompts), "samples_per_prompt": args.samples_per_prompt,
            "sequences": len(sequences), "max_tokens": args.max_tokens, "max_model_len": max_model_len,
            "stop_token_ids": stops, "engine_kwargs": shown}
    print(json.dumps(plan, indent=1), flush=True)
    if enabled:
        import isoenv

        import isoexec

        isolation.assert_tree(isoexec.__file__, "engine driver")
        function_flags = isoenv.function_flags(os.environ)
        if os.environ.get("VLLM_PLUGINS") != "isoexec" or os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "1":
            raise RuntimeError("the Enabled process environment (isoenv.py) is not set")
    if args.check_only:
        print("check-only: environment and engine arguments resolve; no engine was started", flush=True)
        return 0
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("no GPU visible to the engine (CUDA_VISIBLE_DEVICES)")
    model_identity = bundle.model_identity(args.model) if enabled else None
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"  # callables over collective_rpc (the worker probe)
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.async_llm import AsyncLLM

    engine = None
    try:
        start = time.perf_counter()
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**kwargs), usage_context=UsageContext.ENGINE_CONTEXT)
        init_seconds = time.perf_counter() - start
        resolved = resolved_config(engine.vllm_config)
        if resolved["parallel"]["tensor_parallel_size"] != args.tp:
            raise RuntimeError(f"resolved TP {resolved['parallel']['tensor_parallel_size']} differs from --tp {args.tp}")
        if enabled and not resolved["use_v2_model_runner"]:
            raise RuntimeError("Enabled requires vLLM Model Runner V2")
        warmup = None
        if args.warmup_tokens:
            # Untimed: the same requests cut to a few tokens, so lazy kernel loads and JIT are not in the timing.
            _, seconds = await generate_all(engine, "w", sequences, prompts, args, stops,
                                            max_tokens=min(args.warmup_tokens, args.max_tokens),
                                            seed_base=args.seed + WARMUP_SEED_OFFSET)
            warmup = {"max_tokens": min(args.warmup_tokens, args.max_tokens), "wall_s": seconds}
        before = await engine.collective_rpc(_probe, args=(enabled,))
        results, wall = await generate_all(engine, "g", sequences, prompts, args, stops, max_tokens=args.max_tokens,
                                           seed_base=args.seed)
        after = await engine.collective_rpc(_probe, args=(enabled,))
    finally:
        if engine is not None:
            engine.shutdown()

    workers = [{k: v for k, v in w.items() if k not in ("counters", "record", "side_record", "env")} for w in after]
    timing = {
        "kind": "engine", "mode": args.mode, **isolation.host(), "model": Path(args.model).resolve().name,
        "devices": sorted({w["device"] for w in after}), "tp": args.tp, "max_num_seqs": args.max_num_seqs,
        "prompts": len(prompts), "samples_per_prompt": args.samples_per_prompt, "max_tokens": args.max_tokens,
        "temperature": args.temperature, "ignore_eos": args.ignore_eos, "seed": args.seed,
        "prompt_tokens": sum(len(prompts[p]) for p, _ in sequences), **timing_summary(results, wall),
        "engine_init_s": init_seconds, "warmup": warmup, "engine_kwargs": shown, "resolved": resolved,
        "workers": workers, "isoexec_modules_in_workers": [w["isoexec_module_count"] for w in after],
    }
    if not enabled and (any(timing["isoexec_modules_in_workers"]) or isolation.isoexec_modules()):
        raise RuntimeError("isoexec modules are loaded in a Native run")
    out.mkdir(parents=True, exist_ok=True)
    if enabled:
        records = [w["record"] for w in after]
        if records[0] is None or any(r != records[0] for r in records):
            raise RuntimeError(f"the engine workers do not run one op class record: {records}")
        for w in after:
            isolation.assert_tree(w["isoexec_file"], f"engine worker {w['pid']}")
        by_pid = {w["pid"]: w["counters"] for w in before}
        deltas = [counter_delta(w["counters"], by_pid[w["pid"]]) for w in after]
        problems = check_logprob_path(deltas)
        timing["logprob_path"] = deltas
        if problems:
            (out / "timing.json").write_text(json.dumps(timing, indent=1, default=str))
            raise RuntimeError("no bundle written; " + "; ".join(problems))
        side = after[0]["side_record"]
        manifest = bundle.write(
            out, prompts=[prompts[p] for p, _ in sequences], generated=[r["ids"] for r in results],
            logprobs=[bundle.exact_fp32(r["logprobs"]) for r in results],
            finish=[r["finish_reason"] for r in results], prompt_index=[p for p, _ in sequences],
            manifest={
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": socket.gethostname(),
                "model": model_identity, "tokenizer": bundle.tokenizer_identity(args.model),
                "engine": {
                    "side": side["side"], "twin_side": side["twin_side"], "fell_back": side["fell_back"],
                    "op_class_record": records[0], "function_flags": function_flags,
                    "isoexec": isolation.git_identity(), "vllm_version": timing["versions"]["vllm"],
                    "versions": timing["versions"], "parallelism": resolved["parallel"], "resolved": resolved,
                    "devices": timing["devices"], "workers": workers, "logprob_path": deltas,
                    "shard_head_last_decline": [w["shard_head_last_decline"] for w in after],
                    "env": after[0]["env"],
                },
                "sampling": {
                    "temperature": args.temperature, "top_p": 1.0, "top_k": 0, "logprobs": 0,
                    "logprobs_mode": resolved["model"]["logprobs_mode"], "score_temperature": 1.0,
                    "seed": "seed_base + sequence index", "seed_base": args.seed, "max_tokens": args.max_tokens,
                    "ignore_eos": args.ignore_eos, "stop_token_ids": [] if args.ignore_eos else stops,
                    "max_num_seqs": args.max_num_seqs,
                },
                "counts": {"prompts": len(prompts), "samples_per_prompt": args.samples_per_prompt},
                "prompts_file": {"name": Path(args.prompts).name, "sha256": bundle.sha256_file(args.prompts)},
            })
        timing["bundle"] = {"manifest_sha256": bundle.manifest_sha256(out), "counts": manifest["counts"]}
    (out / "timing.json").write_text(json.dumps(timing, indent=1, default=str))
    print(json.dumps({k: timing[k] for k in ("mode", "requests", "generated_tokens", "generate_wall_s", "tokens_per_s",
                                             "decode_step", "finish_reasons") if k in timing}, indent=1), flush=True)
    print(f"wrote {out}", flush=True)
    return 0


def launch(args, argv: list[str]) -> int:
    """CPU: resolve the mode's environment, then become the GPU process."""
    iso_env = None
    if args.mode == "enabled":
        if not os.environ.get("ISOEXEC_OP_CLASS"):
            sys.exit("Enabled records under the heterogeneous op class: set ISOEXEC_OP_CLASS (sm90_100 on Hopper, "
                     "sm100_90 on Blackwell) and ISOEXEC_PIK_LEAVES in the shell (README.md)")
        iso_env = isolation.enabled_setup(args.model)["env"]
    env = isolation.launch_env(args.mode, iso_env)
    if args.check_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        isolation.require_gpus(args.tp)
    os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *argv], env)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=isolation.MODES)
    parser.add_argument("--model", required=True, help="checkpoint directory")
    parser.add_argument("--prompts", type=Path, required=True, help="JSONL with prompt_ids (make_prompts.py)")
    parser.add_argument("--out", required=True, help="fresh directory: the bundle (Enabled) and timing.json")
    parser.add_argument("--samples-per-prompt", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0, help="request i samples with seed + i")
    parser.add_argument("--ignore-eos", action="store_true", help="every request generates exactly --max-tokens")
    parser.add_argument("--max-num-seqs", type=int, default=64, help="concurrent requests in the engine")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=0, help="default: longest prompt + --max-tokens")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--warmup-tokens", type=int, default=8, help="untimed warmup pass length; 0 disables it")
    parser.add_argument("--native-compile", default="default", choices=("default", "mode0"),
                        help="Native only: vLLM's default compilation, or mode 0 with the Enabled CUDA graph mode")
    parser.add_argument("--check-only", action="store_true", help="CPU checks only; start no engine")
    args = parser.parse_args(argv)
    if os.environ.get(isolation.STAGE_ENV) != "run":
        return launch(args, sys.argv[1:] if argv is None else argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
