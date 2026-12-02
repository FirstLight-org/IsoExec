"""Time four-card GLM GSM8K generate through SkyRL's HTTP data plane."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
import json
import math
import multiprocessing
import os
import signal
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic_ns, perf_counter

from bench_glm53_bf16_rollout import CAPTURE, DEPLOYMENT, RELEASE_INDEX, configure_arm, engine_kwargs, verify_model


SLICE_INDEX = "e4ed5b06a397c1c6d03d3663bc8ee8b5517e1d66aa6d3151dc524ae0058782c8"
SLICE_CONFIG = "5b4c60fbd91718acff3bf11232a3c50ae4bac2174c530238c218bf9ef1410ae5"
SLICE_RECEIPT = "246632f2af163941c3b194e8a878048a20e1611c90de64646aa0f3fc76ebd263"
SLICE_DEPLOYMENT = DEPLOYMENT.with_name("rollout_1x1_bf16_qualification.json")


def checkpoint_config(checkpoint, short):
    if not short:
        return verify_model(checkpoint)
    # Fixed official tensors were verified byte-for-byte at slice construction.
    # Check their manifest and the four physical shards before opening a server.
    for name, digest in (("config.json", SLICE_CONFIG), ("model.safetensors.index.json", SLICE_INDEX),
                         ("official-slice-receipt.json", SLICE_RECEIPT)):
        if sha256((checkpoint / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected four-layer official BF16 slice {name}")
    index = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())
    if not all((checkpoint / name).is_file() for name in set(index["weight_map"].values())):
        raise ValueError("missing physical BF16 slice shard")
    return json.loads((checkpoint / "config.json").read_bytes())


LOAD_DEPLOYMENT = Path(__file__).parent / "skyrl/glm53_four_layer_load.json"
LOAD_CACHE = 120 * 2**30


def server_args(arm, checkpoint, port, *, short=False, load=False, deployment=None, cache_bytes=None):
    raw = checkpoint_config(checkpoint, short)
    if load:
        kw = configure_arm(arm, checkpoint, raw, deployment=deployment or LOAD_DEPLOYMENT,
                           settings=dict(tensor_parallel_size=1, kv_cache_memory_bytes=cache_bytes or LOAD_CACHE))
    elif short:
        graph = dict(engine_kwargs(checkpoint)["compilation_config"], cudagraph_capture_sizes=[1, 2, 4],
                     max_cudagraph_capture_size=4)
        kw = configure_arm(arm, checkpoint, raw, deployment=deployment or SLICE_DEPLOYMENT,
                           settings=dict(tensor_parallel_size=1, max_num_seqs=4, max_num_batched_tokens=256,
                                         kv_cache_memory_bytes=2 * 2**30, gpu_memory_utilization=0.8,
                                         compilation_config=graph))
    else:
        kw = configure_arm(arm, checkpoint, raw)
    from skyrl.backends.skyrl_train.inference_servers.utils import build_frozen_vllm_cli_args
    from skyrl.train.config.config import InferenceEngineConfig

    # The serving-only control has no training worker or weight transfer.
    # The frozen-server builder supplies the production frontend defaults,
    # worker extension, vLLM generation config and native processed logprobs.
    cli = build_frozen_vllm_cli_args(str(checkpoint), InferenceEngineConfig(), seed=42)
    for name, value in kw.items():
        setattr(cli, name, value)
    cli.host, cli.port = "127.0.0.1", port
    return cli


def serve(args):
    os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    load = args.four_layer_load
    short = args.qualification_4layer_1gpu or load
    count = 1 if short else 4
    cli = server_args(args.arm, args.checkpoint, args.port, short=short, load=load, deployment=args.deployment, cache_bytes=args.load_cache_bytes)
    from skyrl.backends.skyrl_train.inference_servers.utils import VLLM_NEW_INFERENCE_WORKER_EXTENSION_CLS
    from skyrl.backends.skyrl_train.inference_servers.vllm_server_actor import _build_and_serve_vllm_server
    from vllm import AsyncEngineArgs
    import torch

    if torch.cuda.device_count() != count or any("B200" not in torch.cuda.get_device_name(i) for i in range(count)):
        raise ValueError(f"serving profile requires {count} visible B200 GPU(s)")
    engine = AsyncEngineArgs.from_cli_args(cli)
    cfg = engine.create_engine_config()
    parallel, cache = cfg.parallel_config, cfg.cache_config
    compilation, scheduler = cfg.compilation_config, cfg.scheduler_config
    resolved = {
        "tp": parallel.tensor_parallel_size,
        "ep": parallel.enable_expert_parallel,
        "cache_dtype": cache.cache_dtype,
        "cache_bytes_per_rank": cache.kv_cache_memory_bytes,
        "prefix_cache": cache.enable_prefix_caching,
        "mamba_cache_mode": cache.mamba_cache_mode,
        "mamba_state_layout": (cfg.additional_config.get("isoexec") or {}).get("mamba_state_layout"),
        "prefix_match_unit": cache.prefix_match_unit,
        "chunked_prefill": scheduler.enable_chunked_prefill,
        "max_num_seqs": scheduler.max_num_seqs,
        "max_num_batched_tokens": scheduler.max_num_batched_tokens,
        "max_model_len": cfg.model_config.max_model_len,
        "graph_mode": compilation.cudagraph_mode.name,
        "graph_sizes": list(compilation.cudagraph_capture_sizes),
        "logprobs_mode": cfg.model_config.logprobs_mode,
        "engine_seed": cfg.model_config.seed,
        "generation_config": cli.generation_config,
        "worker_extension": cli.worker_extension_cls,
        "devices": [str(torch.cuda.get_device_properties(i).uuid) for i in range(count)],
    }
    expect = dict(
        tp=count,
        ep=True,
        cache_dtype="bfloat16",
        cache_bytes_per_rank=(args.load_cache_bytes or LOAD_CACHE) if load else (2 if short else 12) * 2**30,
        prefix_cache=True,
        prefix_match_unit=64,
        chunked_prefill=True,
        max_num_seqs=4 if short and not load else 128,
        max_num_batched_tokens=256 if short and not load else 4096,
        max_model_len=2048,
        graph_mode="FULL_AND_PIECEWISE",
        graph_sizes=[1, 2, 4] if short and not load else CAPTURE,
        logprobs_mode="raw_logprobs" if args.arm == "isoexec" else "processed_logprobs",
        engine_seed=42,
        generation_config="vllm",
        worker_extension=VLLM_NEW_INFERENCE_WORKER_EXTENSION_CLS,
    )
    for name, value in expect.items():
        if resolved[name] != value:
            raise RuntimeError(f"unexpected {name}: {resolved[name]!r}, expected {value!r}")
    (args.output / "resolved.json").write_text(json.dumps(resolved, indent=2) + "\n")
    # Same coroutine used by VLLMServerActor._run_server, including
    # build_app, enable_scale_out and AsyncLLMEngine.from_engine_args.
    asyncio.run(_build_and_serve_vllm_server(cli))


def request_batch(rows, repeats, limit, model, version):
    from skyrl.backends.skyrl_train.inference_servers.engine_utils import get_sampling_params_for_backend
    from skyrl.train.config.config import SamplingParams
    from skyrl.train.generators.utils import build_vllm_cache_salt, prepare_generator_input

    # Prompts have already gone through GSM8K's tokenizer chat template.
    # Reuse the trainer's exact repeat ordering and sampling conversion.
    examples = [dict(prompt=r["ids"], uid=str(r["row"]), env_class="gsm8k", env_extras={}) for r in rows]
    sampling = get_sampling_params_for_backend("vllm", SamplingParams(max_generate_length=limit))
    expanded, _ = prepare_generator_input(examples, repeats, sampling, "gsm8k", "train", version)
    return dict(
        prompt_token_ids=expanded["prompts"], sampling_params=sampling, cache_salt=build_vllm_cache_salt(version, model)
    ), [{"row": int(t.instance_id), "repeat": t.repetition_id} for t in expanded["trajectory_ids"]]


async def wave(client, rows, repeats, limit, model, output, *, offered=None, greedy=False):
    request, trajectories = request_batch(rows, repeats, limit, model, client.weight_version)
    if greedy:
        request["sampling_params"]["temperature"] = 0.0
    sample_counts = {}
    if offered is not None:
        if not (len(rows) - 1) * repeats < offered <= len(trajectories):
            raise ValueError("offered requests must use every source prompt")
        # SkyRL orders repetitions by prompt. Only the last prompt may have fewer samples.
        if offered < len(trajectories):
            trajectories = trajectories[:offered]
            request["prompt_token_ids"] = request["prompt_token_ids"][:offered]
            sample_counts["samples_by_prompt"] = [repeats] * (len(rows) - 1) + [offered - (len(rows) - 1) * repeats]
    begin = monotonic_ns()
    result = await client.generate(request, model=model)
    end = monotonic_ns()
    elapsed = (end - begin) * 1e-9
    ids, logs = result["response_ids"], result["response_logprobs"]
    stops, texts = result["stop_reasons"], result["responses"]
    if logs is None or any(len(x) != len(trajectories) for x in (ids, logs, stops, texts)):
        raise RuntimeError("missing SkyRL completions or sampled-token log probabilities")
    lengths = [len(response) for response in ids]
    with output.open("x") as f:
        for loc, tokens, probs, reason, decoded in zip(trajectories, ids, logs, stops, texts, strict=True):
            if (
                not 0 < len(tokens) <= limit
                or len(tokens) != len(probs)
                or not all(map(math.isfinite, probs))
                or not reason
                or not isinstance(decoded, str)
            ):
                raise RuntimeError(f"incomplete sampled-token receipt at {loc}")
            print(json.dumps(dict(**loc, ids=tokens, logprobs=probs, finish=reason), separators=(",", ":")), file=f)
    generated = sum(lengths)
    return dict(
        seconds=elapsed,
        client_begin_ns=begin,
        client_end_ns=end,
        generated=generated,
        output_tok_s=generated / elapsed,
        lengths=lengths,
        finish=stops,
        row_indices=[r["row"] for r in rows],
        prompt_lengths=[len(r["ids"]) for r in rows],
        requests=len(ids),
        source_prompts=len(rows),
        samples_per_prompt=repeats,
        **sample_counts,
        offered_concurrency=len(ids),
        max_output_tokens=limit,
        cache_salt=request["cache_salt"],
        sampling_params=request["sampling_params"],
        trajectories=output.name,
    )


def free_local_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_router_worker(backend_url, port, log):
    # The standalone routing process has no model or CUDA workers.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from skyrl.backends.skyrl_train.inference_servers.utils import build_router_args
    from skyrl.backends.skyrl_train.inference_servers.vllm_router import _run_router_with_logging
    from skyrl.train.config.config import InferenceEngineConfig

    # SkyRL's existing launcher normally publishes the router on its Ray
    # node's routable address. This single-host runner keeps both listeners
    # on loopback and uses the exact same worker entrypoint and routing policy.
    cfg = InferenceEngineConfig(
        router_init_kwargs=dict(
            host="127.0.0.1", port=port, prometheus_host="127.0.0.1", prometheus_port=free_local_port()
        )
    )
    router_args = build_router_args(cfg, server_urls=[backend_url])
    _run_router_with_logging(router_args, str(log))


@asynccontextmanager
async def routed_backend(backend_url, output_dir, timeout):
    import aiohttp

    port = free_local_port()
    proxy_url = f"http://127.0.0.1:{port}"
    process = multiprocessing.get_context("spawn").Process(
        target=start_router_worker,
        args=(backend_url, port, output_dir / "router.log"),
        name="skyrl-vllm-router",
        daemon=True,
    )
    process.start()
    start = perf_counter()
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2)) as session:
            while True:
                if not process.is_alive():
                    raise RuntimeError(f"SkyRL router exited with {process.exitcode}")
                try:
                    async with session.get(proxy_url + "/health") as response:
                        if response.status == 200:
                            break
                except (aiohttp.ClientError, TimeoutError):
                    pass
                if perf_counter() - start > timeout:
                    raise TimeoutError(f"SkyRL router did not advertise healthy within {timeout}s")
                await asyncio.sleep(0.2)
        yield proxy_url
    finally:
        if process.is_alive():
            process.terminate()
        await asyncio.to_thread(process.join, 5)
        if process.is_alive():
            process.kill()
            await asyncio.to_thread(process.join)
        process.close()


async def measure(proxy_url, backend_url, model, rows, out, sizes, tokenizer, *, short=False, load_limit=0, load_waves=None, prefix_probe=False):
    from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import RemoteInferenceClient

    async with RemoteInferenceClient(
        proxy_url=proxy_url, server_urls=[backend_url], model_name=model, data_parallel_size=1, tokenizer=tokenizer
    ) as client:
        primary, repeats, limit = (4, 2, 4) if short and not load_limit else (128, 4, load_limit or 1024)
        warm = await wave(client, rows[64:64 + primary // repeats], repeats, 2 if short and not load_limit else 32,
                          model, out / "warmup-trajectories.jsonl")
        (out / "warmup.json").write_text(json.dumps(warm) + "\n")
        results = []
        with (out / "rounds.jsonl").open("x") as f:
            for size in ((128, 32, 64) if load_limit else (primary, 1, *sizes)):
                for r in range(1 if size == 1 else 2):
                    if load_waves and f"{size}/{r}" not in load_waves:
                        continue
                    await client.reset_prefix_cache()
                    prompts = rows[96:97] if size == 1 else rows[r * 32 : r * 32 + (size + repeats - 1) // repeats]
                    rec = await wave(
                        client, prompts, 1 if size == 1 else repeats, limit, model, out / f"bs{size}-r{r}-trajectories.jsonl",
                        offered=size,
                    )
                    rec.update(round=r)
                    if load_limit:
                        from skyrl_load_observations import wave_dispatch
                        rec.update(wave_dispatch(out / "events", rec["client_begin_ns"], rec["client_end_ns"]))
                    print(json.dumps(rec), file=f, flush=True)
                    print(f"SkyRL BS={size} round={r}, {rec['generated']} tokens in {rec['seconds']:.3f}s", flush=True)
                    if size == primary:
                        results.append(rec)
        if prefix_probe:
            from skyrl_glm_prefix_probe import qualify

            await qualify(client, wave, rows, model, out, alignment=64)
    return sum(r["generated"] for r in results) / sum(r["seconds"] for r in results) if results else None


async def run(args):
    import aiohttp
    from transformers import AutoTokenizer

    load = args.four_layer_load
    short = args.qualification_4layer_1gpu or load
    raw = checkpoint_config(args.checkpoint, short)
    if load and (args.batch_sizes or args.load_token_limit not in (32, 1024)):
        raise ValueError("four-layer load uses BS128/32/64 and a 32 or 1024 token cap")
    if short and args.batch_sizes:
        raise ValueError("the single-GPU qualification uses fixed BS4 and BS1")
    if len(set(args.batch_sizes)) != len(args.batch_sizes) or any(not 1 < n < 128 for n in args.batch_sizes):
        raise ValueError("additional offered batch sizes must be distinct integers from 2 to 127")
    rows = json.loads(args.inputs.read_bytes())["prompts"]
    if len(rows) != 100 or len({r["row"] for r in rows}) != 100 or any(not 0 < len(r["ids"]) <= 1024 for r in rows):
        raise ValueError("expected 100 distinct prepared GSM8K prompts of length 1..1024")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"serving result directory is not empty: {out}")
    if not args.port:
        args.port = free_local_port()
    url = f"http://127.0.0.1:{args.port}"
    cmd = [
        sys.executable,
        "-u",
        __file__,
        "serve",
        args.arm,
        "--checkpoint",
        str(args.checkpoint),
        "--output",
        str(out),
        "--port",
        str(args.port),
    ]
    if args.deployment is not None:
        cmd.extend(("--deployment", str(args.deployment.resolve())))
    if args.load_cache_bytes is not None:
        cmd.extend(("--load-cache-bytes", str(args.load_cache_bytes)))
    if load:
        cmd.append("--four-layer-load")
    elif short:
        cmd.append("--qualification-4layer-1gpu")
    meta = dict(
        scope=("four-layer one-B200 production load" if load else
               "four-layer one-B200 serving qualification" if short else "full-model four-B200 serving"),
        primary_batch=4 if short and not load else 128,
        arm=args.arm,
        checkpoint=str(args.checkpoint),
        checkpoint_index_sha256=SLICE_INDEX if short else RELEASE_INDEX,
        prompt_manifest_sha256=sha256(args.inputs.read_bytes()).hexdigest(),
        server_endpoint=url,
        router="SkyRL consistent_hash",
        engine_seed=42,
        request_seed=None,
        generate_path="/inference/v1/generate",
        launcher="skyrl VLLMServerActor shared serving implementation",
        timed="RemoteInferenceClient.generate including local tokenizer",
        isoexec_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True
        ).strip(),
    )
    if load:
        import isoexec
        meta["harness_commit"] = meta["isoexec_commit"]
        meta["isoexec_commit"] = subprocess.check_output(["git","rev-parse","HEAD"], cwd=Path(isoexec.__file__).parent, text=True).strip()
        meta.update(load_token_limit=args.load_token_limit, load_waves=args.load_waves, fixed_cache_bytes=args.load_cache_bytes or LOAD_CACHE,
                    policy_deployment_sha256=sha256((args.deployment or LOAD_DEPLOYMENT).read_bytes()).hexdigest(),
                    serving_argv=cmd, serving_argv_sha256=sha256(json.dumps(cmd, separators=(",", ":")).encode()).hexdigest())
    if args.skyrl_source:
        meta["skyrl_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.skyrl_source, text=True
        ).strip()
    (out / "inputs.json").write_text(json.dumps(meta, indent=2) + "\n")
    start = perf_counter()
    workers_dir = out / "loaded-workers"
    workers_dir.mkdir()
    observer = Path(__file__).resolve().parent / "skyrl/glm53_flash_observer"
    server_env = dict(os.environ, GLM_SERVING_MODELS=str(workers_dir.resolve()),
                      PYTHONPATH=os.pathsep.join((str(observer), os.environ.get("PYTHONPATH", ""))))
    if load or args.prefix_probe:
        (out / "events").mkdir()
        server_env.update(GLM_VLLM_EVENTS=str((out / "events").resolve()), GLM_LOAD_OBSERVER="1")
    supervisor = Path(__file__).resolve().parent / "skyrl/serving_process.py"
    server = subprocess.Popen([sys.executable, str(supervisor), "--parent", str(os.getpid()),
                               "--receipt", str(out / "server-shutdown.json"), "--", *cmd], env=server_env)
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as session:
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"SkyRL server exited before health with {server.returncode}")
                try:
                    async with session.get(url + "/health") as response:
                        if response.status == 200:
                            break
                except (aiohttp.ClientError, TimeoutError):
                    pass
                if perf_counter() - start > args.health_timeout:
                    raise TimeoutError(f"SkyRL health timed out after {args.health_timeout}s")
                await asyncio.sleep(1)
        from isoexec.models.glm5_3_flash.serving_receipt import verify

        workers = [json.loads(path.read_bytes()) for path in sorted(workers_dir.glob("rank-*.json"))]
        (out / "worker-models.json").write_text(json.dumps(workers, indent=2) + "\n")
        resolved = json.loads((out / "resolved.json").read_bytes())
        verify(workers, args.arm, raw, resolved["devices"], mamba_state_layout=resolved["mamba_state_layout"])
        if load:
            meta["resolved_sha256"] = sha256((out / "resolved.json").read_bytes()).hexdigest()
            meta["worker_identity_sha256"] = sha256((out / "worker-models.json").read_bytes()).hexdigest()
        async with routed_backend(url, out, args.health_timeout) as proxy_url:
            init = perf_counter() - start
            (out / "router.json").write_text(
                json.dumps(
                    dict(
                        proxy_url=proxy_url,
                        backend_url=url,
                        policy="consistent_hash",
                        workers=1,
                        kind="SkyRL vllm-router",
                    )
                )
                + "\n"
            )
            throughput = await measure(proxy_url, url, str(args.checkpoint), rows, out, args.batch_sizes, tokenizer, short=short, load_limit=args.load_token_limit if load else 0, load_waves=args.load_waves, prefix_probe=args.prefix_probe)
    finally:
        if server.poll() is None:
            server.terminate()
        # The subreaper exits after every process it launched is gone, including
        # any EngineCore or model worker orphaned during the frontend's shutdown.
        server.wait()
        loop.remove_signal_handler(signal.SIGTERM)
    primary = meta["primary_batch"]
    measured = [json.loads(line) for line in (out / "rounds.jsonl").read_text().splitlines()]
    primary_rounds = sum(row["requests"] == primary for row in measured)
    (out / "rollout.json").write_text(
        json.dumps(dict(**meta, init_s=init, generated_tok_s=throughput, primary_rounds=primary_rounds), indent=2) + "\n"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for action in ("run", "serve"):
        p = sub.add_parser(action)
        p.add_argument("arm", choices=("native", "isoexec"))
        p.add_argument("--checkpoint", type=Path, required=True)
        profile = p.add_mutually_exclusive_group()
        profile.add_argument("--four-layer-load", action="store_true", help="four official layers on one B200 with production concurrency")
        profile.add_argument("--qualification-4layer-1gpu", action="store_true",
                       help="short real HTTP qualification on the verified four-layer BF16 checkpoint")
        p.add_argument("--deployment", type=Path, help="alternative verified slice deployment")
        p.add_argument("--load-cache-bytes", type=int, help="fixed per-rank cache budget for four-layer load")
        p.add_argument("--port", type=int, default=0)
        p.add_argument("--output", type=Path, required=True)
        if action == "run":
            p.add_argument("--skyrl-source", type=Path,
                           help="use this SkyRL checkout in the client, router, server and spawned workers")
            p.add_argument("--load-token-limit", type=int, choices=(32,1024), default=1024)
            p.add_argument("--prefix-probe", action="store_true", help="verify actual cold, warm and reset prefix consumption after timing")
            p.add_argument("--load-waves", nargs="+", choices=[f"{n}/{r}" for n in (128,32,64) for r in range(2)])
            p.add_argument("--inputs", type=Path, required=True)
            p.add_argument("--batch-sizes", type=int, nargs="*", default=[], metavar="REQUESTS")
            p.add_argument("--health-timeout", type=int, default=3600)
    args = ap.parse_args()
    if args.load_cache_bytes is not None and (not args.four_layer_load or args.load_cache_bytes < 1):
        ap.error("--load-cache-bytes requires a positive byte budget for --four-layer-load")
    if args.deployment is not None and not (args.qualification_4layer_1gpu or args.four_layer_load):
        ap.error("--deployment requires a slice qualification or four-layer load")
    if getattr(args, "skyrl_source", None):
        sky = args.skyrl_source.resolve()
        if not (sky / "skyrl/__init__.py").is_file():
            ap.error("--skyrl-source must be a SkyRL checkout")
        sys.path.insert(0, str(sky))
        os.environ["PYTHONPATH"] = os.pathsep.join((str(sky), os.environ.get("PYTHONPATH", "")))
    if args.action == "serve":
        serve(args)
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
