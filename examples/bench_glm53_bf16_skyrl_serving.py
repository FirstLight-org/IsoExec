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
from pathlib import Path
import socket
import subprocess
import sys
from time import perf_counter

from bench_glm53_bf16_rollout import CAPTURE, RELEASE_INDEX, configure_arm, verify_model


def server_args(arm, checkpoint, port):
    raw = verify_model(checkpoint)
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
    cli = server_args(args.arm, args.checkpoint, args.port)
    from skyrl.backends.skyrl_train.inference_servers.vllm_server_actor import _build_and_serve_vllm_server
    from vllm import AsyncEngineArgs
    import torch

    if torch.cuda.device_count() != 4 or any("B200" not in torch.cuda.get_device_name(i) for i in range(4)):
        raise ValueError("the full-model serving control requires four visible B200s")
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
        "devices": [str(torch.cuda.get_device_properties(i).uuid) for i in range(4)],
    }
    expect = dict(
        tp=4,
        ep=True,
        cache_dtype="bfloat16",
        cache_bytes_per_rank=12 * 2**30,
        prefix_cache=True,
        prefix_match_unit=64,
        chunked_prefill=True,
        max_num_seqs=128,
        max_num_batched_tokens=4096,
        max_model_len=2048,
        graph_mode="FULL_AND_PIECEWISE",
        graph_sizes=CAPTURE,
        logprobs_mode="raw_logprobs" if args.arm == "isoexec" else "processed_logprobs",
        engine_seed=42,
        generation_config="vllm",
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


async def wave(client, rows, repeats, limit, model, output):
    request, trajectories = request_batch(rows, repeats, limit, model, client.weight_version)
    begin = perf_counter()
    result = await client.generate(request, model=model)
    elapsed = perf_counter() - begin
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
        generated=generated,
        output_tok_s=generated / elapsed,
        lengths=lengths,
        finish=stops,
        row_indices=[r["row"] for r in rows],
        prompt_lengths=[len(r["ids"]) for r in rows],
        requests=len(ids),
        source_prompts=len(rows),
        samples_per_prompt=repeats,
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


async def measure(proxy_url, backend_url, model, rows, out, sizes, tokenizer):
    from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import RemoteInferenceClient

    async with RemoteInferenceClient(
        proxy_url=proxy_url, server_urls=[backend_url], model_name=model, data_parallel_size=1, tokenizer=tokenizer
    ) as client:
        warm = await wave(client, rows[64:96], 4, 32, model, out / "warmup-trajectories.jsonl")
        (out / "warmup.json").write_text(json.dumps(warm) + "\n")
        results = []
        with (out / "rounds.jsonl").open("x") as f:
            for size in (128, 1, *sizes):
                for r in range(1 if size == 1 else 2):
                    await client.reset_prefix_cache()
                    prompts = rows[96:97] if size == 1 else rows[r * 32 : r * 32 + size // 4]
                    rec = await wave(
                        client, prompts, 1 if size == 1 else 4, 1024, model, out / f"bs{size}-r{r}-trajectories.jsonl"
                    )
                    rec.update(round=r)
                    print(json.dumps(rec), file=f, flush=True)
                    print(f"SkyRL BS={size} round={r}, {rec['generated']} tokens in {rec['seconds']:.3f}s", flush=True)
                    if size == 128:
                        results.append(rec)
    return sum(r["generated"] for r in results) / sum(r["seconds"] for r in results)


async def run(args):
    import aiohttp
    from transformers import AutoTokenizer

    verify_model(args.checkpoint)
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        raise ValueError("additional offered batch sizes must be unique")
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
    meta = dict(
        arm=args.arm,
        checkpoint=str(args.checkpoint),
        checkpoint_index_sha256=RELEASE_INDEX,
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
    (out / "inputs.json").write_text(json.dumps(meta, indent=2) + "\n")
    start = perf_counter()
    workers_dir = out / "loaded-workers"
    workers_dir.mkdir()
    observer = Path(__file__).resolve().parent / "skyrl/glm53_flash_observer"
    server_env = dict(os.environ, GLM_SERVING_MODELS=str(workers_dir.resolve()),
                      PYTHONPATH=os.pathsep.join((str(observer), os.environ.get("PYTHONPATH", ""))))
    server = subprocess.Popen(cmd, env=server_env)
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
        verify(workers, args.arm, verify_model(args.checkpoint), resolved["devices"])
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
            throughput = await measure(proxy_url, url, str(args.checkpoint), rows, out, args.batch_sizes, tokenizer)
        (out / "rollout.json").write_text(
            json.dumps(dict(**meta, init_s=init, generated_tok_s=throughput, primary_rounds=2), indent=2) + "\n"
        )
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for action in ("run", "serve"):
        p = sub.add_parser(action)
        p.add_argument("arm", choices=("native", "isoexec"))
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--port", type=int, default=0)
        p.add_argument("--output", type=Path, required=True)
        if action == "run":
            p.add_argument("--inputs", type=Path, required=True)
            p.add_argument("--batch-sizes", type=int, choices=(4, 8, 16, 32, 64), nargs="*", default=[])
            p.add_argument("--health-timeout", type=int, default=3600)
    args = ap.parse_args()
    if args.action == "serve":
        serve(args)
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
