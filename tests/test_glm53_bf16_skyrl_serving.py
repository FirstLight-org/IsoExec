"""Exercise the pinned SkyRL HTTP client and vLLM's real token-in/token-out serving route on CPU."""

import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import socket
import sys

import pytest


def test_remote_wave_uses_independent_generate_requests(tmp_path, monkeypatch):
    pytest.importorskip("skyrl")
    pytest.importorskip("vllm")
    import uvicorn
    from fastapi import FastAPI
    from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import RemoteInferenceClient
    from vllm.entrypoints.scale_out.token_in_token_out.api_router import router
    from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateTokensResponse
    from vllm.entrypoints.serve.dev.cache.api_router import router as cache_router

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from bench_glm53_bf16_skyrl_serving import measure, routed_backend, wave

    model = os.environ.get("ISOEXEC_GLM53_WIRE_CHECKPOINT")
    prepared = os.environ.get("ISOEXEC_GLM53_WIRE_INPUTS")
    if model and prepared:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        all_rows = json.loads(Path(prepared).read_bytes())["prompts"]
    else:
        model = "wire-test"
        all_rows = [{"row": i, "ids": [42, i]} for i in range(100)]

        class Tokenizer:
            def batch_decode(self, ids):
                return [" ".join(map(str, x)) for x in ids]

        tokenizer = Tokenizer()

    rows = all_rows[:32]

    class CpuGeneration:
        def __init__(self):
            self.events = []
            self.active = self.peak = self.resets = 0

        async def reset_prefix_cache(self, running, external):
            assert not running and not external and self.active == 0
            self.resets += 1
            return True

        async def serve_tokens(self, request, raw):
            body = await raw.json()
            self.events.append((tuple(request.token_ids), request.request_id, body))
            self.active += 1
            self.peak = max(self.active, self.peak)
            await asyncio.sleep(0.002)
            self.active -= 1
            assert request.sampling_params.n == 1 and request.sampling_params.seed is None
            token = request.token_ids[-1]
            return GenerateTokensResponse(
                request_id=request.request_id,
                model=model,
                choices=[
                    dict(
                        index=0,
                        finish_reason="stop",
                        token_ids=[token],
                        logprobs={"content": [dict(token_id=token, logprob=-0.25)]},
                    )
                ],
            )

    async def verify():
        handler = CpuGeneration()
        app = FastAPI()

        @app.get("/health")
        async def healthy():
            return {"status": "ok"}

        app.include_router(router)
        app.include_router(cache_router)
        app.state.engine_client = handler
        app.state.serving_tokens = handler
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            address = f"http://127.0.0.1:{sock.getsockname()[1]}"
            server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
            task = asyncio.create_task(server.serve(sockets=[sock]))
            try:
                for _ in range(500):
                    if task.done():
                        await task
                    if server.started:
                        break
                    await asyncio.sleep(0.01)
                assert server.started
                async with routed_backend(address, tmp_path, 60) as proxy_url:
                    async with RemoteInferenceClient(
                        proxy_url=proxy_url,
                        server_urls=[address],
                        model_name=model,
                        data_parallel_size=1,
                        tokenizer=tokenizer,
                    ) as client:
                        output = tmp_path / "samples.jsonl"
                        record = await wave(client, rows, 4, 1024, model, output)
                        assert record["seconds"] == (record["client_end_ns"] - record["client_begin_ns"]) * 1e-9
                        captures = list(handler.events)
                        for n in (2, 23, 95, 127):
                            used = rows[:(n + 3) // 4]
                            odd = await wave(client, used, 4, 10, model, tmp_path / f"partial-{n}.jsonl", offered=n)
                            assert odd["requests"] == odd["generated"] == n
                            assert odd["samples_per_prompt"] == 4
                            assert odd["samples_by_prompt"] == [4] * (len(used) - 1) + [n - 4 * (len(used) - 1)]
                            actual = [json.loads(line) for line in (tmp_path / odd["trajectories"]).read_text().splitlines()]
                            expected = [(r["row"], rep) for r in used for rep in range(4)][:n]
                            assert [(a["row"], a["repeat"]) for a in actual] == expected
                    before_short = len(handler.events)
                    short_out = tmp_path / "qualification"
                    short_out.mkdir()
                    rate = await measure(proxy_url, address, model, all_rows, short_out, [], tokenizer, short=True)
                assert rate > 0 and handler.resets == 3
                qualification = [json.loads(s) for s in (short_out / "rounds.jsonl").read_text().splitlines()]
                assert [(r["requests"], r["source_prompts"], r["max_output_tokens"]) for r in qualification] == [
                    (4, 2, 4), (4, 2, 4), (1, 1, 4)]
                assert len(handler.events) - before_short == 13
                assert Counter(x[0] for x in captures) == Counter({tuple(row["ids"]): 4 for row in rows})
                assert len(captures) == len(set(x[1] for x in captures)) == 128
                assert handler.peak > 1 and record["requests"] == record["generated"] == 128
                for _, _, body in captures:
                    assert body["model"] == model and body["cache_salt"] == record["cache_salt"]
                    params = body["sampling_params"]
                    assert "seed" not in params and params.get("n", 1) == 1 and params["logprobs"] == 1
                    assert params["min_tokens"] == 1 and params["max_tokens"] == 1024
                outputs = [json.loads(line) for line in output.read_text().splitlines()]
                assert [(s["row"], s["repeat"], s["ids"], s["logprobs"]) for s in outputs] == [
                    (row["row"], rep, [row["ids"][-1]], [-0.25]) for row in rows for rep in range(4)
                ]
                print(
                    json.dumps(
                        dict(
                            backend="skyrl-rust-router-to-vllm-route-fixture",
                            requests=len(captures),
                            unique_request_ids=128,
                            source_prompts=32,
                            independent_samples=4,
                            peak_http_requests=handler.peak,
                            output_logprobs=128,
                            request_seed=None,
                            sampling_params=record["sampling_params"],
                            cache_salt=record["cache_salt"],
                            official_tokenizer=bool(prepared and os.getenv("ISOEXEC_GLM53_WIRE_CHECKPOINT")),
                        )
                    )
                )
            finally:
                server.should_exit = True
                await task

    asyncio.run(verify())


def test_single_gpu_qualification_uses_official_slice_and_production_program(monkeypatch):
    model = os.getenv("ISOEXEC_GLM53_WIRE_SLICE")
    if not model:
        pytest.skip("set ISOEXEC_GLM53_WIRE_SLICE to the four-layer official-weight slice")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from bench_glm53_bf16_skyrl_serving import DEPLOYMENT, SLICE_DEPLOYMENT, checkpoint_config
    from isoexec.models.glm5_3_flash import config

    raw = checkpoint_config(Path(model), True)
    with pytest.raises(ValueError, match="45-layer official"):
        checkpoint_config(Path(model), False)
    g = config.geometry(raw)
    short = config.Deployment.load(SLICE_DEPLOYMENT)
    full = config.Deployment.load(DEPLOYMENT)
    assert len(g.layers) == 4 and raw["text_config"]["mlp_layer_types"].count("sparse") == 1
    assert short.engine.tp == short.engine.ep == short.ranks == 1
    assert config.program_identity(g, full) == config.program_identity(g, short)
