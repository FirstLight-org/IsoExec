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

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from bench_glm53_bf16_skyrl_serving import routed_backend, wave

    model = os.environ.get("ISOEXEC_GLM53_WIRE_CHECKPOINT")
    prepared = os.environ.get("ISOEXEC_GLM53_WIRE_INPUTS")
    if model and prepared:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        rows = json.loads(Path(prepared).read_bytes())["prompts"][:32]
    else:
        model = "wire-test"
        rows = [{"row": i, "ids": [42, i]} for i in range(32)]

        class Tokenizer:
            def batch_decode(self, ids):
                return [" ".join(map(str, x)) for x in ids]

        tokenizer = Tokenizer()

    class CpuGeneration:
        def __init__(self):
            self.events = []
            self.active = self.peak = 0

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
                captures = handler.events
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
