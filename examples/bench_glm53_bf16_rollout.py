"""Measure pure GLM-5.3-Flash BF16 rollout on four B200s, in a fresh process per arm."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import subprocess
from time import perf_counter

RELEASE_INDEX = "e6007bd58fb7e07f9fe69544257ee2713f252ef5855bbf685b48c991d524ef0f"
DEPLOYMENT = Path(__file__).resolve().parents[1] / "isoexec/models/glm5_3_flash/deploy/rollout_1x4_bf16.json"
CAPTURE = [1, 2, 4, 8, 16, 32, 64, 128]


def verify_model(checkpoint):
    raw = json.loads((checkpoint / "config.json").read_text())
    if (
        sha256((checkpoint / "model.safetensors.index.json").read_bytes()).hexdigest() != RELEASE_INDEX
        or raw.get("quantization_config")
        or len(raw["text_config"]["layer_types"]) != 45
    ):
        raise ValueError("expected the 45-layer official GLM-5.3-Flash-BF16 release at f9fed3b")
    return raw


def prepare(checkpoint, parquet, out, count=100):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    if count < 1:
        raise ValueError("prompt count must be positive")
    verify_model(checkpoint)
    prompts = pq.read_table(parquet, columns=["prompt"])["prompt"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    rows = []
    for i in random.Random(42).sample(range(len(prompts)), min(2 * count, len(prompts))):
        ids = tokenizer.apply_chat_template(
            prompts[i].as_py(), tokenize=True, add_generation_prompt=True, return_dict=False
        )
        if len(ids) <= 1024:
            rows.append({"row": i, "ids": list(ids)})
        if len(rows) == count:
            break
    if len(rows) != count:
        raise ValueError(f"found only {len(rows)} eligible GSM8K prompts")
    data = {"parquet_sha256": sha256(parquet.read_bytes()).hexdigest(), "prompts": rows}
    with out.open("x") as f:
        json.dump(data, f)


def engine_kwargs(checkpoint):
    return dict(
        model=str(checkpoint),
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        dtype="bfloat16",
        distributed_executor_backend="mp",
        max_model_len=2048,
        max_num_seqs=128,
        max_num_batched_tokens=4096,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        prefix_match_unit=64,
        kv_cache_memory_bytes=12 * 2**30,
        kv_cache_dtype="bfloat16",
        gpu_memory_utilization=0.94,
        language_model_only=True,
        seed=42,
        enforce_eager=False,
        disable_log_stats=False,
        logprobs_mode="processed_logprobs",
        cudagraph_metrics=True,
        compilation_config=dict(
            mode=0,
            cudagraph_mode="FULL_AND_PIECEWISE",
            cudagraph_capture_sizes=CAPTURE,
            max_cudagraph_capture_size=128,
            cudagraph_num_of_warmups=1,
        ),
    )


def wave(llm, prompts, n, limit):
    from vllm import SamplingParams

    params = SamplingParams(
        n=1, temperature=1.0, top_p=1.0, max_tokens=limit, ignore_eos=False, logprobs=1, detokenize=False
    )
    requests = [dict(prompt_token_ids=p) for p in prompts for _ in range(n)]
    begin = perf_counter()
    answers = llm.generate(requests, params, use_tqdm=False)
    elapsed = perf_counter() - begin
    if len(answers) != len(requests) or any(len(a.outputs) != 1 for a in answers):
        raise RuntimeError("engine returned incomplete requests")
    samples = [s for a in answers for s in a.outputs]
    lengths = [len(s.token_ids) for s in samples]
    if not all(0 < length <= limit for length in lengths):
        raise RuntimeError("unexpected completion length")
    return dict(
        seconds=elapsed,
        generated=sum(lengths),
        output_tok_s=sum(lengths) / elapsed,
        lengths=lengths,
        finish=[s.finish_reason for s in samples],
        cached=[a.num_cached_tokens for a in answers],
        prompt_lengths=[len(p) for p in prompts for _ in range(n)],
        request_n=1, prompts=len(prompts), engine_requests=len(requests), request_seed=None,
    )


def measure(llm, inputs, out):
    ids = [r["ids"] for r in inputs]
    if len(ids) != 100 or len({r["row"] for r in inputs}) != 100:
        raise ValueError("expected 100 distinct source rows")

    warm = wave(llm, ids[64:96], 4, 32)
    (out / "warmup.json").write_text(json.dumps(warm) + "\n")
    rounds = []
    with (out / "production-rounds.jsonl").open("x") as f:
        for r in range(2):
            if not llm.reset_prefix_cache():
                raise RuntimeError("could not clear prefix cache before independent prompt wave")
            record = wave(llm, ids[r * 32 : r * 32 + 32], 4, 1024)
            record.update(
                round=r,
                row_indices=[p["row"] for p in inputs[r * 32 : r * 32 + 32]],
                requests=32,
                outputs_per_prompt=4,
                offered_concurrency=128,
                max_output_tokens=1024,
            )
            print(json.dumps(record), file=f, flush=True)
            print(f"GSM8K round {r} {record['generated']} generated tokens in {record['seconds']:.3f}s", flush=True)
            rounds.append(record)
    if not llm.reset_prefix_cache():
        raise RuntimeError("could not clear prefix cache before BS1")
    single = wave(llm, ids[96:97], 1, 1024)
    (out / "bs1.json").write_text(json.dumps(single) + "\n")
    return sum(r["generated"] for r in rounds) / sum(r["seconds"] for r in rounds)


def measure_batch_sizes(llm, inputs, out, sizes):
    """Offer each batch to the same warm engine, clearing cached prefixes between waves."""
    with (out / "batch-size-rounds.jsonl").open("x") as file:
        for size in sizes:
            for r in range(2):
                rows = inputs[32 * r : 32 * r + size // 4]
                if not llm.reset_prefix_cache():
                    raise RuntimeError("could not clear prefix cache before batch-size measurement")
                record = wave(llm, [row["ids"] for row in rows], 4, 1024)
                record.update(round=r, row_indices=[row["row"] for row in rows], requests=len(rows),
                              outputs_per_prompt=4, offered_concurrency=size, max_output_tokens=1024)
                print(json.dumps(record), file=file, flush=True)
                print(f"GSM8K offered BS={size} round {r} {record['generated']} tokens "
                      f"in {record['seconds']:.3f}s", flush=True)


def configure_arm(arm, checkpoint, raw, *, deployment=DEPLOYMENT, settings=None):
    """Use the same four-card model and cache settings for offline and SkyRL serving."""
    kw = engine_kwargs(checkpoint)
    if settings:
        kw.update(settings)
    os.environ.update(
        VLLM_PLUGINS="isoexec" if arm == "isoexec" else "",
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_USE_BREAKABLE_CUDAGRAPH="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_USE_AOT_COMPILE="0",
    )
    if arm == "isoexec":
        from isoexec.runtimes.environment import resolved_environment

        os.environ.update(
            ISOEXEC_GLM53_EP_OVERLAP="replicated_direct",
            ISOEXEC_GLM53_DEPLOYMENT=str(deployment),
            VLLM_ISOEXEC_REGISTERED="1",
        )
        for key, value in resolved_environment(str(checkpoint)).items():
            os.environ.setdefault(key, value)
        from isoexec.compiler.source import ModelSource
        from isoexec.runtimes.vllm.registration import register_native

        kw = register_native(
            ModelSource("isoexec.models.glm5_3_flash"),
            raw,
            checkpoint=str(checkpoint),
            engine_kwargs=kw,
            cudagraph_mode="FULL_AND_PIECEWISE",
            enable_chunked_prefill=True,
        )

    return kw


def run(arm, checkpoint, inputs, out, batch_sizes=()):
    if len(batch_sizes) != len(set(batch_sizes)) or any(n not in (4, 8, 16, 32, 64) for n in batch_sizes):
        raise ValueError("each additional offered batch size must be unique and one of 4, 8, 16, 32, 64")
    raw = verify_model(checkpoint)
    data = json.loads(inputs.read_bytes())
    payload = json.dumps(data["prompts"], separators=(",", ":")).encode()
    out.mkdir(parents=True, exist_ok=True)
    if any(
        (out / name).exists()
        for name in ("inputs.json", "production-rounds.jsonl", "warmup.json", "bs1.json", "rollout.json", "batch-size-rounds.jsonl")
    ):
        raise FileExistsError(f"{out} already contains a measurement")
    kw = configure_arm(arm, checkpoint, raw)
    kw["worker_extension_cls"] = "isoexec.models.glm5_3_flash.serving_receipt.RolloutInspection"

    from vllm import LLM
    import torch

    if torch.cuda.device_count() != 4:
        raise ValueError("set CUDA_VISIBLE_DEVICES to exactly four B200 GPUs")
    devices = [torch.cuda.get_device_properties(i) for i in range(4)]
    if any("B200" not in d.name for d in devices):
        raise ValueError("this benchmark declares four B200s")
    metadata = dict(
        arm=arm,
        prompts_sha256=sha256(payload).hexdigest(),
        checkpoint_index_sha256=RELEASE_INDEX,
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=DEPLOYMENT.parent, text=True).strip(),
        devices=[{"name": d.name, "uuid": str(d.uuid)} for d in devices],
        visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        capture=CAPTURE,
        kv_gib=12,
        kv_cache_memory_bytes=kw["kv_cache_memory_bytes"],
        max_num_seqs=kw["max_num_seqs"],
        gpu_memory_utilization=kw["gpu_memory_utilization"],
        capture_sizes=CAPTURE,
        checkpoint=str(checkpoint.resolve()),
        workload="gsm8k",
        request_layout="independent_n1_prompt_major",
        client="vllm.LLM.generate",
    )
    with (out / "inputs.json").open("x") as file:
        print(json.dumps(metadata, indent=2), file=file)
    start = perf_counter()
    llm = LLM(**kw)
    init = perf_counter() - start
    from isoexec.models.glm5_3_flash.serving_receipt import verify

    workers = llm.collective_rpc("glm53_serving_identity")
    (out / "worker-models.json").write_text(json.dumps(workers, indent=2) + "\n")
    verify(workers, arm, raw, [str(d.uuid) for d in devices])
    cfg = llm.llm_engine.vllm_config
    assert cfg.parallel_config.tensor_parallel_size == 4 and cfg.parallel_config.enable_expert_parallel
    assert cfg.cache_config.cache_dtype == "bfloat16" and cfg.cache_config.enable_prefix_caching
    assert (
        cfg.scheduler_config.enable_chunked_prefill
        and cfg.compilation_config.cudagraph_mode.name == "FULL_AND_PIECEWISE"
    )
    assert cfg.cache_config.kv_cache_memory_bytes == 12 * 2**30 and cfg.cache_config.gpu_memory_utilization == 0.94
    assert cfg.scheduler_config.max_num_batched_tokens == 4096 and cfg.scheduler_config.max_num_seqs == 128
    resolved = dict(
        kv_cache_dtype=cfg.cache_config.cache_dtype,
        prefix_cache=cfg.cache_config.enable_prefix_caching,
        chunked_prefill=cfg.scheduler_config.enable_chunked_prefill,
        cudagraph_mode=cfg.compilation_config.cudagraph_mode.name,
        max_num_batched_tokens=cfg.scheduler_config.max_num_batched_tokens,
        capture_sizes=list(cfg.compilation_config.cudagraph_capture_sizes),
    )
    (out / "engine.json").write_text(json.dumps(resolved, indent=2) + "\n")
    print(f"Engine initialized in {init:.3f} seconds", flush=True)
    throughput = measure(llm, data["prompts"], out)
    record = dict(**metadata, init_s=init, generated_tok_s=throughput, rounds=2)
    (out / "rollout.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{arm} {throughput:.2f} generated tokens/s", flush=True)
    if batch_sizes:
        measure_batch_sizes(llm, data["prompts"], out, batch_sizes)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--checkpoint", type=Path, required=True)
    prep.add_argument("--parquet", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--count", type=int, default=100)
    bench = sub.add_parser("run")
    bench.add_argument("arm", choices=("native", "isoexec"))
    bench.add_argument("--checkpoint", type=Path, required=True)
    bench.add_argument("--inputs", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--batch-sizes", type=int, nargs="+", choices=(4, 8, 16, 32, 64), default=(),
                       help="additional offered sequence counts after the standard BS128 and BS1 measurements")
    a = ap.parse_args()
    if a.action == "prepare":
        prepare(a.checkpoint, a.parquet, a.output, count=a.count)
    else:
        run(a.arm, a.checkpoint, a.inputs, a.output, a.batch_sizes)


if __name__ == "__main__":
    main()
