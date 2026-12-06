import json

import pytest

from examples.compare_glm53_bf16_serving import compare


def fixture(directory, arm):
    directory.mkdir()

    def save(name, value):
        (directory / name).write_text(json.dumps(value))

    ranks = list(range(4))
    devices = [f"device-{r}" for r in ranks]
    summary = dict(arm=arm, isoexec_commit="commit", checkpoint_index_sha256="model", prompt_manifest_sha256="prompts",
                   launcher="skyrl", router="consistent_hash", generate_path="/inference/v1/generate",
                   engine_seed=42, request_seed=None, timed="generate")
    seconds = [1, 3] if arm == "native" else [1, 5]
    save("rollout.json", dict(**summary, generated_tok_s=384 / sum(seconds)))
    save("resolved.json", dict(tp=4, ep=True, devices=devices,
                               logprobs_mode="raw_logprobs" if arm == "isoexec" else "processed_logprobs"))
    save("worker-models.json", [dict(rank=r, gpu_uuid=devices[r], layers=list(range(45)), model=arm,
         expert_providers={arm + ".experts": 42}, program={"digest": "policy"} if arm == "isoexec" else None,
         routed=list(range(3, 45)), tp_members=ranks, ep_members=ranks,
         package="isoexec.models.glm5_3_flash" if arm == "isoexec" else None) for r in ranks])
    with (directory / "rounds.jsonl").open("w") as f:
        for size, repeat in ((1, 0), (128, 0), (128, 1)):
            n = 1 if size == 1 else 4
            row = dict(offered_concurrency=size, requests=size, round=repeat, lengths=[1 + repeat] * size,
                       generated=(1 + repeat) * size, seconds=seconds[repeat], row_indices=list(range(size // n)),
                       source_prompts=size // n, samples_per_prompt=n, sampling_params={}, max_output_tokens=1024,
                       prompt_lengths=[10] * (size // n), cache_salt="model_0")
            print(json.dumps(row), file=f)
    return directory


def test_ratios_pool_actual_tokens_and_time(tmp_path):
    n, i = (fixture(tmp_path / arm, arm) for arm in ("native", "isoexec"))
    comparison = compare(n, i)
    assert comparison["worker_bindings"]["isoexec"][3] == dict(
        rank=3, model="isoexec", expert_providers={"isoexec.experts": 42}, program_digest="policy")
    result = comparison["rows"]
    assert [r["offered_concurrency"] for r in result] == [1, 128]
    assert result[-1]["native"]["output_tok_s"] == 96
    assert result[-1]["isoexec"]["output_tok_s"] == 64
    assert result[-1]["elapsed_ratio_iso_over_native"] == 1.5
    assert result[-1]["throughput_ratio_iso_over_native"] == pytest.approx(2 / 3)
    assert result[-1]["time_per_token_ratio_iso_over_native"] == 1.5
    assert not comparison["primary_under_10_percent_overhead"]


@pytest.mark.parametrize(("seconds", "accepted"), [(3.399, True), (3.4, False)])
def test_strict_primary_time_per_token_boundary(tmp_path, seconds, accepted):
    native, iso = (fixture(tmp_path / arm, arm) for arm in ("native", "isoexec"))
    path = iso / "rounds.jsonl"
    waves = [json.loads(line) for line in path.read_text().splitlines()]
    next(row for row in waves if (row["offered_concurrency"], row["round"]) == (128, 1))["seconds"] = seconds
    path.write_text("".join(json.dumps(row) + "\n" for row in waves))
    summary = iso / "rollout.json"
    summary.write_text(json.dumps(dict(json.loads(summary.read_bytes()), generated_tok_s=384 / (1 + seconds))))
    assert compare(native, iso)["primary_under_10_percent_overhead"] is accepted


def test_different_input_wave_rejected(tmp_path):
    n, i = (fixture(tmp_path / arm, arm) for arm in ("native", "isoexec"))
    path = i / "rounds.jsonl"
    waves = [json.loads(line) for line in path.read_text().splitlines()]
    waves[-1]["row_indices"].reverse()
    path.write_text("".join(json.dumps(x) + "\n" for x in waves))
    with pytest.raises(ValueError, match="row_indices"):
        compare(n, i)


def test_different_skyrl_revision_rejected(tmp_path):
    n, i = (fixture(tmp_path / arm, arm) for arm in ("native", "isoexec"))
    for directory in (n, i):
        path = directory / "rollout.json"
        path.write_text(json.dumps(dict(json.loads(path.read_bytes()), skyrl_commit=directory.name)))
    with pytest.raises(ValueError, match="skyrl_commit"):
        compare(n, i)


def test_load_comparison_handles_lower_only_and_validates_actual_schedule(tmp_path):
    from hashlib import sha256

    for arm in ("native", "isoexec"):
        d = fixture(tmp_path / arm, arm)
        def save(name, record):
            (d / name).write_text(json.dumps(record))

        worker = json.loads((d / "worker-models.json").read_bytes())[0]
        worker.update(layers=list(range(4)), routed=[3], tp_members=[0], ep_members=[0])
        save("worker-models.json", [worker])
        cfg = json.loads((d / "resolved.json").read_bytes())
        cfg.update(tp=1, devices=[worker["gpu_uuid"]], max_num_seqs=128, max_num_batched_tokens=4096,
                   prefix_cache=True, chunked_prefill=True, graph_mode="FULL_AND_PIECEWISE",
                   graph_sizes=[1, 2, 4, 8, 16, 32, 64, 128], cache_bytes_per_rank=120 * 2**30)
        save("resolved.json", cfg)
        summary = json.loads((d / "rollout.json").read_bytes())
        summary.update(scope="four-layer one-B200 production load", load_token_limit=1024,
                       load_waves=["32/0"], generated_tok_s=None, fixed_cache_bytes=cfg["cache_bytes_per_rank"],
                       resolved_sha256=sha256((d / "resolved.json").read_bytes()).hexdigest(),
                       worker_identity_sha256=sha256((d / "worker-models.json").read_bytes()).hexdigest())
        save("rollout.json", summary)
        w = dict(offered_concurrency=32, requests=32, round=0, generated=32, seconds=2.0,
                 lengths=[1] * 32, row_indices=list(range(8)), source_prompts=8, samples_per_prompt=4,
                 sampling_params={}, max_output_tokens=1024, prompt_lengths=[4] * 8, cache_salt="r0",
                 peak_decode_requests=23, peak_scheduled_requests=25, peak_running_requests=31,
                 observed_graph_replays={"FULL": 3}, output_tok_s=16.0)
        save("rounds.jsonl", w)
    native, iso = tmp_path / "native", tmp_path / "isoexec"
    result = compare(native, iso)
    assert result["full_model_serving_target_met"] is None
    assert result["primary_under_10_percent_overhead"] is None
    assert result["rows"][0]["isoexec"]["waves"][0]["peak_scheduled_requests"] == 25
    w["peak_scheduled_requests"] = 33
    save("rounds.jsonl", w)
    with pytest.raises(ValueError, match="observed concurrency"):
        compare(native, iso)


def test_full_model_rejects_a_shortened_primary_wave(tmp_path):
    n, i = (fixture(tmp_path / arm, arm) for arm in ("native", "isoexec"))
    for d in (n, i):
        p = d / "rounds.jsonl"
        waves = [json.loads(line) for line in p.read_text().splitlines()]
        for w in waves:
            w["max_output_tokens"] = 32
        p.write_text("".join(json.dumps(w) + "\n" for w in waves))
    with pytest.raises(ValueError, match="1024-token cap"):
        compare(n, i)
