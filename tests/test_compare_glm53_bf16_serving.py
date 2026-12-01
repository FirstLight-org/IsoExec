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
