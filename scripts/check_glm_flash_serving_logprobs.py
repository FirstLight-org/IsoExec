"""Replay sampled tokens from the one-B200 SkyRL qualification through the official BF16 trainer forward."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from isoexec.models.glm5_3_flash import config, model


def trajectories(directory, inputs):
    manifest = json.loads((directory / "rollout.json").read_bytes())
    prompts = json.loads(inputs.read_bytes())["prompts"]
    if (manifest["scope"] != "four-layer one-B200 serving qualification"
            or sha256(inputs.read_bytes()).hexdigest() != manifest["prompt_manifest_sha256"]):
        raise ValueError("expected the matching one-worker qualification and GSM8K prompt manifest")
    by_row = {p["row"]: p["ids"] for p in prompts}
    waves = [json.loads((directory / "warmup.json").read_bytes())]
    waves += [json.loads(s) for s in (directory / "rounds.jsonl").read_text().splitlines()]
    for wave in waves:
        ids = wave["row_indices"]
        declared = wave["samples_per_prompt"]
        counts = wave.get("samples_by_prompt", declared if isinstance(declared, list) else [declared] * len(ids))
        expected = [(row, repeat) for row, n in zip(ids, counts, strict=True) for repeat in range(n)]
        rows = [json.loads(line) for line in (directory / wave["trajectories"]).read_text().splitlines()]
        if ([(r["row"], r["repeat"]) for r in rows] != expected or len(rows) != wave["requests"]
                or [len(r["ids"]) for r in rows] != wave["lengths"]):
            raise ValueError("SkyRL trajectory rows do not match the completed generation wave")
        for row in rows:
            if not row["ids"] or len(row["ids"]) != len(row["logprobs"]):
                raise ValueError("sampled tokens and log probabilities have different lengths")
            yield by_row[row["row"]], row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serving", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    args = p.parse_args()
    directory = args.serving
    manifest = json.loads((directory / "rollout.json").read_bytes())
    checkpoint = Path(manifest["checkpoint"])
    workers = json.loads((directory / "worker-models.json").read_bytes())
    if len(workers) != 1 or workers[0]["layers"] != list(range(4)) or workers[0]["routed"] != [3]:
        raise ValueError("unexpected model placement")
    if sha256((checkpoint / "model.safetensors.index.json").read_bytes()).hexdigest() != manifest["checkpoint_index_sha256"]:
        raise ValueError("serving and checked checkpoint indices differ")
    raw = json.loads((checkpoint / "config.json").read_bytes())
    deployment = config.Deployment.load(Path(config.__file__).parent / "deploy/rollout_1x1_bf16_qualification.json")
    if manifest["arm"] == "isoexec" and workers[0]["program"] != config.program_identity(config.geometry(raw), deployment):
        raise ValueError("serving and trainer programs differ")
    oracle = model.GlmModel.load(str(checkpoint), deployment=deployment)
    total, different, requests = 0, 0, 0
    largest = 0.
    bit_hash = sha256()
    with torch.inference_mode():
        for prompt, row in trajectories(directory, args.inputs):
            ids = row["ids"]
            observed = torch.tensor(row["logprobs"], dtype=torch.float32)
            full = torch.tensor([prompt + ids], device="cuda")
            logits = oracle.forward_train(full).logits[len(prompt)-1:len(prompt)-1+len(ids)]
            expected = oracle.logprobs(logits, torch.tensor(ids, device="cuda")).float().cpu()
            if not (torch.isfinite(observed).all() and torch.isfinite(expected).all()):
                raise ValueError("received or reconstructed logprob was nonfinite")
            different += (observed.view(torch.int32) != expected.view(torch.int32)).sum().item()
            largest = max(largest, (observed - expected).abs().max().item())
            total += len(ids)
            requests += 1
            bit_hash.update(observed.numpy().tobytes())
    summary = dict(arm=manifest["arm"], requests=requests, sampled_tokens=total, different_float32=different,
                   max_abs_nats=largest, wire_fp32_sha256=bit_hash.hexdigest(), measured_serving=str(directory))
    print(json.dumps(summary), flush=True)
    if manifest["arm"] == "isoexec" and different:
        raise AssertionError("sampled HTTP logprobs differ from the teacher-forced policy program")


if __name__ == "__main__":
    main()
