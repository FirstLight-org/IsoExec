"""Replay sampled tokens from the one-B200 SkyRL qualification through the official BF16 trainer forward."""

import argparse
from hashlib import sha256
import json
import sqlite3
import subprocess
from pathlib import Path

import torch

from isoexec.models.glm5_3_flash import config, model


def trajectories(directory, inputs, wave_name=None):
    manifest = json.loads((directory / ("inputs.json" if wave_name else "rollout.json")).read_bytes())
    prompts = json.loads(inputs.read_bytes())["prompts"]
    if (manifest["scope"] not in {"four-layer one-B200 serving qualification", "four-layer one-B200 production load"}
            or sha256(inputs.read_bytes()).hexdigest() != manifest["prompt_manifest_sha256"]):
        raise ValueError("expected the matching one-worker qualification and GSM8K prompt manifest")
    by_row = {p["row"]: p["ids"] for p in prompts}
    waves = [json.loads(s) for s in (directory / "rounds.jsonl").read_text().splitlines() if s.endswith("}")]
    if wave_name:
        waves = [w for w in waves if w["trajectories"] == wave_name]
        if len(waves) != 1:
            raise ValueError(f"expected one completed {wave_name} wave")
    else:
        waves.insert(0, json.loads((directory / "warmup.json").read_bytes()))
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
    p.add_argument("--wave", help="Audit a single completed trajectory file listed in rounds.jsonl")
    p.add_argument("--deployment", type=Path, help="Exact service declaration for a large-batch replay")
    p.add_argument("--progress", type=Path, help="Persist completed request comparisons when auditing a single wave")
    args = p.parse_args()
    if args.progress and not args.wave:
        p.error("--progress requires --wave")
    if args.wave and Path(args.wave).name != args.wave:
        p.error("--wave must be a filename in the serving directory")
    directory = args.serving
    manifest_path = directory / ("inputs.json" if args.wave else "rollout.json")
    manifest = json.loads(manifest_path.read_bytes())
    checkpoint = Path(manifest["checkpoint"])
    workers = json.loads((directory / "worker-models.json").read_bytes())
    if len(workers) != 1 or workers[0]["layers"] != list(range(4)) or workers[0]["routed"] != [3]:
        raise ValueError("unexpected model placement")
    if sha256((checkpoint / "model.safetensors.index.json").read_bytes()).hexdigest() != manifest["checkpoint_index_sha256"]:
        raise ValueError("serving and checked checkpoint indices differ")
    raw = json.loads((checkpoint / "config.json").read_bytes())
    declaration = args.deployment or Path(config.__file__).parent / "deploy/rollout_1x1_bf16_qualification.json"
    teacher_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(config.__file__).parent, text=True).strip() if args.wave else None
    if manifest["scope"] == "four-layer one-B200 production load":
        if sha256(declaration.read_bytes()).hexdigest() != manifest["policy_deployment_sha256"]:
            raise ValueError("serving and teacher deployment files differ")
        if teacher_rev and teacher_rev != manifest["isoexec_commit"]:
            raise ValueError("serving and teacher numerical checkouts differ")
    deployment = config.Deployment.load(declaration)
    if manifest["arm"] == "isoexec" and workers[0]["program"] != config.program_identity(config.geometry(raw), deployment):
        raise ValueError("serving and trainer programs differ")
    records = list(trajectories(directory, args.inputs, args.wave))
    ledger = sqlite3.connect(args.progress) if args.progress else None
    if ledger:
        # Retrying a preempted wave reuses only rows from these exact inputs and source revisions.
        digest = sha256()
        for source in (manifest_path, directory / "worker-models.json", directory / args.wave, args.inputs, declaration,
                       Path(__file__)):
            digest.update(sha256(source.read_bytes()).digest())
        digest.update(teacher_rev.encode())
        key = digest.hexdigest()
        ledger.execute("CREATE TABLE IF NOT EXISTS audit (digest TEXT, ordinal INTEGER, different INTEGER, "
                       "max_abs REAL, PRIMARY KEY(digest, ordinal))")
    oracle = None
    total, different, requests = 0, 0, 0
    largest = 0.
    bit_hash = sha256()
    with torch.inference_mode():
        for ordinal, (prompt, row) in enumerate(records):
            ids = row["ids"]
            observed = torch.tensor(row["logprobs"], dtype=torch.float32)
            saved = ledger.execute("SELECT different, max_abs FROM audit WHERE digest=? AND ordinal=?", (key, ordinal)).fetchone() if ledger else None
            if saved is None:
                if oracle is None:
                    with torch.inference_mode(False):
                        oracle = model.GlmModel.load(str(checkpoint), deployment=deployment)
                full = torch.tensor([prompt + ids], device="cuda")
                logits = oracle.forward_train(full).logits[len(prompt)-1:len(prompt)-1+len(ids)]
                expected = oracle.logprobs(logits, torch.tensor(ids, device="cuda")).float().cpu()
                if not (torch.isfinite(observed).all() and torch.isfinite(expected).all()):
                    raise ValueError("received or reconstructed logprob was nonfinite")
                mismatches = (observed.view(torch.int32) != expected.view(torch.int32)).sum().item()
                maximum = (observed - expected).abs().max().item()
                if ledger:
                    with ledger:
                        ledger.execute("INSERT OR IGNORE INTO audit VALUES (?,?,?,?)", (key, ordinal, mismatches, maximum))
            else:
                mismatches, maximum = saved
            different += mismatches
            largest = max(largest, maximum)
            total += len(ids)
            requests += 1
            bit_hash.update(observed.numpy().tobytes())
    summary = dict(arm=manifest["arm"], requests=requests, sampled_tokens=total, different_float32=different,
                   max_abs_nats=largest, wire_fp32_sha256=bit_hash.hexdigest(), measured_serving=str(directory))
    if ledger:
        ledger.close()
    if args.wave:
        summary.update(wave=args.wave, teacher_commit=teacher_rev, wave_sha256=sha256((directory / args.wave).read_bytes()).hexdigest())
    print(json.dumps(summary), flush=True)
    if manifest["arm"] == "isoexec" and different:
        raise AssertionError("sampled HTTP logprobs differ from the teacher-forced policy program")


if __name__ == "__main__":
    main()
