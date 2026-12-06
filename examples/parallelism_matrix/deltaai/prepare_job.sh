#!/bin/bash
# One-time preparation inside the vLLM runtime container:
#   1. download the pinned model snapshot to $PM_MODEL;
#   2. freeze the GSM8K row 0 prompt to $PM_FIXTURE with the model's own tokenizer.
#
#   sbatch --time=01:00:00 --export=ALL,PM_STAGE=/projects/.../stage-XXXX deltaai/prepare_job.sh
#SBATCH --job-name=pm-prepare
#SBATCH --account=bitj-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --constraint=projects
#SBATCH --nodes=1 --ntasks=1 --gpus-per-node=1 --cpus-per-task=16 --mem=100G
#SBATCH --no-requeue
#SBATCH --output=/projects/bitj/hchen61/parallelism-matrix/logs/%x-%j.out
set -euo pipefail
: "${PM_STAGE:?export PM_STAGE=<stage directory>}"
source "$PM_STAGE/harness/deltaai/env.sh"
mkdir -p "$(dirname "$PM_MODEL")" "$PM_HF_HOME"
# HF_HUB_OFFLINE=0 only for this job; every case runs offline.
pm_exec "$PM_STAGE" native env HF_HUB_OFFLINE=0 "$PM_PY" - "$PM_MODEL" "$PM_FIXTURE" <<'PY'
import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/stage/harness")
import cases
from huggingface_hub import snapshot_download

model_dir, fixture_path = Path(sys.argv[1]), Path(sys.argv[2])
# Re-enter snapshot_download even after a partially completed preparation.
snapshot_download(cases.MODEL, revision=cases.MODEL_REVISION, local_dir=model_dir)
config = json.loads((model_dir / "config.json").read_text())
assert config["text_config"]["vocab_size"] == cases.MODEL_VOCAB, config["text_config"]["vocab_size"]
if not fixture_path.exists():
    subprocess.run([sys.executable, "/stage/harness/fixture.py", "--out", str(fixture_path)], check=True)
print(json.dumps({"model": str(model_dir), "fixture": str(fixture_path)}))
PY
