"""Derive examples/skyrl/run_glm53_flash_slice_1x4.sh from the branch's run_glm53_flash_4x8.sh.

The local rehearsal must run the four-node launcher's exact environment and SkyRL overrides; only the placement and
the host checks differ. Every substitution must match exactly once, so a launcher change that touches one of them
fails here instead of silently drifting.
    python3 examples/skyrl/make_glm53_flash_slice_launcher.py [IsoExec checkout, default: this one]
"""
import os
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
src = (root / "examples/skyrl/run_glm53_flash_4x8.sh").read_text()

HEADER = """#!/usr/bin/env bash
# Local rehearsal of run_glm53_flash_4x8.sh on ONE host with four B200s and the official BF16 four-layer slice
# (layers 0-2 KDA + dense MLP, layer 3 sparse attention + 288-expert MoE). Generated from run_glm53_flash_4x8.sh by
# make_glm53_flash_slice_launcher.py (exact substitutions; rerun it after any change to the 4x8 launcher): the same
# environment, recipes (--bf16 / --bf16-smoke), SkyRL overrides, prebuilt-store checks and storage release.
# Differences: deploy/slice_1x4_gsm8k_bf16.json (one TP4/EP4 engine; trainer TP2/DP2/EP4/ETP1), --gpus 4, and the
# host records: the slice has no FP8 release and is not the full 45-layer model, so a local manifest replaces
# `glm53_flash_run_record.py inputs`; the host is shared, so the `cluster` record is written (cluster.json) but its
# problems do not stop the arm.
#   bash examples/skyrl/run_glm53_flash_slice_1x4.sh {native|isoexec} {--bf16|--bf16-smoke} [--validate-only]
"""

MANIFEST = r'''  "$py" - "$checkpoint" "$dep" "$DATA_DIR" "$recipe" "$run" "$settings" "$root" "$mode" <<'PYCHK' || reject
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import sys

model, deployment, data = map(Path, sys.argv[1:4])
profile, run, settings, root, arm = sys.argv[4], Path(sys.argv[5]), json.loads(sys.argv[6]), Path(sys.argv[7]), sys.argv[8]
cfg = json.loads((model / "config.json").read_bytes())
if (cfg.get("text_config", cfg).get("num_hidden_layers") != 4 or "Glm5NextForConditionalGeneration" not in cfg["architectures"]
        or not (model / "official-slice-receipt.json").is_file()):
    raise SystemExit(f"{model} is not the official BF16 four-layer GLM-5.3-Flash slice")
index = (model / "model.safetensors.index.json").read_bytes()
names = json.loads(index)["weight_map"]
if not names or any(not (model / shard).is_file() for shard in set(names.values())):
    raise SystemExit(f"incomplete safetensors checkpoint at {model}")
def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()
declared = json.loads(deployment.read_bytes())
# The trainer's prebuilt kernels cover the declared rows per launch (trainer_max_tokens): SkyRL's token budget counts
# real tokens and its THD packing pads each packed sequence (at most this DP rank's share) to a multiple of the TP.
tp, dp, budget = declared["trainer"]["tp"], declared["trainer"]["dp"], settings["max_tokens_per_microbatch"]
sequences = min(budget, -(-settings["train_batch_size"] * settings["samples_per_prompt"] // dp))
rows = budget + sequences * (tp - 1)
if declared.get("trainer_max_tokens", 8192) < rows:
    raise SystemExit(f"{deployment.name}: trainer_max_tokens {declared.get('trainer_max_tokens')} < {rows} rows "
                     f"(token budget {budget} + {sequences} packed sequences x {tp - 1} alignment rows)")
def tree(module):
    import importlib.util
    origin = Path(importlib.util.find_spec(module).origin).resolve().parent
    git = lambda *a: subprocess.run(["git", "-C", str(origin), *a], capture_output=True, text=True).stdout.strip()
    return dict(path=str(origin), commit=git("rev-parse", "HEAD"), dirty=git("status", "--porcelain", "--untracked-files=no"))
manifest = dict(profile=profile, arm=arm, settings=settings,
                launcher_sha256=digest(root / "examples/skyrl/run_glm53_flash_slice_1x4.sh"),
                entry_sha256=digest(root / "examples/run_glm53_flash_gsm8k.py"),
                model=str(model), model_index_sha256=sha256(index).hexdigest(), model_config_sha256=digest(model / "config.json"),
                deployment=json.loads(deployment.read_bytes()), deployment_sha256=digest(deployment),
                data_sha256={name: digest(data / name) for name in ("train.parquet", "validation.parquet")},
                code=dict(isoexec=tree("isoexec"), skyrl=tree("skyrl")),
                environment={k: v for k, v in os.environ.items() if k.startswith(("ISOEXEC_", "VLLM_", "SKYRL_", "NCCL_", "CUDA_"))})
(run / "inputs.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
print(f"slice inputs recorded in {run / 'inputs.json'}: IsoExec {manifest['code']['isoexec']['commit']}, "
      f"SkyRL {manifest['code']['skyrl']['commit']}", flush=True)
PYCHK
'''

subs = [
    # header (shebang + the 4x8 comment line)
    ("#!/usr/bin/env bash\n# Run on the Ray head. The default preserves the FP8 IsoExec / BF16 native control.\n", HEADER),
    # the slice has only the BF16 recipes
    ('root=$(cd "$(dirname "$0")/../.." && pwd)\n',
     'root=$(cd "$(dirname "$0")/../.." && pwd)\n'
     '[[ $recipe != fp8-control ]] || { echo "the slice has no FP8 release: choose --bf16 or --bf16-smoke" >&2; exit 2; }\n'),
    ('  dep="$root/isoexec/models/glm5_3_flash/deploy/node4x8_gsm8k_bf16.json"\n',
     '  dep="$root/isoexec/models/glm5_3_flash/deploy/slice_1x4_gsm8k_bf16.json"\n'),
    # host records
    ('  "${record[@]}" inputs --run "$run" --arm "$mode" --profile "$recipe" --root "$root" --checkpoint "$checkpoint" \\\n'
     '    --data "$DATA_DIR" --deployment "$dep" --settings "$settings" "${pinned[@]}" || reject\n', MANIFEST),
    ('  pinned=(--expect-isoexec-commit "${PINNED_ISOEXEC_COMMIT:-}" --expect-skyrl-commit "${PINNED_SKYRL_COMMIT:-}")\n'
     '  if [[ -n ${CHECKPOINT_MANIFEST:-} ]]; then pinned+=(--checkpoint-manifest "$CHECKPOINT_MANIFEST"); fi\n', ''),
    ('    "${hosts[@]}" || reject\n',
     '    "${hosts[@]}" --wait-idle 0 \\\n'
     '    || echo "cluster record: problems of the shared rehearsal host (GPU count, other users\' processes); see $run/cluster.json" >&2\n'),
    ('--deployment "$dep" --gpus 8 ', '--deployment "$dep" --gpus 4 '),
]
out = src
for old, new in subs:
    n = out.count(old)
    if n != 1:
        raise SystemExit(f"expected one match, found {n}: {old[:100]!r}")
    out = out.replace(old, new)
dst = root / "examples/skyrl/run_glm53_flash_slice_1x4.sh"
tmp = dst.with_name(dst.name + ".new")
tmp.write_text(out)
os.chmod(tmp, 0o755)
os.replace(tmp, dst)            # atomic: a running bash keeps reading the old inode
print(f"wrote {dst}")
