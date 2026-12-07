#!/usr/bin/env bash
# Preparation of the four-B200 three-arm comparison, before any arm runs (each step is idempotent; rerun after a pin
# moves: the prebuilt store is per IsoExec commit, the autotune cache per engine configuration).
#
#   prepare.sh data       GSM8K train/validation parquet with SkyRL's gsm8k_dataset.py -> $DATA_DIR
#   prepare.sh manifest   the checkpoint manifest (every file, symlinks followed, bytes hashed; cached) -> prep/
#   prepare.sh prebuilt   IsoExec's prebuilt store of this isoexec/ tree, $V41_3ARM_ROOT/prebuilt/tree-<12>: the torch
#                         extensions (CPU), the engine TP4/EP4 and trainer TP4/EP4 DeepGEMM sweep (one card, locked),
#                         verify, the replay with compilation forbidden, the listing (exit 1 if anything is missing)
#   prepare.sh autotune   warms native vLLM's FlashInfer autotune cache under $XDG_CACHE_HOME: one native-bf16 update
#                         through the launcher, the same engine configuration (hash) as the timed arms
#   prepare.sh all        data, manifest, prebuilt (autotune is a four-card run: start it on its own)
# Environment: env.sh. SWEEP_CARD (default the first free of 1 2 4 5).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
source "$here/env.sh"
LOCK_DIR=/raid/user_data/akj2/glm53-attn/runs
prep="$V41_3ARM_ROOT/prep"
mkdir -p "$prep"
export PYTHONPATH="$root:$SKYRL_SRC:$SKYRL_SRC/skyrl-gym"
dep=${V41_DEPLOYMENT:-$root/isoexec/models/deepseek_v4_1_flash/deploy/node1x4_gsm8k_lowbit.json}

data() {
  mkdir -p "$DATA_DIR"
  CUDA_VISIBLE_DEVICES= "$PY" "$SKYRL_SRC/examples/train/gsm8k/gsm8k_dataset.py" --output_dir "$DATA_DIR" \
    > "$prep/gsm8k.log" 2>&1
  sha256sum "$DATA_DIR"/*.parquet | tee "$prep/gsm8k.sha256"
}

manifest() {
  CUDA_VISIBLE_DEVICES= "$PY" "$here/provenance.py" manifest "$CKPT" --output "$prep/$(basename "$CKPT").manifest.json"
}

on_card() {   # on_card LOG CMD...: run on the first card of 1 2 4 5 whose lock is free (waits up to WAIT_LOCKS s)
  local log=$1; shift
  local cards=${SWEEP_CARD:-1 2 4 5} n rc deadline=$(( $(date +%s) + ${WAIT_LOCKS:-3600} ))
  while (( $(date +%s) < deadline )); do
    for n in $cards; do
      echo "$(date +%FT%T) card $n: $*" >> "$log"
      CUDA_VISIBLE_DEVICES=$n flock -n -E 75 "$LOCK_DIR/.gpu$n.lock" timeout 7200 "$@" >> "$log" 2>&1 && return 0
      rc=$?
      ((rc == 75)) || return $rc
    done
    sleep 20
  done
  echo "no free card among $cards" | tee -a "$log" >&2
  return 75
}

prebuilt() {
  local sha store labels
  sha=$(git -C "$root" rev-parse HEAD:isoexec)       # the isoexec/ tree: a commit outside it serves the same store
  store=${ISOEXEC_PREBUILT_DIR:-$V41_3ARM_ROOT/prebuilt/tree-${sha:0:12}}
  mkdir -p "$store"
  export ISOEXEC_PREBUILT_DIR=$store          # the sweep and the replay bind the store at process start
  labels=$("$PY" -c 'from isoexec.models.deepseek_v4_1_flash.deployment import PREBUILT_LABELS; print(",".join(PREBUILT_LABELS))')
  mapfile -t sweep < <("$PY" -m isoexec.models.deepseek_v4_1_flash.deployment sweep-args "$dep")
  echo "store $store (IsoExec $sha); sweep ${sweep[*]}" | tee "$prep/prebuilt-${sha:0:12}.txt"
  (cd "$root" && CUDA_VISIBLE_DEVICES= "$PY" -m isoexec.ops.prebuilt build --dir "$store" --only "$labels") \
    > "$prep/prebuilt-build-${sha:0:12}.log" 2>&1
  local s=(-m isoexec.models.deepseek_v4_1_flash.prebuilt_sweep --config "$CKPT/config.json" "${sweep[@]}" --dir "$store")
  (cd "$root" && on_card "$prep/prebuilt-sweep-${sha:0:12}.log" "$PY" "${s[@]}" --sweep)
  (cd "$root" && CUDA_VISIBLE_DEVICES= "$PY" -m isoexec.ops.prebuilt verify --dir "$store" --only "$labels") \
    > "$prep/prebuilt-verify-${sha:0:12}.log" 2>&1
  (cd "$root" && ISOEXEC_PREBUILT_ONLY=1 on_card "$prep/prebuilt-replay-${sha:0:12}.log" "$PY" "${s[@]}" --replay)
  (cd "$root" && CUDA_VISIBLE_DEVICES= "$PY" "${s[@]}") > "$prep/prebuilt-list-${sha:0:12}.log" 2>&1
  tail -n 3 "$prep/prebuilt-list-${sha:0:12}.log"
  du -sh "$store"
}

autotune() {
  "$here/run_v41_3arm.sh" native-bf16 --name "autotune-warm-$(date +%Y%m%dT%H%M%S)" --steps 1 \
    --pending native-thd --wait-locks "${WAIT_LOCKS:-3600}" "$@"
  ls -la "$XDG_CACHE_HOME"/vllm/flashinfer_autotune_cache/*/*/ 2>/dev/null || true
}

case "${1:?data | manifest | prebuilt | autotune | all}" in
  data) data;;
  manifest) manifest;;
  prebuilt) prebuilt;;
  autotune) shift; autotune "$@";;
  all) data; manifest; prebuilt;;
  *) echo "unknown step $1" >&2; exit 2;;
esac
