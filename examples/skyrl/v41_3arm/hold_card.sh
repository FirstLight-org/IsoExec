#!/usr/bin/env bash
# Hold GiB of card N (nvidia-smi index) under the card's lane lock until $HOLD_DIR/gpuN/release exists.
#
#   HOLD_DIR=DIR hold_card.sh N GIB
#
# While another user's compute process, or one of ours that is not a hold (an arm's trainer or engine, DeepGEMM's MPS
# daemon), is on the card, or a lane holds its lock, it polls every 10 s and takes the card when it is free. A hold that
# ends on its own (out of memory) is retaken the same way. On release it frees the memory, then the lock, and exits.
# State in $HOLD_DIR/gpuN: daemon.pid, log (state changes only).
set -uo pipefail
n=$1 gib=$2
dir=${HOLD_DIR:?HOLD_DIR is required}/gpu$n
mkdir -p "$dir"
lock=/raid/user_data/akj2/glm53-attn/runs/.gpu$n.lock
hold_py=${HOLD_PY_SCRIPT:-/raid/user_data/akj2/glm53-attn/bench/claude-staging/hold.py}
py=${PY:-/raid/user_data/akj2/isoexec-runtime-release-20261120/venv/bin/python}
me=$(id -un)
bus=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | awk -F', ' -v n="$n" '$1 == n {print $2}')
[[ -n $bus ]] || { echo "no card $n" >&2; exit 2; }
echo $$ > "$dir/daemon.pid"
trap 'rm -f "$dir/daemon.pid"' EXIT
last=""
log() { [[ $1 == "$last" ]] || echo "$(date +%FT%T) gpu$n $1" >> "$dir/log"; last=$1; }

busy() {   # what keeps the card from being held: other users' processes, our non-hold processes
  local pid user cmd
  nvidia-smi --query-compute-apps=gpu_bus_id,pid --format=csv,noheader |
    awk -F', ' -v b="$bus" 'toupper($1) == toupper(b) {print $2}' | while read -r pid; do
      user=$(ps -o user= -p "$pid" 2>/dev/null) || continue
      cmd=$(ps -o args= -p "$pid" 2>/dev/null)
      if [[ $user != "$me" ]]; then echo "$user:$pid"; elif [[ $cmd != *hold.py* ]]; then echo "ours:$pid:$(basename "${cmd%% *}")"; fi
    done | tr '\n' ' '
}

while [[ ! -e $dir/release ]]; do
  b=$(busy)
  if [[ -n $b ]]; then log "waiting for the card: $b"; sleep 10; continue; fi
  rm -f "$dir/hold.release"
  flock -n -E 75 "$lock" timeout 43200 env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$n" \
    "$py" "$hold_py" "$gib" "$dir/hold.release" >> "$dir/log" 2>&1 &
  hp=$!
  sleep 5
  if ! kill -0 "$hp" 2>/dev/null; then
    wait "$hp"; rc=$?
    log "could not hold (rc $rc$( ((rc == 75)) && echo ': a lane holds the lock'))"; sleep 10; continue
  fi
  log "holding $gib GiB (pid $hp)"
  while [[ ! -e $dir/release ]] && kill -0 "$hp" 2>/dev/null; do sleep 2; done
  if [[ -e $dir/release ]]; then
    touch "$dir/hold.release"
    wait "$hp"
    log "released"
    break
  fi
  wait "$hp"; log "hold ended on its own (rc $?)"; sleep 10
done
