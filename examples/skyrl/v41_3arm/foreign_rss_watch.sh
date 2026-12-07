#!/usr/bin/env bash
# Log, into a status log, every other user's process whose RSS passes a threshold, the moment it does, and every
# 5 minutes while it stays above (pid, user, RSS, growth per minute, command), so a host-RAM kill of an arm is
# attributed at once.
#
#   foreign_rss_watch.sh STATUS_LOG [THRESHOLD_GIB=200] [UNTIL_FILE]
#
# Checks every 10 s; exits when UNTIL_FILE exists.
set -uo pipefail
log=$1 threshold=${2:-200} until=${3:-}
me=$(id -un)
declare -A first_t first_rss last_logged
while [[ -z $until || ! -e $until ]]; do
  now=$(date +%s)
  declare -A seen=()
  while read -r user pid rss args; do
    [[ $user == "$me" ]] && continue
    gib=$((rss / 1048576))
    ((gib >= threshold)) || continue
    seen[$pid]=1
    if [[ -z ${first_t[$pid]:-} ]]; then
      first_t[$pid]=$now first_rss[$pid]=$gib last_logged[$pid]=0
    fi
    if ((now - ${last_logged[$pid]} >= 300)); then
      span=$((now - ${first_t[$pid]}))
      growth=$( ((span > 0)) && echo "$(( (gib - ${first_rss[$pid]}) * 60 / span )) GiB/min over ${span} s" || echo "first seen")
      kind=$( ((${last_logged[$pid]} == 0)) && echo "FOREIGN-RSS over ${threshold} GiB" || echo "FOREIGN-RSS still over ${threshold} GiB")
      echo "$(date +%FT%T) $kind: $user pid $pid RSS ${gib} GiB, growth $growth, MemAvailable $(awk '/^MemAvailable:/ {printf "%d", $2 / 1048576}' /proc/meminfo) GiB; ${args:0:160}" >> "$log"
      last_logged[$pid]=$now
    fi
  done < <(ps -eo user:20,pid,rss,args --no-headers --sort=-rss | head -n 20)
  for pid in "${!first_t[@]}"; do
    if [[ -z ${seen[$pid]:-} ]]; then
      echo "$(date +%FT%T) FOREIGN-RSS gone or below ${threshold} GiB: pid $pid" >> "$log"
      unset "first_t[$pid]" "first_rss[$pid]" "last_logged[$pid]"
    fi
  done
  unset seen
  sleep 10
done
