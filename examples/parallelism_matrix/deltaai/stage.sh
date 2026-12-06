#!/bin/bash
# Build an immutable stage from the committed HEAD and upload it to DeltaAI. Run on the Mac:
#
#   examples/parallelism_matrix/deltaai/stage.sh
#
# Refuses a dirty tree. Uses the ssh ControlMaster socket that `hpc-tools/hpc login -c deltaai`
# creates (the user logs in; this script never prompts). Prints the remote stage path.
set -euo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
test -z "$(git -C "$repo" status --porcelain)" || { echo "dirty tree; commit first" >&2; exit 2; }
sha=$(git -C "$repo" rev-parse HEAD)
user=${DELTAAI_USER:-hchen61}
host=${DELTAAI_HOST:-dtai-login.delta.ncsa.illinois.edu}
root=${PM_ROOT:-/projects/bitj/hchen61/parallelism-matrix}
stage_id="stage-${sha:0:12}"
local_dir=$(mktemp -d)
trap 'rm -rf "$local_dir"' EXIT
mkdir -p "$local_dir/$stage_id/isoexec" "$local_dir/$stage_id/harness"
git -C "$repo" archive "$sha" isoexec | tar -x -C "$local_dir/$stage_id/isoexec"
git -C "$repo" archive "$sha" examples/parallelism_matrix \
  | tar -x -C "$local_dir/$stage_id/harness" --strip-components=2
( cd "$local_dir/$stage_id" && find harness isoexec -type f -print0 | sort -z | xargs -0 shasum -a 256 > MANIFEST.sha256 )
printf '{"isoexec_sha": "%s", "stage_id": "%s", "created_at": "%s"}\n' "$sha" "$stage_id" "$(date -u +%FT%TZ)" \
  > "$local_dir/$stage_id/STAGE.json"
# Same socket path as hpc-tools/hpc Remote.options().
socket="${TMPDIR:-/tmp}"
socket="${socket%/}/hpc-ssh-$(id -u)/$(printf '%s' "$user@$host" | shasum -a 256 | cut -c1-16)"
ssh_cmd="ssh -o ControlMaster=no -o ControlPath=$socket -o BatchMode=yes"
$ssh_cmd "$user@$host" "test ! -e $root/$stage_id" || { echo "$root/$stage_id exists; stages are immutable" >&2; exit 2; }
rsync -a -e "$ssh_cmd" "$local_dir/$stage_id" "$user@$host:$root/"
$ssh_cmd "$user@$host" "chmod -R a-w $root/$stage_id && cd $root/$stage_id && sha256sum -c --quiet MANIFEST.sha256"
echo "$root/$stage_id"
