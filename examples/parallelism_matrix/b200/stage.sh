#!/bin/bash
# Build an immutable stage of the committed HEAD of this checkout under $PM_ROOT (one B200 node):
#   b200/stage.sh            -> prints the stage path
# Same layout as deltaai/stage.sh: isoexec/ and harness/ (this example directory), STAGE.json.
set -euo pipefail
source "$(dirname "$0")/env.sh"
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
test -z "$(git -C "$repo" status --porcelain)" || { echo "dirty tree; commit first" >&2; exit 2; }
sha=$(git -C "$repo" rev-parse HEAD)
dir="$PM_ROOT/stage-${sha:0:12}"
[[ ! -e $dir ]] || { echo "$dir exists; stages are immutable" >&2; exit 2; }
mkdir -p "$dir/isoexec" "$dir/harness"
git -C "$repo" archive "$sha" isoexec | tar -x -C "$dir/isoexec"
git -C "$repo" archive "$sha" examples/parallelism_matrix | tar -x -C "$dir/harness" --strip-components=2
( cd "$dir" && find harness isoexec -type f -print0 | sort -z | xargs -0 sha256sum > MANIFEST.sha256 )
printf '{"isoexec_sha": "%s", "stage_id": "stage-%s", "created_at": "%s"}\n' "$sha" "${sha:0:12}" "$(date -u +%FT%TZ)" \
  > "$dir/STAGE.json"
chmod -R a-w "$dir/harness" "$dir/STAGE.json" "$dir/MANIFEST.sha256"
echo "$dir"
