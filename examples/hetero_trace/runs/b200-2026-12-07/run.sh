#!/bin/bash
# 4 x B200 (trainer TP4 + SP) rerun of the hetero trace scoring forward: IsoExec (bit-exact check + timing),
# stock Megatron with its defaults, and stock Megatron with its opt-in fusions; three rounds, interleaved.
# Usage: HT_RUN=... HT_VENV=... HT_MODEL=... CARDS=0,1,2,3 runs/b200-2026-12-07/run.sh
set -u
export HT_RUN=${HT_RUN:?} HT_VENV=${HT_VENV:?} HT_MODEL=${HT_MODEL:?}
export CUDA_HOME=/usr/local/cuda-13.0   # the toolkit the sm100_90 kernels and the H100 oracles are built with
cd "$(dirname "$0")/../../../.."
source examples/hetero_trace/env.sh
# kernel build caches (set HT_BUILD to reuse the kernels of an earlier run of this tree)
B=${HT_BUILD:-$HT_RUN/cache}
export ISOEXEC_HETERO_BUILD_DIR=$B/hetero TORCH_EXTENSIONS_DIR=$B/torch_ext CUDA_CACHE_PATH=$B/nv
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CARDS
E=$HT_TREE/examples/hetero_trace; T=$E/runs/h100-2026-12-07/trace
FUSED='{"gdn_pre_gated_delta_rule_fusion": true, "gdn_gated_output_norm_fusion": true, "bias_activation_fusion": true, "apply_rope_fusion": true}'
mkdir -p $HT_RUN
for r in a b c; do
  for arm in isoexec native native-fused; do
    out=$HT_RUN/$r/$arm; mkdir -p $HT_RUN/$r
    echo "=== $r $arm $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
    case $arm in
      isoexec) HT_NATIVE_TC_OVERRIDES='{}' ISOEXEC_OP_CLASS=sm100_90 python $E/score.py --mode enabled --model $HT_MODEL \
                 --bundle $T --tp 4 --sp --out $out > $HT_RUN/$r-$arm.log 2>&1 ;;
      native) HT_NATIVE_TC_OVERRIDES='{}' python $E/score.py --mode native --model $HT_MODEL \
                 --bundle $T --tp 4 --sp --out $out > $HT_RUN/$r-$arm.log 2>&1 ;;
      native-fused) HT_NATIVE_TC_OVERRIDES="$FUSED" python $E/score.py --mode native --model $HT_MODEL \
                 --bundle $T --tp 4 --sp --out $out > $HT_RUN/$r-$arm.log 2>&1 ;;
    esac
    rc=$?
    w=$(python3 -c "import json;d=json.load(open('$out/timing.json'));print(round(d['warm']['forward_tokens_per_s']))" 2>/dev/null)
    echo "rc=$rc $r $arm warm_tok_s=$w"
  done
done
echo "ALL DONE $(date +%T)"
