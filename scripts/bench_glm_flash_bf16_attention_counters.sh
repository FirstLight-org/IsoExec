#!/usr/bin/env bash
set -euo pipefail
output=${1:?report path}
checkpoint=${2:?official BF16 checkpoint}
lower=${3:-1}
upper=${4:-191}
# Set PYTHONPATH to the exact frozen runtime. Only this benchmark harness supplies the NVTX scope.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
metrics=(gpu__time_duration.sum dram__bytes_read.sum dram__bytes_write.sum
         lts__t_sectors_op_read.sum lts__t_sectors_op_write.sum
         smsp__inst_executed.sum smsp__inst_executed_pipe_tensor.sum smsp__inst_executed_pipe_fma.sum
         smsp__inst_executed_pipe_lsu.sum smsp__inst_executed_pipe_xu.sum
         smsp__sass_thread_inst_executed_op_ffma_pred_on.sum smsp__sass_thread_inst_executed_op_fmul_pred_on.sum
         smsp__sass_thread_inst_executed_op_fadd_pred_on.sum smsp__warps_active.avg.per_cycle_active
         smsp__warps_eligible.avg.per_cycle_active sm__warps_active.avg.pct_of_peak_sustained_active
         smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
         smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio
         smsp__average_warps_issue_stalled_wait_per_issue_active.ratio
         dram__throughput.avg.pct_of_peak_sustained_elapsed sm__throughput.avg.pct_of_peak_sustained_elapsed)
IFS=,
exec "${NCU:-ncu}" --nvtx --nvtx-include 'glm_kda_matched_decode/' --kernel-name-base demangled \
  --kernel-name 'regex:.*(decode_row_kernel|decode_state_rec_kernel|fused_recurrent_gated_delta_rule_fwd_kernel).*' \
  --launch-count 3 --clock-control none --cache-control none --metrics "${metrics[*]}" \
  --export "$output" --force-overwrite --kill yes \
  "${PYTHON:-python}" "$script_dir/bench_glm_flash_bf16_attention_kda_stock.py" \
  --checkpoint "$checkpoint" --heads 16 --batch 79 --decode-history-seed 8191 --decode-history-range "$lower" "$upper" --phase decode --rounds 1
