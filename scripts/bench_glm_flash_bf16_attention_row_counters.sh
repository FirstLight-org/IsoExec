#!/usr/bin/env bash
set -euo pipefail
report=${1:?NCU report prefix}
checkpoint=${2:?official BF16 model}
control=${3:?frozen checkout with the original CUDA sources}
lower=${4:-127}
upper=${5:-127}
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
metrics=(gpu__time_duration.sum dram__bytes_read.sum dram__bytes_write.sum
         smsp__inst_executed.sum l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
         l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
         l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum
         l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum)
kernel=decode_row_kernel
if [[ "${6:-row}" == state ]]; then
  kernel=decode_state_rec_kernel
  metrics=(gpu__time_duration.sum dram__bytes_read.sum dram__bytes_write.sum smsp__inst_executed.sum
           l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum
           l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum)
fi
IFS=,
exec "${NCU:-ncu}" --nvtx --nvtx-include 'glm_kda_source_next_row/' --kernel-name-base demangled \
    --kernel-name "regex:.*::${kernel}.*" --launch-count 2 --clock-control none --cache-control none \
    --metrics "${metrics[*]}" --export "$report" --force-overwrite --kill yes \
    "${PYTHON:-python}" "$scripts/bench_glm_flash_bf16_attention_kda_source.py" --checkpoint "$checkpoint" \
    --heads 16 --batch 79 --rounds 1 \
    --control-tree "$control" --decode-history-seed 8191 --decode-history-range "$lower" "$upper" --fixed-history
