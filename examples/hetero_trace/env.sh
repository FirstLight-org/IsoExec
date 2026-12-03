# Environment of a hetero_trace run. Source it, then set this host's side:
#   export ISOEXEC_OP_CLASS=sm90_100     (Hopper)      export ISOEXEC_OP_CLASS=sm100_90     (Blackwell)
# On another host set HT_RUN, HT_VENV and HT_MODEL first; everything written at run time goes under HT_RUN.
export HT_RUN=${HT_RUN:-/mnt/local_storage/work/hetero-trace-run}
export HT_VENV=${HT_VENV:-/mnt/local_storage/venvs/isoexec-skyrl/venv}
export HT_MODEL=${HT_MODEL:-/mnt/local_storage/models/Qwen3.8-27B}
export HT_TREE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)
[ -f /mnt/local_storage/env.sh ] && source /mnt/local_storage/env.sh
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$HT_VENV/bin:$CUDA_HOME/bin:$PATH
unset PYTHONPATH   # record.py / score.py put this tree first themselves (isolation.mode_env)
# Build and JIT caches of this experiment (the build key of a heterogeneous kernel hashes its sources).
export ISOEXEC_HETERO_BUILD_DIR=$HT_RUN/cache/hetero
export TORCH_EXTENSIONS_DIR=$HT_RUN/cache/torch_ext
export TRITON_CACHE_DIR=$HT_RUN/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$HT_RUN/cache/torchinductor
export XDG_CACHE_HOME=$HT_RUN/cache/xdg
export VLLM_CACHE_ROOT=$HT_RUN/cache/vllm
export PYTHONDONTWRITEBYTECODE=1
# The deployment's declarations, identical on both hosts: d_max of the row-parallel K axis (the largest TP
# either side runs; 4 is what the H100 whole-model validation ran) and a complete class (no arch-family
# fallback). score.py also takes the engine's function flags from the bundle and refuses a conflict.
export ISOEXEC_PIK_LEAVES=${ISOEXEC_PIK_LEAVES:-4}
export ISOEXEC_OP_CLASS_INCOMPLETE=0
