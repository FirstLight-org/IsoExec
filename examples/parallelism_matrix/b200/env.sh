# Paths and process environment for one 8xB200 node (GKE pod, no Slurm, no container). Source, do
# not execute. Mirrors deltaai/env.sh: pm_exec STAGE MODE CMD... runs CMD with the staged harness,
# and Enabled puts the staged IsoExec first on PYTHONPATH.
PM_ROOT=${PM_ROOT:-/mnt/local_storage/psweep}
PM_RUNTIME=${PM_RUNTIME:-$PM_ROOT/runtime-fl}       # make setup-dev ISOEXEC_ROOT=$PM_RUNTIME (FirstLight checkout)
PM_MODEL=${PM_MODEL:-$PM_ROOT/models/Qwen3.5-35B-A3B-59d61f3ce65a6d9863b86d2e96597125219dc754}
PM_FIXTURE=${PM_FIXTURE:-$PM_ROOT/fixture.json}
PM_RESULTS=${PM_RESULTS:-$PM_ROOT/results}
PM_HF_HOME=${PM_HF_HOME:-$PM_ROOT/hf}
PM_CUDA_HOME=${PM_CUDA_HOME:-/mnt/local_storage/glm53/cuda-13.0}  # node's CUDA 13.0 toolkit, read only
PM_PY=$PM_RUNTIME/venv/bin/python
# One node holds all eight GPUs, so 8-GPU cases are single-node (cases.GPUS_PER_NODE).
export PM_GPUS_PER_NODE=8 PM_MAX_GPUS=${PM_MAX_GPUS:-8}

pm_exec() {
  local stage=$1 mode=$2; shift 2
  test -f "$PM_RUNTIME/receipt.json" || { echo "runtime receipt missing: $PM_RUNTIME" >&2; return 2; }
  test -f "$stage/STAGE.json" || { echo "not a stage directory: $stage" >&2; return 2; }
  local sha path site cache=$PM_RUNTIME/cache
  sha=$(sed -n 's/.*"isoexec_sha": *"\([0-9a-f]*\)".*/\1/p' "$stage/STAGE.json")
  case $mode in
    enabled) path=$stage/isoexec:$stage/harness ;;
    native) path=$stage/harness ;;
    *) echo "mode must be enabled or native: $mode" >&2; return 2 ;;
  esac
  site=$PM_RUNTIME/venv/lib/python3.12/site-packages
  local -a mode_env=()
  if [[ $mode == native ]]; then mode_env=("CUDNN_HOME=$site/nvidia/cudnn"); fi
  # The pod's default LD_LIBRARY_PATH starts with the image's CUDA 12.9 compat libcuda; drop it so
  # the driver's own (580, CUDA 13.0) libcuda is used, as the GLM launcher does. IsoExec's CUDA
  # extensions link -lcuda against the toolkit's stub (LIBRARY_PATH). /usr/local/nvidia/lib64 also holds
  # GKE's gIB NCCL net/tuner/profiler plugins; one node needs none, and the tuner fails NCCL init.
  env -u CXX -u VIRTUAL_ENV -u PYTHONHOME -u UV_PROJECT_ENVIRONMENT -u RAY_ADDRESS \
    PATH="$PM_RUNTIME/venv/bin:$PM_CUDA_HOME/bin:/usr/local/nvidia/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
    LIBRARY_PATH="$PM_CUDA_HOME/lib64/stubs" PYTHONPATH="$path" HF_HOME="$PM_HF_HOME" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 \
    ISOEXEC_SOURCE_SHA="$sha" HARNESS_SOURCE_SHA="$sha" PM_MODE="$mode" ISOEXEC_ROOT="$PM_RUNTIME" \
    CUDA_HOME="$PM_CUDA_HOME" TORCH_CUDA_ARCH_LIST=10.0a OMP_NUM_THREADS=1 NCCL_DEBUG=WARN \
    NCCL_TUNER_PLUGIN=none NCCL_NET_PLUGIN=none NCCL_PROFILER_PLUGIN=none \
    CUDA_DEVICE_MAX_CONNECTIONS=1 SKYRL_PYTHONPATH_EXPORT=1 SKYRL_LD_LIBRARY_PATH_EXPORT=1 \
    RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 PYTHONDONTWRITEBYTECODE=1 \
    UV_CACHE_DIR="$cache/uv" TRITON_CACHE_DIR="$cache/triton" TORCH_EXTENSIONS_DIR="$cache/torch-extensions" \
    TORCHINDUCTOR_CACHE_DIR="$cache/inductor" CUDA_CACHE_PATH="$cache/cuda" CUTE_DSL_CACHE_DIR="$cache/cute" \
    XDG_CACHE_HOME="$cache/xdg" NUMBA_CACHE_DIR="$cache/numba" \
    MAX_JOBS=32 PYTHONUNBUFFERED=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 \
    RAY_USAGE_STATS_ENABLED=0 RAY_DEDUP_LOGS=0 \
    LD_LIBRARY_PATH="$site/torch/lib:$site/nvidia/cu13/lib:$site/nvidia/nccl/lib:$site/nvidia/cudnn/lib:$site/nvidia/nvshmem/lib:/usr/local/nvidia/lib64" \
    ${mode_env[@]+"${mode_env[@]}"} "$@"
}
