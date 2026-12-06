# Paths and container wrapper shared by the DeltaAI launchers. Source, do not execute.
# The runtime is the aarch64 GH200 venv built from the SkyRL d8700468 lock (vLLM 0.33.0,
# megatron-core 0.21, Megatron-Bridge 0.8, torch per runtime receipt; vLLM 0.33.0 asserted by the scripts).
PM_ROOT=${PM_ROOT:-/projects/bitj/hchen61/parallelism-matrix}
PM_RUNTIME=${PM_RUNTIME:-/work/nvme/bitj/hchen61/hpc/env-deltaai-arm64/verl-mrv2-runtime}
PM_SIF=${PM_SIF:-/sw/user/NGC_containers/pytorch_26.01-py3.sif}
PM_MODEL=${PM_MODEL:-$PM_ROOT/model/Qwen3.5-35B-A3B-59d61f3ce65a6d9863b86d2e96597125219dc754}
PM_FIXTURE=${PM_FIXTURE:-$PM_ROOT/fixture.json}
PM_RESULTS=${PM_RESULTS:-$PM_ROOT/results}
PM_HF_HOME=${PM_HF_HOME:-/work/nvme/bitj/hchen61/hpc/env-deltaai-arm64/hf-home}
PM_PY=/opt/isoexec-runtime/venv/bin/python
# The DeltaAI login node's python3 is 3.6; the harness needs >= 3.8 on the host. PM_HOST_BIN holds a
# python3 link to a newer interpreter (for example the uv-managed CPython 3.12).
PM_HOST_BIN=${PM_HOST_BIN:-$PM_ROOT/hostbin}
if [[ -x $PM_HOST_BIN/python3 ]]; then PATH=$PM_HOST_BIN:$PATH; fi
python3 -c 'import sys; sys.exit(sys.version_info < (3, 8))' \
  || { echo "host python3 >= 3.8 required (set PM_HOST_BIN)" >&2; return 2; }
# Ordered-CP data root: Triton 3.8 overlay and compile caches shared with the CP qualification.
PM_CP_DATA=${PM_CP_DATA:-/work/nvme/bitj/hchen61/hpc/env-deltaai-arm64/ordered-cp-data}

# pm_exec STAGE_DIR MODE CMD...: run CMD in the container with the staged harness.
# The stage holds harness/ (this example directory) and isoexec/ (git archive of the pinned
# commit). Enabled puts the staged IsoExec first on PYTHONPATH; Native leaves it off, and the
# Native scripts additionally refuse any imported isoexec module and disable vLLM plugins.
pm_exec() {
  local stage=$1 mode=$2; shift 2
  test -f "$PM_RUNTIME/receipt.json" || { echo "runtime receipt missing: $PM_RUNTIME" >&2; return 2; }
  test -f "$stage/STAGE.json" || { echo "not a stage directory: $stage" >&2; return 2; }
  local sha path
  sha=$(sed -n 's/.*"isoexec_sha": *"\([0-9a-f]*\)".*/\1/p' "$stage/STAGE.json")
  case $mode in
    enabled) path=/stage/isoexec:/stage/harness ;;
    native) path=/stage/harness ;;
    *) echo "mode must be enabled or native: $mode" >&2; return 2 ;;
  esac
  # Same runtime environment as the ordered-CP qualification launcher (run_delta.py): the isolated
  # Triton 3.8 overlay, the venv's CUDA libraries and persistent compile caches.
  local overlay=$PM_CP_DATA/runtime-overlay cache=$PM_CP_DATA/cache cuda_home site
  test -d "$overlay/triton" || { echo "Triton overlay missing: $overlay" >&2; return 2; }
  path=$overlay:$path
  cuda_home=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["host"]["cuda_home"])' "$PM_RUNTIME/receipt.json")
  site=/opt/isoexec-runtime/venv/lib/python3.12/site-packages
  # Native only: Transformer Engine's loader (transformer_engine/common/__init__.py,
  # _load_cuda_library) tries CUDNN_HOME, CUDNN_PATH, CUDA_HOME, CUDA_PATH, /usr/local/cuda, then
  # dlopen("libcudnn.so"), before the venv's nvidia packages, so it binds the image's cuDNN 9.17.1
  # while torch uses the venv's 9.20, and TE fused attention (Native Megatron) fails with
  # CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED. Point it at the venv's cuDNN, the one torch loads.
  # Enabled does not call TE attention, so its environment stays unchanged.
  local -a mode_env=()
  if [[ $mode == native ]]; then mode_env=(--env "CUDNN_HOME=$site/nvidia/cudnn"); fi
  env -u CXX -u VIRTUAL_ENV -u PYTHONHOME -u UV_PROJECT_ENVIRONMENT -u RAY_ADDRESS \
  apptainer exec --nv --bind /projects:/projects --bind /work/nvme:/work/nvme \
    --bind "$PM_RUNTIME:/opt/isoexec-runtime" --bind "$stage:/stage:ro" \
    --env "PYTHONPATH=$path" --env "HF_HOME=$PM_HF_HOME" --env "HF_HUB_OFFLINE=1" \
    --env "PYTHONNOUSERSITE=1" --env "ISOEXEC_SOURCE_SHA=$sha" --env "PM_MODE=$mode" \
    --env "CUDA_HOME=$cuda_home" --env "OMP_NUM_THREADS=1" --env "NCCL_DEBUG=WARN" \
    --env "NUMBA_CACHE_DIR=$cache/numba" --env "TRITON_CACHE_DIR=$cache/triton" \
    --env "TORCH_EXTENSIONS_DIR=$cache/torch-extensions" --env "CUTE_DSL_CACHE_DIR=$cache/cute" \
    --env "MAX_JOBS=8" --env "PYTHONUNBUFFERED=1" --env "VLLM_WORKER_MULTIPROC_METHOD=spawn" \
    --env "VLLM_USE_FLASHINFER_SAMPLER=0" --env "RAY_USAGE_STATS_ENABLED=0" --env "RAY_DEDUP_LOGS=0" \
    --env "VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY=ISOEXEC_,TRITON_,TORCH_,CUTE_,NUMBA_" \
    --env "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY=PYTHONPATH,LD_LIBRARY_PATH,CUDA_HOME" \
    --env "LD_LIBRARY_PATH=$site/torch/lib:$site/nvidia/cu13/lib:$site/nvidia/nccl/lib:$site/nvidia/cudnn/lib:$site/nvidia/nvshmem/lib:/.singularity.d/libs" \
    ${mode_env[@]+"${mode_env[@]}"} "$PM_SIF" "$@"
}
