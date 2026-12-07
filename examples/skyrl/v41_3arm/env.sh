# Node environment of the four-B200 three-arm DeepSeek-V4.1-Flash low-bit comparison (run_v41_3arm.sh). Every arm,
# the preparation and the reports source this one file, so every process of every arm starts from the same
# environment; the launcher adds only the arm's own block. Override a path by exporting it before sourcing.
#   V41_3ARM_ROOT   persistent scratch and run root (the FlashInfer autotune cache and the prebuilt stores live here)
#   CKPT            the slice every arm trains (spec.CHECKPOINT); CKPT_MANIFEST its expected manifest (provenance refuses
#                   any other; a final launch refuses an override of either)
#   SKYRL_SRC       the SkyRL checkout every arm imports
#   RUNTIME         the runtime whose venv every arm runs
# Nothing here is arm specific, and nothing writes to / (full on this host): every cache, temp and Ray directory is
# under V41_3ARM_ROOT.
export V41_3ARM_ROOT=${V41_3ARM_ROOT:-/raid/user_data/akj2/v41-3arm/scratch/l4}
export RUNTIME=${RUNTIME:-/raid/user_data/akj2/isoexec-runtime-release-20261120}
export PY="$RUNTIME/venv/bin/python"
export CKPT=${CKPT:-/raid/user_data/akj2/v41-3arm/scratch/l4/ckpt/slice6be256n-decl}
export CKPT_MANIFEST=${CKPT_MANIFEST:-2d44980dfc294d12ff41f5096c5e1ce8e422cf7ba34abc119f7ea9edfe23e4d4}
export DATA_DIR=${DATA_DIR:-$V41_3ARM_ROOT/data/gsm8k}
export SKYRL_SRC=${SKYRL_SRC:-/raid/user_data/akj2/v41-skyrl-merge-wt}
# The toolkit of the runtime's receipt; the prebuilt store is keyed by its nvcc version (/usr/local/cuda is 13.5 here).
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.2}
export PATH="$CUDA_HOME/bin:$RUNTIME/venv/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=10.0a MAX_JOBS=16 CXX=/usr/bin/g++-13
# Caches and temporaries. XDG_CACHE_HOME holds vLLM's cache and with it the native engines' FlashInfer autotune results
# ($XDG_CACHE_HOME/vllm/flashinfer_autotune_cache/...): it must not change between the warm-up and the timed arms.
# Leave VLLM_CACHE_ROOT and VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR unset (either would move the autotune results).
c="$V41_3ARM_ROOT/cache"
export XDG_CACHE_HOME="$c/xdg" HF_HOME="$c/hf" TORCH_EXTENSIONS_DIR="$c/ext" TORCHINDUCTOR_CACHE_DIR="$c/inductor"
export TRITON_CACHE_DIR="$c/triton" CUDA_CACHE_PATH="$c/cuda" FLASHINFER_WORKSPACE_BASE="$c/fi" DG_JIT_CACHE_DIR="$c/dg"
export MPLCONFIGDIR="$c/mpl" WANDB_CACHE_DIR="$c/wandb" WANDB_CONFIG_DIR="$c/wandb-config"
export TMPDIR="$V41_3ARM_ROOT/tmp"
# Ray's sockets need a short path (sun_path is 108 bytes): a link in /tmp to the scratch directory.
export RAY_TMPDIR=/tmp/v41l4
unset c
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Ray counts every /dev/vfio/<N> group as a TPU chip (about one start in three registers TPU: 1 and no GPU).
export TPU_VISIBLE_CHIPS=
export RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES=2147483648
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" \
  "$CUDA_CACHE_PATH" "$FLASHINFER_WORKSPACE_BASE" "$DG_JIT_CACHE_DIR" "$MPLCONFIGDIR" "$WANDB_CACHE_DIR" \
  "$WANDB_CONFIG_DIR" "$TMPDIR" "$V41_3ARM_ROOT/ray"
[[ -L $RAY_TMPDIR ]] || ln -sfn "$V41_3ARM_ROOT/ray" "$RAY_TMPDIR"
