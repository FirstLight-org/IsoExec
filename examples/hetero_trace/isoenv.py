#!/usr/bin/env python3
"""The process environment of every Enabled GPU process (vLLM engine and Megatron ranks), computed once on
the CPU and handed to the run through its launch environment (from the parallelism-matrix harness).

It is what IsoExec's host-independent launcher exports (``examples/verl_mrv2/env.py``):
``isoexec.runtimes.environment.resolved_environment(model)`` (the trainer kernel flags ``TRAINER_ENV``,
every declared flag the launching shell sets, ``VLLM_PLUGINS=isoexec``, Model Runner V2),
``vllm_patches.apply_vllm_isoexec_env`` and ``registration.engine_environment("FULL_AND_PIECEWISE")``.
The engine and the trainer get the same variables. The deployment's own declarations come from the
launching shell: ``ISOEXEC_OP_CLASS`` (this host's side), ``ISOEXEC_PIK_LEAVES`` (d_max, the same on both
hosts), ``ISOEXEC_HETERO_BUILD_DIR``. Kernel selections must be in place before a process imports CUDA
code, so they ride the environment, never an in-process setting.

``python isoenv.py --model PATH`` prints ``{"env", "function_flags", "record"}`` (run with
``CUDA_VISIBLE_DEVICES=""``). ``record`` is ``isoexec.ops._op_class.record()`` with the arch pinned to the
requested side's device, so a CPU process can refuse a bundle before a GPU is taken. It is the record of the
side the shell names, whatever GPU is present: ``score.py``'s launcher compares that side with the visible GPU,
and the GPU process checks again against its live device.
"""

from __future__ import annotations

import argparse
import json
import sys

CUDAGRAPH_MODE = "FULL_AND_PIECEWISE"
#: Variables of the resolver's output that describe the launching shell rather than IsoExec; the
#: launcher's own values stand.
SHELL = ("LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_LIB_PATH", "HF_HOME", "XDG_CACHE_HOME", "UV_CACHE_DIR", "TMPDIR",
         "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH", "TORCH_HOME",
         "PYTHONPYCACHEPREFIX", "WANDB_DIR", "CPATH", "MAX_JOBS")


def enabled_environment(model_path: str) -> dict[str, str]:
    from isoexec.runtimes.environment import resolved_environment
    from isoexec.runtimes.vllm.registration import engine_environment
    from isoexec.runtimes.vllm.vllm_patches import apply_vllm_isoexec_env

    env = resolved_environment(model_path)
    apply_vllm_isoexec_env(env)
    env.update(engine_environment(CUDAGRAPH_MODE))
    env["VLLM_PLUGINS"] = "isoexec"
    return {k: str(v) for k, v in env.items() if k not in SHELL}


def function_flags(env) -> dict[str, str]:
    """The declared FUNCTION flags of both sides that ``env`` sets (``isoexec/core/flags.py``): what an engine
    and a trainer must set identically. ``ISOEXEC_OP_CLASS`` is left out: the two hosts name different sides
    by design, and ``_op_class.record()`` is what is compared for it."""
    from isoexec.core import flags
    from isoexec.core.op_class_env import CLASS_ENV

    return {f.name: str(env[f.name]) for f in flags.FLAGS
            if f.disposition == flags.FUNCTION and "both" in f.sides and f.name in env and f.name != CLASS_ENV}


def pinned_record() -> dict | None:
    """``_op_class.record()`` of the side this process's environment requests, without a device: None when
    no class is requested or the request is ``hetero`` (the side is then the device's, known only on the GPU)."""
    import isoexec.ops._dispatch as dispatch
    from isoexec.core import op_class_env
    from isoexec.ops import _op_class

    name = op_class_env.requested_name()
    if name not in op_class_env.DEVICE_ARCH:
        return None
    dispatch.ARCH = op_class_env.DEVICE_ARCH[name]  # shadows the live-device lookup (this CPU process only)
    try:
        return _op_class.record()
    finally:
        del dispatch.ARCH


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="checkpoint directory")
    args = parser.parse_args(argv)
    env = enabled_environment(args.model)
    json.dump({"env": env, "function_flags": function_flags(env), "record": pinned_record()}, sys.stdout,
              indent=1, sort_keys=True)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
