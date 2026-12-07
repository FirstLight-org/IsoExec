"""Start-up hook of the three-arm comparison's resolved-value probe (v41_3arm_probe), identical in every arm.

The launcher puts this directory first on PYTHONPATH, so every Python process of the run (driver, Ray workers, vLLM
engine core and workers) imports it at start-up. With V41_3ARM_PROBE_DIR set it installs post-import hooks that
record what the process actually built (``v41_3arm_probe``); without it, it does nothing. It never changes a value
it observes. Any sitecustomize further down sys.path still runs.
"""
import os
import sys


def _chain():
    here = os.path.dirname(os.path.abspath(__file__))
    import importlib.util

    for entry in sys.path:
        if not entry or os.path.abspath(entry) == here:
            continue
        candidate = os.path.join(entry, "sitecustomize.py")
        if os.path.isfile(candidate):
            spec = importlib.util.spec_from_file_location("_v41_3arm_chained_sitecustomize", candidate)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return


if os.environ.get("V41_3ARM_PROBE_DIR"):
    try:
        import v41_3arm_probe

        v41_3arm_probe.install()
    except Exception as exc:  # noqa: BLE001 - a probe must never break the process it observes
        print(f"V41_3ARM_PROBE_ERROR install {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
try:
    _chain()
except Exception as exc:  # noqa: BLE001
    print(f"V41_3ARM_PROBE_ERROR chain {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
