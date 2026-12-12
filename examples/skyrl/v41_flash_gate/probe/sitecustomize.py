"""Start-up hook: with V41_PROBE_DIR set, every Python process of an arm installs v41_probe.
Read-only; any sitecustomize further down sys.path still runs."""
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
            spec = importlib.util.spec_from_file_location("_v41_chained_sitecustomize", candidate)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return


if os.environ.get("V41_PROBE_DIR"):
    try:
        import v41_probe

        v41_probe.install()
    except Exception as exc:  # noqa: BLE001 - a probe must never break the process it observes
        print(f"V41_PROBE_ERROR install {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
try:
    _chain()
except Exception as exc:  # noqa: BLE001
    print(f"V41_PROBE_ERROR chain {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
