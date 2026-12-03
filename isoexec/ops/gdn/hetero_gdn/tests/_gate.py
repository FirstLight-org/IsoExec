"""Device gates of the heterogeneous GDN batteries: a side's tests run on that side's device and skip elsewhere."""

from __future__ import annotations

import pytest


def _arch() -> str | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        from isoexec.core.arch import live_device_arch

        return live_device_arch()
    except Exception:  # noqa: BLE001 -- no usable device is an answer here
        return None


ARCH = _arch()
HOPPER = pytest.mark.skipif(ARCH != "sm90", reason="the sm90_100 side runs on sm90 (Hopper) devices only")
BLACKWELL = pytest.mark.skipif(ARCH != "sm100", reason="the sm100_90 side runs on sm100 (Blackwell) devices only")
EITHER = pytest.mark.skipif(ARCH not in ("sm90", "sm100"), reason="needs an sm90 or sm100 device")


#: The executions of the recipe the live device's side binds (``hetero_recipe.EXECUTIONS``): the Hopper side has
#: two -- its pool and autograd forward are the Hopper execution, the portable one is what Blackwell runs.
EXECUTIONS = ("hopper", "portable") if ARCH == "sm90" else ("tcgen05", "portable")


def build_pool(execution: str, **kw):
    """The engine state whose records belong to ``execution``."""
    from isoexec.ops.gdn.hetero_gdn import engine_state

    return {"hopper": engine_state.build_hopper_gdn, "tcgen05": engine_state.build_hopper_gdn,
            "portable": engine_state.build_hetero_gdn}[execution](**kw)


def trainer_core(execution: str):
    """The trainer core (autograd forward + backward) of ``execution``."""
    from isoexec.ops.gdn.hetero_gdn import hopper_integration, integration

    return {"hopper": hopper_integration.gdn_core, "tcgen05": hopper_integration.gdn_core,
            "portable": integration.gdn_core}[execution]


def execution_ops(execution: str):
    from isoexec.ops.gdn.hetero_gdn import ops, ops_hopper

    return {"hopper": ops_hopper, "tcgen05": ops_hopper, "portable": ops}[execution]


def tier() -> str:
    """``ISOEXEC_HETERO_GDN_TIER=full`` runs the whole corpus (minutes); the default is the smoke subset."""
    import os

    value = os.environ.get("ISOEXEC_HETERO_GDN_TIER", "smoke")
    if value not in ("smoke", "full"):
        raise ValueError(f"ISOEXEC_HETERO_GDN_TIER={value!r}: smoke or full")
    return value
