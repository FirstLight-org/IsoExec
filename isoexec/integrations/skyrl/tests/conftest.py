"""The SkyRL adapter's tests exercise a SkyRL checkout on the uv.lock that environments/default.toml pins.

Without SkyRL, or with a SkyRL that lacks the ``isoexec`` config field the adapter is called through (the
pinned SkyRL main commit itself included), none of them can run; they are left uncollected (or skipped, when
named explicitly) instead of failing.
"""

import importlib.util

import pytest


def _integrated_skyrl() -> bool:
    try:
        if importlib.util.find_spec("skyrl.train.config") is None:
            return False
        from skyrl.train.config import SkyRLTrainConfig
    except ImportError:
        return False
    return "isoexec" in SkyRLTrainConfig.__dataclass_fields__


_INTEGRATED = _integrated_skyrl()


def pytest_ignore_collect(collection_path, config):
    if not _INTEGRATED and collection_path.name.startswith("test_") and collection_path.suffix == ".py":
        return True
    return None


def pytest_pycollect_makemodule(module_path, parent):
    # Files named explicitly on the command line bypass pytest_ignore_collect; skip them before they import SkyRL.
    return None if _INTEGRATED else _WithoutSkyRL.from_parent(parent, path=module_path)


class _WithoutSkyRL(pytest.Module):
    def collect(self):
        pytest.skip("needs a SkyRL with the isoexec config field (environments/default.toml)", allow_module_level=True)
