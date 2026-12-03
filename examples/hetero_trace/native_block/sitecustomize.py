"""Native mode: make ``isoexec`` unimportable in every process that inherits PYTHONPATH.

The venv has IsoExec installed (editable) and registers its vLLM general plugins, so "Native" must not
rely on nobody importing it. With ``HT_BLOCK_ISOEXEC=1`` this finder sits first on ``sys.meta_path`` and
refuses ``isoexec`` and its submodules in the driver, the vLLM engine core and workers, and every trainer
rank (from the parallelism-matrix harness's ``native_block``).
"""

import os
import sys

if os.environ.get("HT_BLOCK_ISOEXEC") == "1":

    class _BlockIsoExec:
        def find_spec(self, name, path=None, target=None):
            if name == "isoexec" or name.startswith("isoexec."):
                raise ModuleNotFoundError(f"No module named {name!r} (blocked: Native mode, HT_BLOCK_ISOEXEC=1)",
                                          name=name)
            return None

    sys.meta_path.insert(0, _BlockIsoExec())
