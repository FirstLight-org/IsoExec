"""This directory's schedule binding (conftest.py) must not leak into tests that run after it in the same process.

The conftest rebinds spec.py's declarations (longest context 512, no target batch) for this package's tests. As a
session fixture it stayed in force until the session ended, so every test collected after this directory saw a
512-key context instead of the production declarations. Run one test of this package and then a probe outside it,
in a fresh pytest process: the probe must see the values spec.py had at import.
"""

import subprocess
import sys
from pathlib import Path

PROBE = '''
from isoexec.ops.attention.mla_sm90 import fwd, spec

def _state():
    return (spec.LONGEST_CONTEXT, spec.TARGET_BATCH, spec.LANE_ACCUMULATORS, spec.LANE_BLOCK, fwd.segment_span())

AT_IMPORT = _state()  # collection runs before any fixture

def test_production_declarations_after_the_mla_package():
    assert _state() == AT_IMPORT
'''


def test_binding_is_undone_after_this_package(tmp_path):
    here = Path(__file__).resolve()
    root = here.parents[5]
    probe = tmp_path / "test_probe_after_mla.py"
    probe.write_text(PROBE)
    first = f"{here.parent / 'test_contract_cpu.py'}::test_this_package_declares_no_impl_and_the_family_declares_it"
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(root),
                        first, str(probe)], cwd=root, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "2 passed" in r.stdout, r.stdout[-3000:] + r.stderr[-2000:]
