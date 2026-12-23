"""Tests that call into verl request the ``verl`` fixture. verl is not part of environments/default.toml:
put the checkout examples/verl_mrv2/run_case.sh names on PYTHONPATH to run them. Only an absent verl skips;
a verl that is present but cannot be imported (``pytest.importorskip`` would hide it) fails.
"""

import importlib.util

import pytest


@pytest.fixture
def verl():
    if importlib.util.find_spec("verl") is None:
        pytest.skip("needs the verl checkout examples/verl_mrv2/run_case.sh names")
