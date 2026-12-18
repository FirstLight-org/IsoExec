"""Bind the recipe's schedule for this package's tests: a declared longest context of ISOEXEC_MLA_SM90_SEG keys (default
512, so long rows cross many segments) with no target batch, so the policy's span is that value (rule 3, G = 1).
ISOEXEC_MLA_SM90_LANES / ISOEXEC_MLA_SM90_LANE_BLOCK rebind the lane declarations (refused while the leaf program
runs one lane). Every path (kernel, trainer op, resolution) reads the bound values.

The binding is package-scoped: it is undone when the last test of this directory finishes, so tests collected
after it in the same process (other packages, the engine/trainer suites) see spec.py's production declarations."""

import os

import pytest


_NAMES = ("LONGEST_CONTEXT", "TARGET_BATCH", "LANE_ACCUMULATORS", "LANE_BLOCK")
_DECLARED = {}


@pytest.fixture
def declared_spec(monkeypatch):
    """spec.py's own declarations for one test (the package's test bindings undone), rebound before and after."""
    from isoexec.ops.attention.mla_sm90 import fwd, spec

    for name, value in _DECLARED.items():
        monkeypatch.setattr(spec, name, value)
    fwd.bind_schedule()
    yield
    monkeypatch.undo()
    fwd.bind_schedule()


@pytest.fixture(scope="package", autouse=True)
def bound_schedule():
    from isoexec.ops.attention.mla_sm90 import fwd, spec

    _DECLARED.update({name: getattr(spec, name) for name in _NAMES})
    saved = (spec.LONGEST_CONTEXT, spec.TARGET_BATCH, spec.LANE_ACCUMULATORS, spec.LANE_BLOCK)
    spec.LONGEST_CONTEXT = int(os.environ.get("ISOEXEC_MLA_SM90_SEG", 512))
    spec.TARGET_BATCH = None
    if os.environ.get("ISOEXEC_MLA_SM90_LANES"):
        spec.LANE_ACCUMULATORS = int(os.environ["ISOEXEC_MLA_SM90_LANES"])
    block = int(os.environ.get("ISOEXEC_MLA_SM90_LANE_BLOCK", 0))
    if not block:
        block = spec.LANE_BLOCK
        while block > spec.PAIR and block * (spec.LANE_ACCUMULATORS or 1) > spec.LONGEST_CONTEXT:
            block //= 2
    spec.LANE_BLOCK = block
    fwd.bind_schedule()
    yield fwd.segment_span()
    spec.LONGEST_CONTEXT, spec.TARGET_BATCH, spec.LANE_ACCUMULATORS, spec.LANE_BLOCK = saved
    fwd.bind_schedule()
