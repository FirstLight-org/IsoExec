"""norms_sm90 forward: the bound schedule against the policy, the kernels' plan code and the oracle.

CPU only, no extension build: the plan values are read from ``csrc/plan.h`` and ``csrc/launch_fwd.cu`` as text.
Fails if the segment differs from :func:`isoexec.ops.schedule_policy.reduce` on the reducer specification
declared in ``spec.py``, if ``fwd_lanes`` or the oracle's ``lanes`` differ from the policy's lanes, if a launcher
takes its lanes from anywhere but ``fwd_lanes``, if an execution plan runs other lanes, or if the stated DAG
differs from the oracle's ``row_sum_of_squares``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from isoexec.ops import schedule_policy as policy
from isoexec.ops.norms.norms_sm90 import reference as R
from isoexec.ops.norms.norms_sm90 import schedule, spec

PKG = Path(__file__).resolve().parents[1]
PLAN = (PKG / "csrc" / "plan.h").read_text()
LAUNCH = (PKG / "csrc" / "launch_fwd.cu").read_text()
FWD = (PKG / "csrc" / "fwd.cuh").read_text()

SUPPORTED = (128, 384) + tuple(range(256, 16384 + 1, 256))


def _body(name: str, text: str = PLAN) -> str:
    m = re.search(r"inline\s+[\w:]+\s+" + name + r"\s*\([^)]*\)\s*\{", text)
    assert m, name
    depth, i = 1, m.end()
    while depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return " ".join(text[m.end(): i - 1].split())


def _header_lanes(n: int) -> tuple[int, int]:
    """``plan.h::fwd_lanes`` with its constants read from the header."""
    m = re.fullmatch(
        r"if \(n % (\d+) == 0\) return \{(\d+), int\(n / (\d+)\)\}; TORCH_CHECK\(n == (\d+) \|\| n == (\d+),.*\); "
        r"return \{(\d+), int\(n / (\d+)\)\};", _body("fwd_lanes"))
    assert m, _body("fwd_lanes")
    mod, la, da, n1, n2, lb, db = map(int, m.groups())
    if n % mod == 0:
        return la, n // da
    assert n in (n1, n2)
    return lb, n // db


def test_the_declared_reducer_is_the_one_both_forwards_use():
    assert spec.RMS_REDUCER == {"block": 8, "min_segment": None, "max_segments": None, "occupancy": None,
                                "accumulators": 32}
    assert spec.GATED_REDUCER == spec.RMS_REDUCER
    assert policy.lanes(spec.RMS_REDUCER["accumulators"]) == 32


@pytest.mark.parametrize("n", SUPPORTED)
def test_the_segment_is_the_policy_output(n):
    seg = schedule.segment(n)
    assert seg == policy.reduce(n, b=8) == policy.Segments(n, 1, "tree")
    ell, k = schedule.lanes(n)
    cols = sorted(c for lane in range(ell) for c in schedule.members(n, lane))
    assert cols == list(range(seg.S)) and ell * k * 8 == seg.S


def test_supported_widths_are_the_headers():
    assert "return n > 0 && (n % 256 == 0 || n == 128 || n == 384);" in _body("fwd_supported")
    for n in range(0, 16385):
        assert schedule.supported(n) == (n in SUPPORTED), n


def test_the_bound_lanes_are_the_policys_on_every_width():
    """``fwd_lanes`` (header) == the oracle's table == the largest power of two <= policy.lanes(32) dividing
    S / 8, on every supported width."""
    for n in SUPPORTED:
        want = (schedule.pow2_dividing(n // 8, policy.lanes(32)), None)
        want = (want[0], n // (8 * want[0]))
        assert schedule.lanes(n) == _header_lanes(n) == R.lanes(n) == want, n
        assert schedule.lanes(n, spec.GATED_REDUCER) == want, n


def test_every_launcher_takes_its_lanes_from_fwd_lanes():
    for fn in ("launch_rms_fwd", "launch_gated_fwd"):
        body = LAUNCH[LAUNCH.index("void " + fn + "("):]
        body = body[: body.index("\n}\n")]
        assert "Lanes l = fwd_lanes(x.size(1));" in body, fn
        assert re.search(r"if \(l\.K == KK && l\.L == LL\)", body), fn
    # every instantiated (K, L) is the policy's for its width
    for macro in ("FWD_WIDTHS", "GATED_WIDTHS"):
        block = LAUNCH[LAUNCH.index("#define " + macro + "(X)"):].split("\n\n", 1)[0].split("\n//", 1)[0]
        for k, ell in re.findall(r"X\((\d+), (\d+)\)", block):
            n = int(k) * int(ell) * 8
            assert schedule.lanes(n) == (int(ell), int(k)), (macro, k, ell)


def test_the_execution_plans_run_the_same_lanes():
    """The wide and staged plans are compiled for L = 32 only and taken only when fwd_lanes gives 32; their
    lane count is a constant of the kernel, not a plan parameter."""
    run = LAUNCH[LAUNCH.index("void run_rms("):]
    assert run.index("if constexpr (L == 32 && K >= 4)") < run.index("rms_fwd_wide<")
    assert len(re.findall(r"constexpr int L = 32, N = 8 \* L \* K", FWD)) == 2
    assert "fwd_threads({L, K}, a.M)" in LAUNCH


@pytest.mark.parametrize("n", (128, 384, 512, 2048, 4096, 5120))
def test_the_stated_dag_is_the_oracle(n):
    g = torch.Generator().manual_seed(n)
    x = (torch.randn(6, n, generator=g) * torch.logspace(-20, 20, n).flip(0)[None]).to(torch.bfloat16)
    x[0] = 0
    assert torch.equal(schedule.evaluate(x).view(torch.int32), R.row_sum_of_squares(x).view(torch.int32))
