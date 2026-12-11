"""norms_sm90 forward: the bound schedule against the policy, the kernels' plan code and the oracle.

CPU only, no extension build: the plan values are read from ``csrc/plan.h`` and ``csrc/launch_fwd.cu`` as text.
Fails if the reducer specifications are not the ones :mod:`isoexec.ops.schedule_policy` states (``NORMS_SM90``),
if the segment differs from :func:`isoexec.ops.schedule_policy.reduce` on them, if ``fwd_lanes`` / ``gated_lanes`` or
the oracles' ``lanes`` differ from ``policy.segment_lanes``, if a launcher takes its lanes from anywhere else, if an
instantiated kernel runs other lanes, or if the stated DAG differs from the oracles' ``row_sum_of_squares``. The
old RMS recipe (v1, 32 lanes) is checked to be a DIFFERENT DAG wherever the policy gives more lanes.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from isoexec.ops import schedule_policy as policy
from isoexec.ops.norms.norms_sm90 import reference as R1
from isoexec.ops.norms.norms_sm90 import reference_v2 as R2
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


def _header_chains(k: int, cap: int) -> int:
    """``plan.h::fwd_chains`` with its constants read from the header."""
    m = re.search(r"constexpr int fwd_chains\(int K, int cap\) \{ return cap >= (\d+) && K % (\d+) == 0 \? (\d+) : "
                  r"cap >= (\d+) && K % (\d+) == 0 \? (\d+) : 1; \}", PLAN)
    assert m, "fwd_chains"
    c4, m4, a4, c2, m2, a2 = map(int, m.groups())
    return a4 if cap >= c4 and k % m4 == 0 else a2 if cap >= c2 and k % m2 == 0 else 1


def _header_lanes(n: int, which: str = "fwd_lanes") -> tuple[int, int, int]:
    """``plan.h::fwd_lanes`` / ``gated_lanes`` -> ``fold_lanes`` with the constants read from the header:
    ``(L, K, A)`` of the 32-thread chunk addressing."""
    cap = int(re.search(r"constexpr int k" + ("Rms" if which == "fwd_lanes" else "Gated") + r"Accumulators = (\d+);",
                        PLAN).group(1))
    assert _body(which) == f"return fold_lanes(n, k{'Rms' if which == 'fwd_lanes' else 'Gated'}Accumulators);"
    m = re.fullmatch(
        r"if \(n % (\d+) == 0\) return \{(\d+), int\(n / (\d+)\), fwd_chains\(int\(n / (\d+)\), cap\)\}; "
        r"TORCH_CHECK\(n == (\d+) \|\| n == (\d+),.*\); return \{(\d+), int\(n / (\d+)\), 1\};", _body("fold_lanes"))
    assert m, _body("fold_lanes")
    mod, la, da, da2, n1, n2, lb, db = map(int, m.groups())
    if n % mod == 0:
        assert da == da2
        return la, n // da, _header_chains(n // da, cap)
    assert n in (n1, n2)
    return lb, n // db, 1


def test_the_reducers_are_the_policys():
    assert policy.NORMS_SM90["rms"] == {"block": 8, "min_segment": None, "max_segments": None, "occupancy": None,
                                        "accumulators": 128}
    assert policy.NORMS_SM90["gated"] == {"block": 8, "min_segment": None, "max_segments": None, "occupancy": None,
                                          "accumulators": 32}
    assert spec.RMS_REDUCER is policy.NORMS_SM90["rms"] and spec.GATED_REDUCER is policy.NORMS_SM90["gated"]
    assert R2.REDUCER is policy.NORMS_SM90["rms"]
    assert policy.lanes(spec.RMS_REDUCER["accumulators"]) == 128 and policy.lanes(spec.GATED_REDUCER["accumulators"]) == 32
    # the header's accumulators are the policy's
    assert f"constexpr int kRmsAccumulators = {spec.RMS_REDUCER['accumulators']};" in PLAN
    assert f"constexpr int kGatedAccumulators = {spec.GATED_REDUCER['accumulators']};" in PLAN
    assert spec.RECIPE_VERSION == 2 and spec.GATED_RECIPE_VERSION == 1


@pytest.mark.parametrize("n", SUPPORTED)
def test_the_segment_is_the_policy_output(n):
    for red in (spec.RMS_REDUCER, spec.GATED_REDUCER):
        seg = schedule.segment(n, red)
        assert seg == policy.reduce(n, b=8) == policy.Segments(n, 1, "tree")
        ell, k = schedule.lanes(n, red)
        cols = sorted(c for lane in range(ell) for c in schedule.members(n, lane, red))
        assert cols == list(range(seg.S)) and ell * k * 8 == seg.S


def test_supported_widths_are_the_headers():
    assert "return n > 0 && (n % 256 == 0 || n == 128 || n == 384);" in _body("fwd_supported")
    for n in range(0, 16385):
        assert schedule.supported(n) == (n in SUPPORTED), n


def test_the_bound_lanes_are_the_policys_on_every_width():
    """``fwd_lanes`` (header) == the v2 oracle == ``policy.segment_lanes(S, 8, 128)``, and ``gated_lanes`` == the
    v1 oracle == ``policy.segment_lanes(S, 8, 32)``, on every supported width."""
    for n in SUPPORTED:
        for red, which, oracle in ((spec.RMS_REDUCER, "fwd_lanes", R2), (spec.GATED_REDUCER, "gated_lanes", R1)):
            ell = policy.segment_lanes(n, 8, red["accumulators"])
            want = (ell, n // (8 * ell))
            assert schedule.lanes(n, red) == oracle.lanes(n) == want, (n, which)
            t, k, a = _header_lanes(n, which)
            assert (t * a, k // a) == want and k % a == 0 and t <= 32, (n, which)
            assert schedule.threads(n, red) == (t, k, a), (n, which)


def test_recipe_v1_is_a_different_dag_where_the_policy_gives_more_lanes():
    """The old RMS recipe (32 lanes) is rejected wherever the policy's 128 accumulators give more lanes: the
    membership differs, so the old kernel is not the bound schedule (the PTX checker rejects it as a mutant)."""
    differ = [n for n in SUPPORTED if R1.lanes(n) != R2.lanes(n)]
    assert 2048 in differ and 5120 in differ and 512 in differ
    assert not {128, 256, 384, 768} & set(differ)
    for n in differ:
        assert schedule.members(n, 1) != schedule.members(n, 1, spec.GATED_REDUCER), n


def test_every_launcher_takes_its_lanes_from_the_plan():
    for fn, src in (("launch_rms_fwd", "fwd_lanes"), ("launch_gated_fwd", "gated_lanes")):
        body = LAUNCH[LAUNCH.index("void " + fn + "("):]
        body = body[: body.index("\n}\n")]
        assert f"Lanes l = {src}(x.size(1));" in body, fn
    rms = LAUNCH[LAUNCH.index("void launch_rms_fwd("):]
    assert re.search(r"if \(l\.K == KK && l\.L == LL && l\.A == AA\)", rms)
    gated = LAUNCH[LAUNCH.index("void launch_gated_fwd("):]
    assert re.search(r"if \(l\.K == KK && l\.L == LL\)", gated)
    # every instantiated (K, L, A) is the policy's for its width
    block = LAUNCH[LAUNCH.index("#define FWD_WIDTHS(X)"):].split("\n//", 1)[0]
    found = re.findall(r"X\((\d+), (\d+), (\d+)\)", block)
    assert len(found) >= 10
    for k, ell, a in found:
        n = int(k) * int(ell) * 8
        assert schedule.threads(n) == (int(ell), int(k), int(a)), (k, ell, a)
    block = LAUNCH[LAUNCH.index("#define GATED_WIDTHS(X)"):].split("\n", 1)[0]
    for k, ell in re.findall(r"X\((\d+), (\d+)\)", block):
        n = int(k) * int(ell) * 8
        assert schedule.threads(n, spec.GATED_REDUCER) == (int(ell), int(k), 1), (k, ell)


def test_the_execution_plans_run_the_same_lanes():
    """Every RMS kernel takes A (chains per thread) from the instantiation, the gated kernel runs one chain, the
    quad plan exists only for A = 4 and the wide/staged plans only for L = 32."""
    run = LAUNCH[LAUNCH.index("void run_rms("):]
    run = run[: run.index("\n}\n")]
    assert "if constexpr (L == 32 && A == 4)" in run and "RUN(rms_fwd_quad, dim3(a.M), 128, K, MODE, WF, RES);" in run
    assert "RUN(rms_fwd_wide, dim3(a.M), 128, K, 4, MODE, WF, RES, A);" in run
    assert "RUN(rms_fwd_staged, dim3(a.M), 128, K, 4, MODE, WF, RES, A);" in run
    assert "rms_fwd<K, L, MODE, WF, RES, true, A>" in run and "rms_fwd<K, L, MODE, WF, RES, false, A>" in run
    assert len(re.findall(r"constexpr int L = 32, N = 8 \* L \* K", FWD)) == 3
    assert "static_assert(K % 4 == 0" in FWD
    assert "fwd_threads({L, K, A}, a.M)" in LAUNCH and "fwd_threads({L, K, 1}, a.M)" in LAUNCH
    assert len(re.findall(r"warp_fold\(chains_fold<4>\(c4\), L\)", FWD)) == 1


@pytest.mark.parametrize("n", (128, 384, 512, 2048, 4096, 5120))
def test_the_stated_dag_is_the_oracle(n):
    g = torch.Generator().manual_seed(n)
    x = (torch.randn(6, n, generator=g) * torch.logspace(-20, 20, n).flip(0)[None]).to(torch.bfloat16)
    x[0] = 0
    assert torch.equal(schedule.evaluate(x).view(torch.int32), R2.row_sum_of_squares(x).view(torch.int32))
    assert torch.equal(schedule.evaluate(x, spec.GATED_REDUCER).view(torch.int32),
                       R1.row_sum_of_squares(x).view(torch.int32))
