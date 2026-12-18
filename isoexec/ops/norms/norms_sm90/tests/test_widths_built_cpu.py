"""The ops' width domain is the built kernels': ``ops.RMS_WIDTHS`` / ``ops.GATED_WIDTHS`` against the instantiation
tables of ``csrc/launch_fwd.cu`` and ``csrc/launch_bwd.cu`` (read as text, no build), and the resolver refuses a
width outside them at resolve time (RMS 3072 and gated 256 have a recipe fold but no kernel).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from isoexec.ops.norms.norms_sm90 import ops, schedule, spec

PKG = Path(__file__).resolve().parents[1]
FWD = (PKG / "csrc" / "launch_fwd.cu").read_text()
BWD = (PKG / "csrc" / "launch_bwd.cu").read_text()
PLAN = (PKG / "csrc" / "plan.h").read_text()


def _table(text: str, name: str, arity: int) -> set[tuple[int, ...]]:
    block = text[text.index(f"#define {name}(X)"):]
    block = block[: block.index("\n\n")] if "\n\n" in block else block
    # the macro body runs to the first line without a trailing backslash
    lines = []
    for line in block.split("\n"):
        lines.append(line)
        if not line.rstrip().endswith("\\"):
            break
    pat = r"X\(" + r",\s*".join([r"(\d+)"] * arity) + r"\)"
    return {tuple(map(int, m)) for m in re.findall(pat, "\n".join(lines))}


def _bwd_lanes(n: int) -> tuple[int, int]:
    """``plan.h::bwd_lanes`` (L, K); checked against the header text below."""
    if n % 1024 == 0:
        return 128, n // 1024
    if n % 256 == 0:
        return 32, n // 256
    return 16, n // 128


def test_bwd_lanes_mirror_is_the_header():
    body = " ".join(PLAN[PLAN.index("inline Lanes bwd_lanes("):].split("\n}\n", 1)[0].split())
    assert "if (n % 1024 == 0) return {128, int(n / 1024), 1};" in body
    assert "if (n % 256 == 0) return {32, int(n / 256), 1};" in body
    assert "return {16, int(n / 128), 1};" in body


def _built(up_to: int = 16384):
    fwd = _table(FWD, "FWD_WIDTHS", 3)
    gfwd = _table(FWD, "GATED_WIDTHS", 2)
    bwd = _table(BWD, "BWD_WIDTHS", 2)
    gbwd = _table(BWD, "GATED_BWD_WIDTHS", 2)
    assert fwd and gfwd and bwd and gbwd
    rms, gated = set(), set()
    for n in range(1, up_to + 1):
        if not schedule.supported(n):
            continue
        L, K, A = schedule.threads(n)
        gL, gK, _ = schedule.threads(n, spec.GATED_REDUCER)
        bL, bK = _bwd_lanes(n)
        if (K, L, A) in fwd and (bK, bL) in bwd:
            rms.add(n)
        if (gK, gL) in gfwd and (bK, bL) in gbwd:
            gated.add(n)
    return rms, gated


def test_the_stated_widths_are_the_built_kernels():
    rms, gated = _built()
    assert ops.RMS_WIDTHS == frozenset(rms)
    assert ops.GATED_WIDTHS == frozenset(gated)
    for n in range(0, 16385):
        assert ops.supported_width(n) == (n in rms), n
        assert ops.gated_supported_width(n) == (n in gated), n


def test_the_production_widths_are_served():
    # hidden 2048 / 5120 (Qwen3.5-35B-A3B / 27B), MLA latent 512, GDN value head 128
    assert all(ops.supported_width(n) for n in (2048, 5120, 512))
    assert ops.gated_supported_width(128)
    # a recipe fold without a kernel
    assert schedule.supported(3072) and not ops.supported_width(3072)
    assert schedule.supported(256) and not ops.gated_supported_width(256)


@pytest.mark.parametrize("op,width,ok", [
    ("norms.rms.final", 5120, True), ("norms.rms.final", 3072, False),
    ("norms.gated_out", 128, True), ("norms.gated_out", 256, False), ("norms.gated_out", 2048, False),
])
def test_resolve_refuses_unbuilt_widths(op, width, ok):
    from isoexec.ops._resolve import ResolutionError
    from isoexec.ops.norms import resolve as R

    try:
        R._supported_width("norms.norms_sm90", width, op=op, site="test", recipe="r", gated=op == "norms.gated_out")
    except ResolutionError as e:
        assert not ok, e
        assert str(width) in str(e)
    else:
        assert ok
