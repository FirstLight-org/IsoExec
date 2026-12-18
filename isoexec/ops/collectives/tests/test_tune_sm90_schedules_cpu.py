"""tune_sm90_schedules: a candidate that raises -- whatever the exception -- aborts the shape instead of being dropped
from the race (a row raced over a partial field looks complete and picks from the survivors). Runs on CPU: the
script's CUDA allocations are redirected to the CPU and the kernels are stubs."""

from __future__ import annotations

import importlib
import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")


def _mod(name: str):
    """A pik submodule without ``pik/__init__.py`` (which asks for a CUDA device): see test_pik_narrow_leaf_cpu."""
    if "pik" not in sys.modules or not hasattr(sys.modules["pik"], "__path__"):
        stub = types.ModuleType("pik")
        stub.__path__ = [str(pathlib.Path(__file__).resolve().parents[1] / "pik")]  # type: ignore[attr-defined]
        sys.modules.setdefault("pik", stub)
    a = importlib.import_module("pik.arch")
    a.current = lambda device=None: a.HOPPER  # type: ignore[assignment]
    return importlib.import_module(f"pik.{name}")


tune = _mod("tune_sm90_schedules")


def _cpu_torch():
    """``torch`` with ``device="cuda"`` dropped and no-op CUDA syncs: the script's allocations land on the CPU."""

    def strip(fn):
        return lambda *a, **k: fn(*a, **{kk: v for kk, v in k.items() if kk != "device"})

    shim = types.SimpleNamespace(**{n: getattr(torch, n) for n in ("float32", "bfloat16", "int32", "int16", "equal")})
    shim.Generator = strip(torch.Generator)
    shim.randn = strip(torch.randn)
    shim.empty = strip(torch.empty)
    shim.cuda = types.SimpleNamespace(synchronize=lambda *a, **k: None)
    return shim


@pytest.fixture
def stubbed(monkeypatch):
    monkeypatch.setattr(tune, "torch", _cpu_torch())
    monkeypatch.setattr(tune, "_graph_us", lambda fn, **k: 1.0)
    monkeypatch.setattr(tune.pg, "_sched_candidates", lambda m, lk: ["sm90seg", "fused", "split2"])
    return monkeypatch


@pytest.mark.parametrize("exc", [RuntimeError("triton CompilationError"), ImportError("cannot import name x"),
                                 torch.cuda.OutOfMemoryError("oom"), ModuleNotFoundError("pik")])
def test_a_failing_candidate_aborts_the_shape(stubbed, exc):
    def dispatch(x, w, out, leaf_k, m, s, leaf_dtype):
        if s == "fused":
            raise exc
        out.zero_()

    stubbed.setattr(tune.pg, "_dispatch", dispatch)
    with pytest.raises(RuntimeError, match="fused"):
        tune.tune_shape(64, 512, 2, ms=[4])


def test_every_candidate_measured_writes_the_row(stubbed):
    stubbed.setattr(tune.pg, "_dispatch", lambda x, w, out, leaf_k, m, s, leaf_dtype: out.zero_())
    rows = tune.tune_shape(64, 512, 2, ms=[4])
    (best, times), = rows.values()
    assert set(times) == {"sm90seg", "fused", "split2"} and best in times


def _main(stubbed, tmp_path, dispatch, sites="64x512,64x1024"):
    """Run ``tune.main`` on CPU: two sites at TP 2, one M bucket."""
    import isoexec.ops.collectives.pik_bootstrap as boot

    stubbed.setattr(boot, "ensure_pik", lambda: None)
    stubbed.setattr(tune.torch.cuda, "get_device_name", lambda: "cpu-stub", raising=False)
    stubbed.setattr(tune, "M_BUCKETS", [4])
    stubbed.setattr(tune.tune_shape, "__defaults__", (8, [4]))
    stubbed.setattr(tune.pg, "_dispatch", dispatch)
    out = tmp_path / "table.json"
    stubbed.setattr(sys, "argv", ["tune", "--sites", sites, "--tps", "2", "--out", str(out),
                                  "--seed-out", str(tmp_path / "seed.json")])   # never the in-tree ledger
    return out


def test_main_exits_nonzero_with_coverage_and_writes_complete_shapes_only(stubbed, tmp_path, capsys):
    """A candidate failing at the second site: non-zero exit, the coverage said, and the table on disk holds the
    first site's complete rows only -- no row raced over a partial field, no truncated file."""
    def dispatch(x, w, out, leaf_k, m, s, leaf_dtype):
        if s == "split2" and x.shape[1] == 512:     # K_local of the second site (1024 / 2)
            raise RuntimeError("triton CompilationError")
        out.zero_()

    out = _main(stubbed, tmp_path, dispatch)
    with pytest.raises(SystemExit) as ei:
        tune.main()
    msg = str(ei.value.code)
    assert ei.value.code not in (0, None) and "ABORTED at site 64x1024 tp 2" in msg and "split2" in msg
    assert "coverage: 1/2 shapes complete" in msg
    import json

    rows = json.loads(out.read_text())["rows"]
    assert len(rows) == 1 and all(set(times) == {"sm90seg", "fused", "split2"} for _b, times in rows.values())
    assert not (tmp_path / "table.json.tmp").exists()


def test_main_reports_full_coverage(stubbed, tmp_path, capsys):
    out = _main(stubbed, tmp_path, lambda x, w, out, leaf_k, m, s, leaf_dtype: out.zero_())
    tune.main()
    assert "coverage: 2/2 shapes, 6 candidate timings, 0 failed" in capsys.readouterr().out
    import json

    assert len(json.loads(out.read_text())["rows"]) == 2
