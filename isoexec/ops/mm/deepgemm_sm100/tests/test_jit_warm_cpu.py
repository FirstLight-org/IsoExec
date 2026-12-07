"""DeepGEMM signature record (``jit_warm``, CPU): a process records into the prebuilt store only while the store is
being recorded, never in prebuilt-only mode or under the JIT seal (a sealed run would otherwise append to the store
its acceptance compares before and after)."""
import json

import pytest

from isoexec.ops.mm.deepgemm_sm100 import jit_warm


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    monkeypatch.setitem(jit_warm._STATE, "on", None)
    monkeypatch.setitem(jit_warm._STATE, "seen", set())
    for name in ("ISOEXEC_PREBUILT_DIR", "ISOEXEC_PREBUILT_ONLY", "ISOEXEC_DG_JIT_SEAL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ISOEXEC_PREBUILT_DIR", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("env, records", [
    ({}, True),
    ({"ISOEXEC_PREBUILT_ONLY": "1"}, False),
    ({"ISOEXEC_DG_JIT_SEAL": "serve,train"}, False),
    ({"ISOEXEC_DG_JIT_SEAL": "train"}, False),
    ({"ISOEXEC_DG_JIT_SEAL": ""}, True),
])
def test_records_only_while_recording(fresh, monkeypatch, env, records):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    jit_warm.note("v41_fp8_proj", n=8192, k=1280)
    path = fresh / "dg-shapes.jsonl"
    assert path.exists() is records
    if records:
        row = json.loads(path.read_text())
        assert (row["kind"], row["n"], row["k"], row["inference"]) == ("v41_fp8_proj", 8192, 1280, False)
