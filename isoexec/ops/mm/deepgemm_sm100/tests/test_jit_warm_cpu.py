"""CPU contract of the JIT warm: launch operands keep the kernel's dtypes under any default dtype, and signatures are
recorded only while the store is recorded (not prebuilt-only, not sealed)."""
import json

import pytest
import torch

from isoexec.ops.mm.deepgemm_sm100 import jit_warm
from isoexec.ops.mm.glm_fp8_sm100 import ue8m0


@pytest.mark.parametrize("default", [torch.float32, torch.bfloat16])
def test_glm_fp8_combine_warm_passes_fp32_roots_and_weights(monkeypatch, default):
    seen = []

    class DeepGemm:
        def glm_fp8_combine(self, roots, rows, weights):
            seen.append((roots.dtype, tuple(roots.shape), rows.dtype, tuple(rows.shape), weights.dtype,
                         tuple(weights.shape)))

    monkeypatch.setattr(ue8m0, "_dg", DeepGemm)
    row = {"kind": "glm_fp8_combine", "width": 64, "top_k": 8, "slots": 9, "inference": True}
    previous = torch.get_default_dtype()
    torch.set_default_dtype(default)
    try:
        jit_warm._call(row, 1, {}, "cpu")
        jit_warm._call(row, 2, {}, "cpu")     # one fixed layout: launched at m = 1 only
    finally:
        torch.set_default_dtype(previous)
    assert seen == [(torch.float32, (1, 64), torch.int32, (1, 9), torch.float32, (1, 8))]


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
