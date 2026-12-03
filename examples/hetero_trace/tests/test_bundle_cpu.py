"""CPU checks of the trace bundle: bit-exact round trip, sha256 verification, model identity and flags."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bundle  # noqa: E402

#: fp32 bit patterns a lossy path would change: -0.0, the smallest subnormal, a value next to -1, FLT_MAX's
#: negative, and ordinary logprobs.
BITS = np.array([0x80000000, 0x80000001, 0xBF800001, 0xFF7FFFFF, 0xC1A3D70A, 0xB8D1B717, 0x00000000], dtype="<u4")


def synthetic(seed: int = 0, sequences: int = 5):
    rng = np.random.default_rng(seed)
    prompts = [rng.integers(0, 1000, rng.integers(1, 9)).tolist() for _ in range(sequences)]
    generated = [rng.integers(0, 1000, rng.integers(1, 12)).tolist() for _ in range(sequences)]
    logprobs = [(-rng.random(len(g)) * 20).astype("<f4") for g in generated]
    logprobs[0] = np.resize(BITS.view("<f4"), len(generated[0]))
    return {"prompts": prompts, "generated": generated, "logprobs": logprobs,
            "finish": [bundle.FINISH_REASONS[i % 2] for i in range(sequences)], "prompt_index": list(range(sequences))}


def write(directory: Path, data=None, **manifest):
    data = data or synthetic()
    return data, bundle.write(directory, **data, manifest={"model": {"vocab": 1000}, **manifest})


def test_round_trip_is_bit_exact(tmp_path):
    data, written = write(tmp_path / "b", engine={"side": "sm90_100"})
    manifest, arrays = bundle.read(tmp_path / "b")
    assert manifest == json.loads((tmp_path / "b" / bundle.MANIFEST).read_text()) == json.loads(json.dumps(written))
    assert manifest["format"] == bundle.FORMAT and manifest["engine"] == {"side": "sm90_100"}
    assert {name: a.dtype.str for name, a in arrays.items()} == bundle.ARRAYS
    go, po = arrays["generated_offsets.npy"], arrays["prompt_offsets.npy"]
    for i in range(len(data["prompts"])):
        assert arrays["prompt_ids.npy"][po[i]:po[i + 1]].tolist() == data["prompts"][i]
        assert arrays["generated_ids.npy"][go[i]:go[i + 1]].tolist() == data["generated"][i]
        assert arrays["logprobs.npy"][go[i]:go[i + 1]].tobytes() == data["logprobs"][i].tobytes()
    assert [bundle.FINISH_REASONS[c] for c in arrays["finish_reason.npy"]] == data["finish"]
    counts = manifest["counts"]
    assert counts["sequences"] == 5 and counts["generated_tokens"] == sum(len(g) for g in data["generated"])
    assert counts["max_generated_tokens"] == max(len(g) for g in data["generated"])


def test_exact_fp32_keeps_every_bit_of_a_widened_fp32():
    values = BITS.view("<f4")
    # What vLLM hands over: ndarray.tolist() of the engine's float32 array (Python floats).
    assert bundle.exact_fp32(values.tolist()).view("<u4").tolist() == BITS.tolist()


@pytest.mark.parametrize("value", [0.1, -1.0000000001, float("nan"), float("-inf"), 1e39])
def test_exact_fp32_refuses_a_value_that_is_not_a_finite_fp32(value):
    with pytest.raises(bundle.BundleRefusal, match="logprob 1 is"):
        bundle.exact_fp32([-0.5, value])


def test_write_refuses_other_dtypes_and_an_existing_bundle(tmp_path):
    data = synthetic()
    data["logprobs"][1] = data["logprobs"][1].astype(np.float64)
    with pytest.raises(ValueError, match="must be fp32"):
        write(tmp_path / "a", data)
    write(tmp_path / "b")
    with pytest.raises(bundle.BundleRefusal, match="already holds a bundle"):
        write(tmp_path / "b")


@pytest.mark.parametrize("name", sorted(bundle.ARRAYS))
def test_a_changed_data_file_fails_its_sha256(tmp_path, name):
    write(tmp_path / "b")
    file = tmp_path / "b" / name
    raw = bytearray(file.read_bytes())
    raw[-1] ^= 0x01  # one bit of the last element
    file.write_bytes(bytes(raw))
    with pytest.raises(bundle.BundleRefusal, match=f"sha256 of .*{name}"):
        bundle.read(tmp_path / "b")


def test_missing_manifest_missing_file_and_other_version_are_refused(tmp_path):
    write(tmp_path / "b")
    (tmp_path / "b" / "logprobs.npy").rename(tmp_path / "logprobs.npy")
    with pytest.raises(bundle.BundleRefusal, match="is missing"):
        bundle.read(tmp_path / "b")
    (tmp_path / "logprobs.npy").rename(tmp_path / "b" / "logprobs.npy")
    path = tmp_path / "b" / bundle.MANIFEST
    path.write_text(json.dumps({**json.loads(path.read_text()), "version": bundle.VERSION + 1}))
    with pytest.raises(bundle.BundleRefusal, match="version"):
        bundle.read(tmp_path / "b")
    path.unlink()
    with pytest.raises(bundle.BundleRefusal, match="no manifest.json"):
        bundle.read(tmp_path / "b")


def test_token_ids_outside_the_vocabulary_are_refused(tmp_path):
    data = synthetic()
    data["generated"][2][0] = 1000
    write(tmp_path / "b", data)
    with pytest.raises(bundle.BundleRefusal, match="outside the model vocabulary"):
        bundle.read(tmp_path / "b")


def checkpoint(root: Path, weights: bytes = b"weights-0", config: dict | None = None) -> Path:
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(config or {"model_type": "qwen3_5", "text_config": {"vocab_size": 1000}}))
    (root / "model-00001-of-00002.safetensors").write_bytes(weights)
    (root / "model-00002-of-00002.safetensors").write_bytes(b"weights-1")
    (root / "tokenizer.json").write_text("{}")
    return root


def test_model_identity_is_equal_for_equal_files_and_refuses_other_weights_or_config(tmp_path):
    a = bundle.model_identity(checkpoint(tmp_path / "host-a" / "Model"))
    b = bundle.model_identity(checkpoint(tmp_path / "host-b" / "Model"))
    assert a == b and a["name"] == "Model" and a["vocab"] == 1000 and a["weights_bytes"] == 18
    bundle.require_same_model(a, b)
    other = bundle.model_identity(checkpoint(tmp_path / "c" / "Model", weights=b"weights-X"))
    with pytest.raises(bundle.BundleRefusal, match=r"model.weights_sha256.*model-00001-of-00002.safetensors"):
        bundle.require_same_model(a, other)
    config = bundle.model_identity(checkpoint(tmp_path / "d" / "Model", config={"text_config": {"vocab_size": 7}}))
    with pytest.raises(bundle.BundleRefusal, match="model.config_sha256"):
        bundle.require_same_model(a, config)
    assert bundle.tokenizer_identity(tmp_path / "c" / "Model") == bundle.tokenizer_identity(tmp_path / "d" / "Model")


def test_function_flags_must_be_identical():
    engine = {"ISOEXEC_PIK_LEAVES": "4", "ISOEXEC_GDN_KERNEL": "cpr"}
    bundle.require_same_flags(engine, dict(engine))
    with pytest.raises(bundle.BundleRefusal, match="ISOEXEC_PIK_LEAVES: the bundle's engine '4', this host '8'"):
        bundle.require_same_flags(engine, {**engine, "ISOEXEC_PIK_LEAVES": "8"})
    with pytest.raises(bundle.BundleRefusal, match="ISOEXEC_GDN_KERNEL: the bundle's engine 'cpr', this host None"):
        bundle.require_same_flags(engine, {"ISOEXEC_PIK_LEAVES": "4"})
