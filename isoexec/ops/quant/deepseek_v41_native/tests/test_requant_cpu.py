"""The weight-sync requantizer (``requant.py``) == native SkyRL's export, byte for byte (CPU).

Native's export is megatron-bridge ``quantization_utils`` as SkyRL's V4.1 bridge calls it: ``quantize_fp8_e4m3fn_like_scale
(..., block_size=32)`` for every scaled weight but the routed experts, ``quantize_mxfp4_e2m1_like_scale`` for those, each
with the checkpoint's E8M0 source scale. The module is loaded from the release venv's file (it imports torch only).
Cases: the scale step on every BF16 block maximum; synthetic edge blocks; and, when the released checkpoint is present
(``ISOEXEC_V41_CKPT``, default the restored release), real tensors of every class (attention ``wq_a / wkv / wq_b / wo_a /
wo_b``, indexer ``wq_b``, Engram ``wkv``, shared expert, routed experts) decoded exactly and also perturbed the way an
optimizer step moves them. The GPU twin (``test_requant_gpu.py``) runs both sides on the device native exports on.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sysconfig
from pathlib import Path

import pytest
import torch

from isoexec.ops.quant.deepseek_v41_native import reference as ref
from isoexec.ops.quant.deepseek_v41_native import requant

CKPT = Path(os.environ.get("ISOEXEC_V41_CKPT", "/raid/user_data/akj2/isoexec-dsv41-full-restore/checkpoint"))
E8M0 = torch.float8_e8m0fnu


def native_module():
    """megatron-bridge ``quantization_utils`` (the installed file, without importing megatron)."""
    path = Path(sysconfig.get_paths()["purelib"]) / "megatron/bridge/models/conversion/quantization_utils.py"
    if not path.is_file():
        pytest.skip("megatron-bridge is not installed")
    spec = importlib.util.spec_from_file_location("_native_quantization_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native_export(module, name: str, master: torch.Tensor):
    """SkyRL's ``maybe_modify_converted_hf_weight`` for one released weight: (codes, E8M0 scale)."""
    n, k = master.shape
    routed = ".ffn.experts." in name and ".shared_experts." not in name
    source = torch.empty((n, k // 32) if routed else (n // 32, k // 32), dtype=E8M0)
    if routed:
        assert module.is_mxfp4_e2m1_scale_geometry(master, source)      # native's selector (_dsv4_use_mxfp4_export)
        return module.quantize_mxfp4_e2m1_like_scale(master, source, name=name)
    return module.quantize_fp8_e4m3fn_like_scale(master, source, name=name, block_size=32)


def ours(name: str, master: torch.Tensor):
    routed = ".ffn.experts." in name and ".shared_experts." not in name
    return (requant.requant_fp4_1x32 if routed else requant.requant_fp8_32x32)(master)


def reference(name: str, master: torch.Tensor):
    routed = ".ffn.experts." in name and ".shared_experts." not in name
    return (ref.requant_fp4_1x32 if routed else ref.requant_fp8_32x32)(master)


def same_bytes(a, b) -> bool:
    return all(torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)) for x, y in zip(a, b))


@pytest.mark.parametrize("q", [448.0, 6.0])
def test_scale_step_equals_the_exact_statement_on_every_bf16_maximum(q):
    table = requant.scale_table("cpu", q)
    bits = torch.arange(1 << 15, dtype=torch.int32).to(torch.int16)
    amax = bits.view(torch.bfloat16)
    finite = torch.isfinite(amax.float())
    exact = (ref.ue8m0_ceil_exponent(amax[finite], q) + 127).to(torch.int16)
    assert torch.equal(table[finite], exact)


def _edge_master(n: int, k: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(3)
    w = torch.randn(n, k, generator=g) * torch.exp2(torch.randint(-20, 4, (n, 1), generator=g).float())
    w[0, :32] = 0.0
    w[1, :32] = -0.0
    w[2, 0] = 448.0 * 2.0 ** -6
    w[3, :8] = torch.tensor([6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]) * 2.0 ** -3
    w[4, 5] = -0.0
    w[5, :32] = 2.0 ** -133                                # BF16's least subnormal
    w[6, :32] = 3.0e38                                     # near BF16's largest value
    return w.bfloat16()


@pytest.mark.parametrize("name", ["layers.0.attn.wq_a.weight", "layers.0.ffn.experts.7.w1.weight"])
def test_synthetic_edges_equal_native_and_the_reference(name):
    native = native_module()
    master = _edge_master(64, 256)
    got = ours(name, master)
    assert same_bytes(got, native_export(native, name, master))
    want = reference(name, master)
    assert same_bytes(got, want)


def test_batched_experts_equal_one_call_per_expert():
    g = torch.Generator().manual_seed(5)
    master = (torch.randn(5, 64, 128, generator=g) * 0.01).bfloat16()
    codes, scale = requant.requant_fp4_1x32(master)
    for e in range(5):
        assert same_bytes((codes[e], scale[e]), requant.requant_fp4_1x32(master[e]))
    codes, scale = requant.requant_fp8_32x32(master)
    for e in range(5):
        assert same_bytes((codes[e], scale[e]), requant.requant_fp8_32x32(master[e]))


def test_operands_requantize_only_changed_masters():
    g = torch.Generator().manual_seed(9)
    masters = [(torch.randn(64, 128, generator=g) * 0.02).bfloat16() for _ in range(3)]
    ops = []
    for i, m in enumerate(masters):
        codes, scale = requant.requant_fp8_32x32(m)
        ops.append(requant.Operand(f"w{i}", "fp8", m, codes, scale))
    keep = [op.codes.clone() for op in ops]
    registry = requant.Operands(ops)
    registry.adopt()
    masters[1].add_(torch.full_like(masters[1], 2.0 ** -9))
    assert registry.refresh() == ["w1"] and registry.last == {"requantized": 1, "kept": 2}
    assert torch.equal(ops[0].codes.view(torch.uint8), keep[0].view(torch.uint8))
    assert same_bytes((ops[1].codes, ops[1].scale), requant.requant_fp8_32x32(masters[1]))
    assert registry.refresh() == []


# --------------------------------------------------------------------------------------------- released tensors
#: One tensor per class, on a ratio-0 layer (0), a ratio-2 index-source layer (2), the boundary (20) and an Engram layer.
REAL = ["layers.0.attn.wq_a", "layers.0.attn.wkv", "layers.2.attn.wq_b", "layers.20.attn.wo_a", "layers.20.attn.wo_b",
        "layers.2.attn.indexer.wq_b", "layers.1.engram.wkv", "layers.0.ffn.shared_experts.w1",
        "layers.20.ffn.shared_experts.w2", "layers.0.ffn.experts.0.w1", "layers.20.ffn.experts.383.w2",
        "layers.14.ffn.experts.100.w3"]


def released(name: str):
    index = CKPT / "model.safetensors.index.json"
    if not index.is_file():
        pytest.skip(f"the released checkpoint is not at {CKPT}")
    from safetensors import safe_open
    files = json.loads(index.read_text())["weight_map"]
    out = []
    for leaf in ("weight", "scale"):
        key = f"{name}.{leaf}"
        with safe_open(CKPT / files[key], "pt") as f:
            out.append(f.get_tensor(key))
    return out


def decoded(name: str, codes, scale) -> torch.Tensor:
    if codes.dtype == torch.int8:
        return ref.decode_fp4_1x32(codes, scale).bfloat16()
    return ref.decode_fp8_32x32(codes, scale).bfloat16()


def perturbed(master: torch.Tensor, seed: int) -> torch.Tensor:
    """An optimizer-step-like move: every value nudged by ~1e-3 of the layer's scale, then BF16."""
    g = torch.Generator().manual_seed(seed)
    w = master.float()
    return (w + torch.randn(w.shape, generator=g) * w.abs().mean() * 1e-3).bfloat16()


@pytest.mark.parametrize("name", REAL)
def test_released_tensors_equal_native_export(name):
    native = native_module()
    codes, scale = released(name)
    master = decoded(name, codes, scale)
    for i, m in enumerate((master, perturbed(master, 17))):
        full = f"{name}.weight"
        got = ours(full, m)
        assert same_bytes(got, native_export(native, full, m)), (name, i)
        assert same_bytes(got, reference(full, m)), (name, i)
        if i == 0:
            # the decoded release re-exports to the release's values (the rule is value-exact on FP8 / FP4 blocks)
            assert torch.equal(decoded(name, *got), master)


def test_shipped_operands_are_checked_against_their_masters():
    g = torch.Generator().manual_seed(11)
    masters = [(torch.randn(64, 128, generator=g) * 0.02).bfloat16() for _ in range(2)]
    ops = []
    for i, m in enumerate(masters):
        codes, scale = requant.requant_fp4_1x32(m)
        ops.append(requant.Operand(f"w{i}", "fp4", m, codes, scale))
    registry = requant.Operands(ops)
    registry.adopt()
    requant.check_current([registry], ["layers.0"])
    masters[0].mul_(1.5)                                        # a step the sync did not requantize
    with pytest.raises(ValueError, match=r"WEIGHT_OPERANDS_STALE.*layers\.0\.w0"):
        requant.check_current([registry], ["layers.0"])
    assert registry.refresh() == ["w0"]
    registry.verify("layers.0")
    ops[1].codes.view(torch.uint8)[0, 0] ^= 1                   # a write besides refresh
    with pytest.raises(ValueError, match=r"WEIGHT_OPERANDS_STALE.*'w1'"):
        registry.check_current()
    ops[1].codes.view(torch.uint8)[0, 0] ^= 1
    ops[0].codes.view(torch.uint8)[3, 5] ^= 16                  # bytes that are not the export, digests re-recorded
    registry._written = registry._bytes()
    with pytest.raises(ValueError, match=r"WEIGHT_OPERANDS_MISMATCH.*w0"):
        registry.verify()
