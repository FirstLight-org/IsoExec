"""Codes derived on use (``derive.py``) == the codes the trainer used to hold, byte for byte (CPU).

* release rule: the exact decode of any codes, derived at their own scales, gives those codes back (FP8 and FP4, ``-0``
  nibbles included), and ``W_deq`` is that decode, i.e. the master;
* native rule: with the scale the requantizer exports (``requant.export_scale_*``) the derivation is the requantizer's
  codes, on synthetic edge blocks and on released tensors moved the way an optimizer step moves them;
* the released checkpoint (``ISOEXEC_V41_CKPT``): sampled tensors of every class, derived from their decode at the
  stored scales, equal the stored bytes. ``ISOEXEC_V41_FULL_SCAN=1`` also checks every block of every trained FP8 /
  FP4 text tensor of the checkpoint in closed form (``test_every_released_block_is_derivable``; the condition is
  exactness of the decode: no NaN code or scale, and every code times its scale a BF16 value);
* ``Operands`` without resident codes: refreshed by their scale and marked native; the stream's checks hold.
The GPU twin (``test_derive_gpu.py``) runs the fused kernel against the same torch program on every BF16 value at
every scale.
"""
from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

import pytest
import torch

from isoexec.ops.quant.deepseek_v41_native import derive as D
from isoexec.ops.quant.deepseek_v41_native import reference as ref
from isoexec.ops.quant.deepseek_v41_native import requant

CKPT = Path(os.environ.get("ISOEXEC_V41_CKPT", "/raid/user_data/akj2/isoexec-dsv41-full-restore/checkpoint"))


def same(a, b) -> bool:
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def decode(codes, scale, kind):
    if kind == "fp4":
        return ref.decode_fp4_1x32(codes, scale).bfloat16()
    return ref.decode_fp8_32x32(codes, scale).bfloat16()


def random_codes(kind, n, k, seed):
    g = torch.Generator().manual_seed(seed)
    scale = torch.randint(100, 140, D.scale_shape(kind, n, k), generator=g, dtype=torch.int32).to(torch.uint8)
    if kind == "fp4":
        codes = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.int32).to(torch.uint8).view(torch.int8)
    else:
        b = torch.randint(0, 256, (n, k), generator=g, dtype=torch.int32).to(torch.uint8)
        b = torch.where((b & 0x7F) == 0x7F, b & 0xF0, b)                # no NaN code
        b[0, :8] = torch.tensor([0x00, 0x80, 0x7E, 0xFE, 0x01, 0x81, 0x08, 0x88], dtype=torch.uint8)
        codes = b.view(torch.float8_e4m3fn)
    return codes, scale.view(torch.float8_e8m0fnu)


@pytest.mark.parametrize("kind", D.KINDS)
def test_release_rule_gives_back_the_codes_of_a_decode(kind):
    for seed, (n, k) in enumerate([(64, 128), (96, 64), (40, 256)] if kind == "fp8" else [(64, 128), (7, 96)]):
        codes, scale = random_codes(kind, n, k, seed)
        master = decode(codes, scale, kind)
        assert same(D.derive_codes([master], [scale], kind, native=False)[0], codes), (n, k)
        assert same(D.derive_values([master], [scale], kind, native=False)[0], master), (n, k)
        assert same(D.Derived.of(kind, master, scale, False).values(), master)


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
    w[7, 1] = -1e-30                                       # a negative value that rounds to a zero code
    return w.bfloat16()


@pytest.mark.parametrize("kind", D.KINDS)
def test_native_rule_at_the_exported_scale_is_the_requantizer(kind):
    requant_fn = requant.requant_fp8_32x32 if kind == "fp8" else requant.requant_fp4_1x32
    export = requant.export_scale_fp8_32x32 if kind == "fp8" else requant.export_scale_fp4_1x32
    for master in (_edge_master(64, 256), (torch.randn(96, 128) * 0.02).bfloat16()):
        codes, scale = requant_fn(master)
        assert same(export(master), scale)
        assert same(D.derive_codes([master], [scale], kind, native=True)[0], codes)
        assert same(D.derive_values([master], [scale], kind, native=True)[0], decode(codes, scale, kind))
        assert same(D.Derived.of(kind, master, scale, True).values(), decode(codes, scale, kind))


def test_the_rules_differ_only_on_negative_zero_fp4_values():
    master = torch.tensor([[-0.0, 0.0, -1e-30, 1.0] * 8], dtype=torch.bfloat16)
    scale = requant.export_scale_fp4_1x32(master)
    rel = D.derive_codes([master], [scale], "fp4", native=False)[0].view(torch.uint8)
    nat = D.derive_codes([master], [scale], "fp4", native=True)[0].view(torch.uint8)
    assert rel[0, 0] == 0x08 and nat[0, 0] == 0x00                     # -0: release keeps the sign, native drops it
    assert rel[0, 1] == nat[0, 1] == 0x68                              # -1e-30: a signed zero either way; 1.0: code 4
    fp8 = requant.export_scale_fp8_32x32(master.repeat(32, 1))
    assert same(D.derive_codes([master.repeat(32, 1)], [fp8], "fp8", native=False)[0],
                D.derive_codes([master.repeat(32, 1)], [fp8], "fp8", native=True)[0])


def test_derived_refuses_an_in_place_change_after_its_read():
    codes, scale = random_codes("fp4", 32, 64, 1)
    master = decode(codes, scale, "fp4")
    d = D.Derived.of("fp4", master, scale, True)
    d.values()
    master.add_(1.0)
    with pytest.raises(RuntimeError, match="modified in place"):
        d.values()


def test_derive_many_writes_each_operand_into_its_slice():
    ops, want_c, want_v = [], [], []
    for i in range(5):
        codes, scale = random_codes("fp4", 32, 64, 10 + i)
        master = decode(codes, scale, "fp4")
        native = i % 2 == 1
        if native:
            master = (master.float() * 1.01).bfloat16()
            scale = requant.export_scale_fp4_1x32(master)
        ops.append(D.Derived.of("fp4", master, scale, native))
        want_c.append(D.reference_codes(master, scale, "fp4", native=native))
        want_v.append(D.reference_values(master, scale, "fp4", native=native))
    stack = torch.empty((5, 32, 32), dtype=torch.int8)
    D.derive_many(ops, list(stack), values=False)
    assert all(same(stack[i], want_c[i]) for i in range(5))
    vals = torch.empty((5, 32, 64), dtype=torch.bfloat16)
    D.derive_many(ops, list(vals), values=True)
    assert all(same(vals[i], want_v[i]) for i in range(5))


# --------------------------------------------------------------------------------------------- Operands without codes
def _derived_registry(kind, count=3):
    g = torch.Generator().manual_seed(21)
    ops, masters = [], []
    for i in range(count):
        codes, scale = random_codes(kind, 64, 128, 30 + i)
        m = decode(codes, scale, kind).clone()
        masters.append(m)
        ops.append(requant.Operand(f"w{i}", kind, m, None, scale.clone()))
    registry = requant.Operands(ops)
    registry.adopt()
    return registry, ops, masters, g


@pytest.mark.parametrize("kind", D.KINDS)
def test_operands_without_codes_refresh_their_scale_and_rule(kind):
    registry, ops, masters, g = _derived_registry(kind)
    requant_fn = requant.requant_fp8_32x32 if kind == "fp8" else requant.requant_fp4_1x32
    assert not any(op.native for op in ops)
    masters[1].add_((torch.randn(masters[1].shape, generator=g) * 1e-3).bfloat16())
    requant.check_current([registry]) if False else None
    with pytest.raises(ValueError, match=r"WEIGHT_OPERANDS_STALE.*w1"):
        registry.check_current()
    assert registry.refresh() == ["w1"] and [op.native for op in ops] == [False, True, False]
    codes, scale = requant_fn(masters[1])
    assert same(ops[1].scale, scale) and same(ops[1].derived().codes(), codes)
    registry.check_current()
    registry.verify("layers.0")
    ops[1].scale.view(torch.uint8)[0, 0] += 1                          # a write besides refresh
    with pytest.raises(ValueError, match=r"WEIGHT_OPERANDS_STALE.*w1"):
        registry.check_current()
    registry._written = registry._bytes()
    with pytest.raises(ValueError, match=r"WEIGHT_OPERANDS_MISMATCH.*w1"):
        registry.verify()
    registry.adopt()
    assert not any(op.native for op in ops)


# --------------------------------------------------------------------------------------------- released tensors
REAL = ["layers.0.attn.wq_a", "layers.0.attn.wkv", "layers.2.attn.wq_b", "layers.20.attn.wo_a", "layers.20.attn.wo_b",
        "layers.1.engram.wkv", "layers.0.ffn.shared_experts.w1", "layers.20.ffn.shared_experts.w2",
        "layers.0.ffn.experts.0.w1", "layers.20.ffn.experts.383.w2", "layers.14.ffn.experts.100.w3"]


def _weight_map():
    index = CKPT / "model.safetensors.index.json"
    if not index.is_file():
        pytest.skip(f"the released checkpoint is not at {CKPT}")
    return json.loads(index.read_text())["weight_map"]


def _released(files, name):
    from safetensors import safe_open
    out = []
    for leaf in ("weight", "scale"):
        key = f"{name}.{leaf}"
        with safe_open(CKPT / files[key], "pt") as f:
            out.append(f.get_tensor(key))
    return out


def _kind(name):
    return "fp4" if ".ffn.experts." in name else "fp8"


def _sampled(files, per_role=3):
    roles: dict = {}
    for key in files:
        if key.startswith("layers.") and key.endswith(".weight") and key[:-6] + "scale" in files \
                and ".engram.embed." not in key and ".indexer." not in key:
            role = re.sub(r"experts\.\d+\.", "experts.E.", re.sub(r"layers\.\d+\.", "layers.N.", key))
            roles.setdefault(role, []).append(key[: -len(".weight")])
    rng = random.Random(0)
    return sorted({n for names in roles.values() for n in rng.sample(names, min(per_role, len(names)))} | set(REAL))


def test_sampled_released_tensors_are_derived_from_their_decode():
    files = _weight_map()
    names = _sampled(files)
    assert len(names) >= 40
    for name in names:
        codes, scale = _released(files, name)
        kind = _kind(name)
        master = decode(codes, scale, kind)
        assert same(D.derive_codes([master], [scale], kind, native=False)[0], codes), name
        assert same(D.derive_values([master], [scale], kind, native=False)[0], master), name


def perturbed(master: torch.Tensor, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = master.float()
    return (w + torch.randn(w.shape, generator=g) * w.abs().mean() * 1e-3).bfloat16()


@pytest.mark.parametrize("name", REAL)
def test_released_tensors_moved_by_a_step_derive_the_export(name):
    codes, scale = _released(_weight_map(), name)
    kind = _kind(name)
    moved = perturbed(decode(codes, scale, kind), 17)
    want = (requant.requant_fp8_32x32 if kind == "fp8" else requant.requant_fp4_1x32)(moved)
    got_scale = (requant.export_scale_fp8_32x32 if kind == "fp8" else requant.export_scale_fp4_1x32)(moved)
    assert same(got_scale, want[1])
    assert same(D.derive_codes([moved], [got_scale], kind, native=True)[0], want[0])


def _exact_blocks(codes, scale, kind) -> tuple[int, int]:
    """(blocks, blocks whose decode is not exact in BF16): a NaN code or scale, or a nonzero code whose least unit
    times the scale is below BF16's least subnormal (2^-133). Every other block's derivation is its codes: each value is
    ``c * s`` exactly, so ``x / s = c`` and the encoding of a representable ``c`` is ``c`` (``-0`` kept by the release
    rule)."""
    b = scale.view(torch.uint8).to(torch.int32)
    if kind == "fp4":
        n, kh = codes.shape
        c = codes.view(torch.uint8)
        nib = torch.stack((c & 15, c >> 4), -1).view(n, kh * 2 // 32, 32)
        nonzero = (nib & 7).amax(-1) > 0
        bad = (b == 255) | (nonzero & (b - 127 < -132))
    else:
        n, k = codes.shape
        c = codes.view(torch.uint8)
        pad = torch.zeros((-(-n // 32) * 32, k), dtype=torch.uint8)
        pad[:n] = c
        mag = (pad & 0x7F).view(-1, 32, k // 32, 32)
        nonzero = mag.amax(dim=(1, 3)) > 0
        bad = (b == 255) | (mag == 0x7F).any(dim=(1, 3)) | (nonzero & (b - 127 < -124))
    return int(bad.numel()), int(bad.sum())


@pytest.mark.skipif(os.environ.get("ISOEXEC_V41_FULL_SCAN") != "1", reason="the full checkpoint scan (ISOEXEC_V41_FULL_SCAN=1)")
def test_every_released_block_is_derivable():
    """Every block of every trained FP8 / FP4 text tensor (``layers.*``: attention, Engram ``wkv``, shared and routed
    experts; the frozen indexer and the Engram tables keep their codes): its decode is exact, so its derivation is the
    release's bytes."""
    from safetensors import safe_open
    files = _weight_map()
    by_file: dict = {}
    for key in files:
        if key.startswith("layers.") and key.endswith(".weight") and key[:-6] + "scale" in files \
                and ".engram.embed." not in key and ".indexer." not in key:
            by_file.setdefault(files[key], []).append(key[: -len(".weight")])
    tensors = blocks = bad = 0
    for path, names in sorted(by_file.items()):
        with safe_open(CKPT / path, "pt") as f:
            for name in names:
                total, wrong = _exact_blocks(f.get_tensor(f"{name}.weight"), f.get_tensor(f"{name}.scale"), _kind(name))
                tensors, blocks, bad = tensors + 1, blocks + total, bad + wrong
                assert not wrong, name
    assert tensors > 40000 and blocks > 10 ** 9
