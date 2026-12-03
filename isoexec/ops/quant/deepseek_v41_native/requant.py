"""The V4.1 low-bit weight sync's requantizer: native SkyRL's export rule, on the trainer's device.

Native SkyRL trains V4.1 in BF16 and, at every weight sync, re-quantizes each exported BF16 parameter to the release's
layout (``skyrl/backends/skyrl_train/patches/megatron/deepseek_v41/bridge.py`` ``maybe_modify_converted_hf_weight``
on megatron-bridge ``quantization_utils``): the routed experts' ``w1 / w2 / w3`` as MXFP4 (``quantize_mxfp4_e2m1_like_scale``),
every other weight with a ``.scale`` as FP8 E4M3 with 32 x 32 blocks (``quantize_fp8_e4m3fn_like_scale``, block 32), both
with the checkpoint's E8M0 scale dtype. The functions here run that torch program literally (the same operations in the
same order, so the same CUDA kernels: CUDA's ``tensor / python_float`` is a multiply by the binary32 reciprocal, and so
is ours), batched over leading dimensions instead of native's per-tensor and per-row-chunk loops; every operation is
row- or block-local, so the batching changes no byte. ``reference.requant_fp8_32x32`` / ``requant_fp4_1x32`` state the
rule exactly on the CPU; ``scale_table`` checks the one transcendental step (``log2`` / ``ceil`` / ``exp2``) against
that statement on every BF16 block maximum.

The rule (contract: deterministic, layout-independent, a function of the BF16 values only):

* scale  ``s = 2^ceil(log2(clamp(amax / q, 2^-127, 2^127)))`` (``s = 1`` for an all-zero block), ``q = 448`` (FP8,
         32 x 32 block) or ``6`` (FP4, 1 x 32 block along K); stored as the E8M0 byte of ``s``;
* FP8    codes ``e4m3(x / s)``, PyTorch's cast (nearest even, saturating at 448, ``-0`` kept);
* FP4    codes by ``torch.bucketize(|x / s|, [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5])`` (a tie takes the smaller
         magnitude), sign bit for ``x / s < 0`` (``-0`` becomes ``+0``), two per byte, low nibble = even K.

It is not the release's own encoding: re-quantizing a decoded release weight changes the blocks whose largest code
is 224 (FP8: half the scale, code 448) and the ``-0`` nibbles (FP4). The trainer therefore requantizes only masters
that changed since their operand was set (``Operands``); untouched weights keep the release's bytes.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

FP8_MAX = 448.0                          # megatron-bridge FP8_E4M3_MAX
FP4_MAX = 6.0                            # megatron-bridge FP4_E2M1_MAX
FP8_BLOCK = 32                           # the release's weight_block_size (SkyRL's FP8_BLOCK_SIZE for V4.1)
FP4_BLOCK = 32                           # megatron-bridge MXFP4_BLOCK_SIZE
E2M1_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
#: Elements of the master a call converts at once (bounds the binary32 temporaries).
CHUNK_ELEMENTS = 1 << 26

_BOUNDS: dict = {}


def _scale(amax: torch.Tensor, q: float) -> torch.Tensor:
    """megatron-bridge ``scale_from_amax`` for an E8M0 scale dtype, operation for operation."""
    scale = torch.where(amax > 0, amax / q, torch.ones_like(amax))
    scale = scale.clamp(min=2.0 ** -127, max=2.0 ** 127)
    return torch.exp2(torch.ceil(torch.log2(scale)))


def _check(master: torch.Tensor, rows: int) -> None:
    if master.dtype != torch.bfloat16:
        raise TypeError(f"the export quantizes the BF16 parameter, got {master.dtype}")
    if master.dim() < 2 or master.shape[-2] % rows or master.shape[-1] % 32:
        raise ValueError(f"expected [..., N, K] of whole {rows} x 32 blocks, got {tuple(master.shape)}")


def _chunks(lead: int, per: int):
    step = max(1, CHUNK_ELEMENTS // max(per, 1))
    return ((a, min(a + step, lead)) for a in range(0, lead, step))


@torch.no_grad()
def requant_fp8_32x32(master: torch.Tensor, codes: torch.Tensor | None = None, scale: torch.Tensor | None = None):
    """BF16 ``master [..., N, K]`` -> (E4M3 codes ``[..., N, K]``, E8M0 scales ``[..., N / 32, K / 32]``), native's FP8
    export (``quantize_fp8_e4m3fn_like_scale`` with 32 x 32 blocks). ``codes`` / ``scale``: write into these tensors
    (any strides), else new ones."""
    _check(master, FP8_BLOCK)
    *lead, n, k = master.shape
    m = master.reshape(-1, n // 32, 32, k // 32, 32)
    if codes is None:
        codes = torch.empty(master.shape, dtype=torch.float8_e4m3fn, device=master.device)
    if scale is None:
        scale = torch.empty((*lead, n // 32, k // 32), dtype=torch.float8_e8m0fnu, device=master.device)
    c, s = codes.view(-1, n // 32, 32, k // 32, 32), scale.view(-1, n // 32, k // 32)
    for a, b in _chunks(m.shape[0], n * k):
        blocks = m[a:b]
        sf = _scale(blocks.abs().amax(dim=(-3, -1)).float(), FP8_MAX)       # the BF16 amax, exact in binary32
        c[a:b] = (blocks.float() / sf[:, :, None, :, None]).to(torch.float8_e4m3fn)
        s[a:b] = sf.to(torch.float8_e8m0fnu)
    return codes, scale


def _boundaries(device) -> torch.Tensor:
    t = _BOUNDS.get(device)
    if t is None:
        t = _BOUNDS[device] = torch.tensor(E2M1_BOUNDARIES, dtype=torch.float32, device=device)
    return t


@torch.no_grad()
def requant_fp4_1x32(master: torch.Tensor, codes: torch.Tensor | None = None, scale: torch.Tensor | None = None):
    """BF16 ``master [..., N, K]`` -> (packed E2M1 ``[..., N, K / 2]`` int8, low nibble = even K; E8M0 scales
    ``[..., N, K / 32]``), native's MXFP4 export (``quantize_mxfp4_e2m1_like_scale`` with an E8M0 source scale)."""
    _check(master, 1)
    *lead, n, k = master.shape
    m = master.reshape(-1, n, k // 32, 32)
    if codes is None:
        codes = torch.empty((*lead, n, k // 2), dtype=torch.int8, device=master.device)
    if scale is None:
        scale = torch.empty((*lead, n, k // 32), dtype=torch.float8_e8m0fnu, device=master.device)
    c, s = codes.view(torch.uint8).view(-1, n, k // 2), scale.view(-1, n, k // 32)
    bounds = _boundaries(master.device)
    for a, b in _chunks(m.shape[0], n * k):
        chunk = m[a:b]
        sf = _scale(chunk.abs().amax(dim=-1).float(), FP4_MAX)
        normalized = chunk.float() / sf[..., None]
        nib = torch.bucketize(normalized.abs(), bounds, out_int32=True).to(torch.uint8)
        nib = (nib | ((normalized < 0).to(torch.uint8) * 8)).view(b - a, n, k)
        c[a:b] = nib[..., 0::2] | (nib[..., 1::2] << 4)
        s[a:b] = sf.to(torch.float8_e8m0fnu)
    return codes, scale


def scale_table(device, q: float) -> torch.Tensor:
    """``ue8m0`` byte of native's export scale for every BF16 block maximum: int16 ``[2^15]`` indexed by the BF16 bits
    of ``amax`` (sign cleared), computed by native's own operations on ``device`` (NaN / inf patterns: -1)."""
    bits = torch.arange(1 << 15, dtype=torch.int32, device=device).to(torch.int16)
    amax = bits.view(torch.bfloat16).float()
    s = _scale(amax, q)
    out = s.to(torch.float8_e8m0fnu).view(torch.uint8).to(torch.int16)
    return torch.where(torch.isfinite(amax), out, torch.full_like(out, -1))


# --------------------------------------------------------------------------------------------- trainer operands
KINDS = ("fp8", "fp4")


@dataclass
class Operand:
    """One FP8 / FP4 weight of the trainer: its BF16 ``master`` and the registered operand the forward reads and the
    weight stream ships (``codes`` and ``scale`` in checkpoint layout: E4M3 ``[N, K]`` + E8M0 ``[N / 32, K / 32]``, or
    packed E2M1 int8 ``[N, K / 2]`` + E8M0 ``[N, K / 32]``)."""
    name: str
    kind: str
    master: torch.Tensor
    codes: torch.Tensor
    scale: torch.Tensor


class Operands:
    """The trainer's FP8 / FP4 operands beside their BF16 masters (GLM's decision A): ``adopt`` records each master's
    digest when its operand is set (the release's bytes at load); ``refresh`` re-quantizes, in place, exactly the masters
    whose digest changed since (an optimizer step), by native's export rule, and records the new digests. A master the
    step left unchanged keeps its operand's bytes (the release's, at step 0), so the stream carries native's export of
    every trained weight and the release's bytes of every other.

    The weight stream checks what it ships (``check_current``, every sync; ``verify``, the strict form): the codes and
    scales the forward reads are the ones ``refresh`` wrote from the masters as they are now."""

    def __init__(self, operands: Sequence[Operand]):
        for op in operands:
            if op.kind not in KINDS:
                raise ValueError(f"{op.name}: kind must be one of {KINDS}")
        self.operands = list(operands)
        self._digests: list | None = None           # per operand: the master's digest its codes encode
        self._written: list | None = None           # per operand: the digests of (codes, scale) as last set
        self._refreshed: set[int] = set()           # operands refresh wrote at least once
        self.last = {"requantized": 0, "kept": 0}

    def _digest(self, tensors):
        from isoexec.ops.digest.ops import digest_terms
        return digest_terms([t.detach() for t in tensors]) if tensors else []

    def _masters(self):
        return self._digest([op.master for op in self.operands])

    def _bytes(self):
        terms = self._digest([t for op in self.operands for t in (op.codes, op.scale)])
        return [tuple(terms[2 * i:2 * i + 2]) for i in range(len(self.operands))]

    def adopt(self) -> None:
        """Record every master's digest as the state its operand encodes (after the load, before the first step)."""
        self._digests, self._written = self._masters(), self._bytes()
        self._refreshed = set()

    @torch.no_grad()
    def refresh(self) -> list[str]:
        """Re-quantize the changed masters into their operands (in place); returns their names. A pure requant: the
        masters are read, never written (the STE backward decodes its weight from the operand's codes). Call it after
        the step's distributed-optimizer parameter all-gather, so every master it reads is the step's final value."""
        if self._digests is None:
            raise RuntimeError("Operands.adopt() records the operands' masters before the first refresh")
        now = self._masters()
        changed = [i for i, (a, b) in enumerate(zip(now, self._digests)) if a != b]
        for i in changed:
            op = self.operands[i]
            fn = requant_fp8_32x32 if op.kind == "fp8" else requant_fp4_1x32
            fn(op.master.detach(), op.codes.detach(), op.scale.detach())
        self._digests, self._written = now, self._bytes()
        self._refreshed.update(changed)
        self.last = {"requantized": len(changed), "kept": len(self.operands) - len(changed)}
        return [self.operands[i].name for i in changed]

    def _tensors(self):
        return [t for op in self.operands for t in (op.master, op.codes, op.scale)]

    def _stale(self, terms, path: str = "") -> list[str]:
        if self._digests is None:
            raise RuntimeError("Operands.adopt() records the operands' masters before a sync")
        prefix = f"{path}." if path else ""
        return [prefix + op.name for i, op in enumerate(self.operands)
                if terms[3 * i] != self._digests[i] or tuple(terms[3 * i + 1:3 * i + 3]) != self._written[i]]

    def check_current(self) -> None:
        """Before a sync ships the operands: every master is the one its codes were set from, and no codes / scale were
        written since (refresh ran after the last master change, and nothing else wrote the operands). Raises
        ``WEIGHT_OPERANDS_STALE`` naming them. One digest pass over masters and operands."""
        check_current([self])

    @torch.no_grad()
    def verify(self, path: str = "") -> None:
        """``check_current``, then every operand refresh wrote is re-quantized from its master into scratch and compared
        byte for byte (``WEIGHT_OPERANDS_MISMATCH``). Operands refresh never wrote hold the release's bytes, which are
        not this rule's export of their decode; ``check_current`` holds them to the bytes adopted at load."""
        check_current([self], [path])
        bad = []
        for i in sorted(self._refreshed):
            op = self.operands[i]
            codes, scale = (requant_fp8_32x32 if op.kind == "fp8" else requant_fp4_1x32)(op.master.detach())
            if not (torch.equal(codes.view(torch.uint8), op.codes.detach().view(torch.uint8))
                    and torch.equal(scale.view(torch.uint8), op.scale.detach().view(torch.uint8))):
                bad.append(f"{path}.{op.name}" if path else op.name)
        if bad:
            raise ValueError(f"WEIGHT_OPERANDS_MISMATCH: {len(bad)} operands differ from the export of their master: "
                             f"{bad[:8]}")


def check_current(registries: Sequence[Operands], paths: Sequence[str] | None = None) -> None:
    """``Operands.check_current`` of several registries (a model's components, named by ``paths``) in one digest
    pass."""
    named = [(r, p) for r, p in zip(registries, paths or [""] * len(registries)) if r.operands]
    if not named:
        return
    terms = named[0][0]._digest([t for r, _ in named for t in r._tensors()])
    stale, at = [], 0
    for r, p in named:
        n = 3 * len(r.operands)
        stale += r._stale(terms[at:at + n], p)
        at += n
    if stale:
        raise ValueError(f"WEIGHT_OPERANDS_STALE: {len(stale)} operands do not hold the export of their current master "
                         f"(refresh after the step's parameter all-gather): {stale[:8]}")


__all__ = ["E2M1_BOUNDARIES", "FP4_MAX", "FP8_MAX", "KINDS", "Operand", "Operands", "check_current", "requant_fp4_1x32",
           "requant_fp8_32x32", "scale_table"]
