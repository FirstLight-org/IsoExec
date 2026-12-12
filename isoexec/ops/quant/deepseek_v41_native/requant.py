"""Weight-sync requantizer: native SkyRL's BF16 -> FP8 32x32 / MXFP4 1x32 export rule, batched on the trainer's device.
The same torch operations in the same order as native; every op is block-local, so batching changes no byte."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

FP8_MAX = 448.0
FP4_MAX = 6.0
FP8_BLOCK = 32
FP4_BLOCK = 32
E2M1_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
#: Bounds the binary32 temporaries of one call.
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
    """Native's 32x32 FP8 export of ``master [..., N, K]`` -> (E4M3 codes, E8M0 scales), into ``codes``/``scale``."""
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
        sf = _scale(blocks.abs().amax(dim=(-3, -1)).float(), FP8_MAX)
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
    """Native's 1x32 MXFP4 export of ``master [..., N, K]`` -> (packed E2M1 int8, low nibble = even K; E8M0 scales)."""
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


@torch.no_grad()
def export_scale_fp8_32x32(master: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
    """The E8M0 scales ``requant_fp8_32x32`` writes, alone (for operands whose codes are derived on use)."""
    _check(master, FP8_BLOCK)
    *lead, n, k = master.shape
    m = master.reshape(-1, n // 32, 32, k // 32, 32)
    if scale is None:
        scale = torch.empty((*lead, n // 32, k // 32), dtype=torch.float8_e8m0fnu, device=master.device)
    s = scale.view(-1, n // 32, k // 32)
    for a, b in _chunks(m.shape[0], n * k):
        s[a:b] = _scale(m[a:b].abs().amax(dim=(-3, -1)).float(), FP8_MAX).to(torch.float8_e8m0fnu)
    return scale


@torch.no_grad()
def export_scale_fp4_1x32(master: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
    """The E8M0 scales ``requant_fp4_1x32`` writes, alone."""
    _check(master, 1)
    *lead, n, k = master.shape
    m = master.reshape(-1, n, k // 32, 32)
    if scale is None:
        scale = torch.empty((*lead, n, k // 32), dtype=torch.float8_e8m0fnu, device=master.device)
    s = scale.view(-1, n, k // 32)
    for a, b in _chunks(m.shape[0], n * k):
        s[a:b] = _scale(m[a:b].abs().amax(dim=-1).float(), FP4_MAX).to(torch.float8_e8m0fnu)
    return scale


def scale_table(device, q: float) -> torch.Tensor:
    """Native's export scale byte for every non-negative BF16 ``amax`` bit pattern, on ``device`` (non-finite: -1)."""
    bits = torch.arange(1 << 15, dtype=torch.int32, device=device).to(torch.int16)
    amax = bits.view(torch.bfloat16).float()
    s = _scale(amax, q)
    out = s.to(torch.float8_e8m0fnu).view(torch.uint8).to(torch.int16)
    return torch.where(torch.isfinite(amax), out, torch.full_like(out, -1))


KINDS = ("fp8", "fp4")


@dataclass(eq=False)
class Operand:
    """A trainer FP8 / FP4 weight: BF16 master and checkpoint-layout codes (None: derived on use) and scale.
    ``native``: the codes are native's export of the master, else the release's bytes."""
    name: str
    kind: str
    master: torch.Tensor
    codes: torch.Tensor | None
    scale: torch.Tensor
    native: bool = False

    def stored(self) -> list:
        return [self.scale] if self.codes is None else [self.codes, self.scale]

    def derived(self):
        from .derive import Derived
        return Derived.of(self.kind, self.master, self.scale, self.native)


class Operands:
    """The trainer's operands; ``refresh`` requantizes only masters whose digest changed, so untouched weights keep the
    release's bytes."""

    def __init__(self, operands: Sequence[Operand]):
        for op in operands:
            if op.kind not in KINDS:
                raise ValueError(f"{op.name}: kind must be one of {KINDS}")
        self.operands = list(operands)
        self._digests: list | None = None           # master digest each operand encodes
        self._written: list | None = None           # digests of each operand's stored tensors as last set
        self.last = {"requantized": 0, "kept": 0}

    def _digest(self, tensors):
        from isoexec.ops.digest.ops import digest_terms
        return digest_terms([t.detach() for t in tensors]) if tensors else []

    def _masters(self):
        return self._digest([op.master for op in self.operands])

    def _bytes(self):
        terms, out, at = self._digest([t for op in self.operands for t in op.stored()]), [], 0
        for op in self.operands:
            n = len(op.stored())
            out.append(tuple(terms[at:at + n]))
            at += n
        return out

    def adopt(self) -> None:
        """Record the loaded masters as the state the release's bytes encode."""
        self._digests, self._written = self._masters(), self._bytes()
        for op in self.operands:
            op.native = False

    @torch.no_grad()
    def refresh(self) -> list[str]:
        """Requantize changed masters in place and return their names; call after the step's parameter all-gather."""
        if self._digests is None:
            raise RuntimeError("Operands.adopt() records the operands' masters before the first refresh")
        now = self._masters()
        changed = [i for i, (a, b) in enumerate(zip(now, self._digests)) if a != b]
        for i in changed:
            op = self.operands[i]
            if op.codes is None:
                (export_scale_fp8_32x32 if op.kind == "fp8" else export_scale_fp4_1x32)(op.master.detach(),
                                                                                          op.scale.detach())
            else:
                fn = requant_fp8_32x32 if op.kind == "fp8" else requant_fp4_1x32
                fn(op.master.detach(), op.codes.detach(), op.scale.detach())
            op.native = True
        self._digests, self._written = now, self._bytes()
        self.last = {"requantized": len(changed), "kept": len(self.operands) - len(changed)}
        return [self.operands[i].name for i in changed]

    def _tensors(self):
        return [t for op in self.operands for t in (op.master, *op.stored())]

    def _stale(self, terms, path: str = "") -> list[str]:
        if self._digests is None:
            raise RuntimeError("Operands.adopt() records the operands' masters before a sync")
        prefix = f"{path}." if path else ""
        stale, at = [], 0
        for i, op in enumerate(self.operands):
            n = 1 + len(op.stored())
            if terms[at] != self._digests[i] or tuple(terms[at + 1:at + n]) != self._written[i]:
                stale.append(prefix + op.name)
            at += n
        return stale

    def check_current(self) -> None:
        """Raise ``WEIGHT_OPERANDS_STALE`` if a master or operand changed since the last ``refresh``/``adopt``."""
        check_current([self])

    @torch.no_grad()
    def verify(self, path: str = "") -> None:
        """``check_current``, then every refreshed operand byte-compared with a fresh export of its master."""
        check_current([self], [path])
        bad = []
        for op in self.operands:
            if not op.native:
                continue
            codes, scale = (requant_fp8_32x32 if op.kind == "fp8" else requant_fp4_1x32)(op.master.detach())
            held = op.codes.detach() if op.codes is not None else op.derived().codes()
            if not (torch.equal(codes.view(torch.uint8), held.view(torch.uint8))
                    and torch.equal(scale.view(torch.uint8), op.scale.detach().view(torch.uint8))):
                bad.append(f"{path}.{op.name}" if path else op.name)
        if bad:
            raise ValueError(f"WEIGHT_OPERANDS_MISMATCH: {len(bad)} operands differ from the export of their master: "
                             f"{bad[:8]}")


def check_current(registries: Sequence[Operands], paths: Sequence[str] | None = None) -> None:
    """``Operands.check_current`` of several registries in one digest pass."""
    named = [(r, p) for r, p in zip(registries, paths or [""] * len(registries)) if r.operands]
    if not named:
        return
    terms = named[0][0]._digest([t for r, _ in named for t in r._tensors()])
    stale, at = [], 0
    for r, p in named:
        n = len(r._tensors())
        stale += r._stale(terms[at:at + n], p)
        at += n
    if stale:
        raise ValueError(f"WEIGHT_OPERANDS_STALE: {len(stale)} operands do not hold the export of their current master "
                         f"(refresh after the step's parameter all-gather): {stale[:8]}")


__all__ = ["E2M1_BOUNDARIES", "FP4_MAX", "FP8_MAX", "KINDS", "Operand", "Operands", "check_current",
           "export_scale_fp4_1x32", "export_scale_fp8_32x32", "requant_fp4_1x32", "requant_fp8_32x32", "scale_table"]
