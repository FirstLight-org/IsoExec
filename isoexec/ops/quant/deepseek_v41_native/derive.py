"""The V4.1 low-bit trainer's FP8 / FP4 codes, derived on use from its BF16 masters and resident UE8M0 scales.

The trainer holds each trained FP8 / FP4 projection as its BF16 master and the block scales its codes were encoded
with; the codes themselves are not resident (``models/deepseek_v4_1_flash/holders.Proj.release_codes``). A consumer
(the forward's projections and MoE operands, the straight-through backward's ``W_deq``, the weight stream) derives
them here when it needs them and keeps none.

The derivation is the requantizer's encoding step with the scale given (``requant.py``; the scale step is not
repeated): ``q = x / s`` in binary32 (``s = 2^(byte - 127)``, exact), then

* FP8  E4M3 ``codes = e4m3(q)`` (torch's cast: nearest even, ``-0`` kept), 32 x 32 blocks;
* FP4  E2M1 ``nibble = bucketize(|q|, E2M1_BOUNDARIES)`` with the sign bit by the operand's ``rule``, 1 x 32 blocks,
       two per byte, low nibble = even K.

Two rules, per projection, select the sign of an FP4 zero, the one place the release's bytes and native's export
differ given the scale (FP8 keeps ``-0`` either way):

* ``release`` (``native=False``, the operand's codes are the checkpoint's): the sign bit of ``q`` (a ``-0`` value keeps
  its ``0x8`` nibble). With the release's own scales this reproduces every byte of the release from the exact decode
  of its codes: the masters at load. The trainer's load checks it per tensor before it frees the codes it loaded.
* ``native`` (``native=True``, the requantizer wrote the operand after a step): ``q < 0``, native SkyRL's export rule.
  With the scale the requantizer wrote (``requant.export_scale_*``), the codes are its codes, byte for byte.

``W_deq`` (the values the forward multiplied, the straight-through backward's weight): ``derive_values``, the codes'
exact BF16 decode; under the release rule this is the master itself (the master is the decode of the release's codes,
and ``derive_codes`` reproduces them), so no copy is made (``Derived.values``).

CUDA: one fused kernel per call over up to 64 tensors of one geometry (``_extension``, ``csrc/derive.cu``), with the
torch program's binary32 operations. Other devices: ``reference_codes`` / ``reference_values``, that torch program.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from .requant import E2M1_BOUNDARIES

KINDS = ("fp8", "fp4")
#: Tensors one kernel launch takes (``csrc/derive.cu`` ``kMaxTensors``).
MAX_TENSORS = 64

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _kind(kind: str) -> int:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    return KINDS.index(kind)


def code_shape(kind: str, n: int, k: int) -> tuple[int, int]:
    """The codes of a ``[N, K]`` master: E4M3 ``[N, K]`` or packed E2M1 ``[N, K / 2]``."""
    return (n, k) if _kind(kind) == 0 else (n, k // 2)


def scale_shape(kind: str, n: int, k: int) -> tuple[int, int]:
    """The UE8M0 block scales of a ``[N, K]`` master: ``[ceil(N / 32), K / 32]`` (FP8) or ``[N, K / 32]`` (FP4)."""
    return (-(-n // 32), k // 32) if _kind(kind) == 0 else (n, k // 32)


def code_dtype(kind: str) -> torch.dtype:
    return torch.float8_e4m3fn if _kind(kind) == 0 else torch.int8


def _block_scales(master: torch.Tensor, scale: torch.Tensor, kind: str) -> torch.Tensor:
    """binary32 ``2^(byte - 127)`` broadcast to ``master``'s elements (from the bits: byte 0 is the subnormal
    ``2^-127``, 255 NaN)."""
    n, k = master.shape
    b = scale.view(torch.uint8).to(torch.int32)
    bits = torch.where(b == 0, torch.full_like(b, 0x00400000),
                       torch.where(b == 255, torch.full_like(b, 0x7FC00000), b << 23))
    s = bits.view(torch.float32)
    if _kind(kind) == 0:
        s = s.repeat_interleave(32, 0)[:n]
    return s.repeat_interleave(32, 1)


def reference_codes(master: torch.Tensor, scale: torch.Tensor, kind: str, *, native: bool) -> torch.Tensor:
    """The codes of ``master`` at ``scale`` by the torch program (any device): ``requant.py``'s encoding step."""
    q = master.float() / _block_scales(master, scale, kind)
    if _kind(kind) == 0:
        return q.to(torch.float8_e4m3fn)
    bounds = torch.tensor(E2M1_BOUNDARIES, dtype=torch.float32, device=master.device)
    nib = torch.bucketize(q.abs(), bounds, out_int32=True).to(torch.uint8)
    neg = (q < 0) if native else torch.signbit(q)
    nib = nib | (neg.to(torch.uint8) * 8)
    return (nib[:, 0::2] | (nib[:, 1::2] << 4)).view(torch.int8)


def reference_values(master: torch.Tensor, scale: torch.Tensor, kind: str, *, native: bool) -> torch.Tensor:
    """The exact BF16 decode of ``reference_codes`` (any device)."""
    codes = reference_codes(master, scale, kind, native=native)
    s = _block_scales(master, scale, kind)
    if _kind(kind) == 0:
        return (codes.float() * s).to(torch.bfloat16)
    b = codes.view(torch.uint8)
    nib = torch.stack((b & 15, b >> 4), -1).view(master.shape).long()
    table = torch.tensor((*_E2M1, *(-v for v in _E2M1)), dtype=torch.float32, device=master.device)
    return (table[nib] * s).to(torch.bfloat16)


def _check(master: torch.Tensor, scale: torch.Tensor, kind: str) -> None:
    if master.dtype != torch.bfloat16 or master.dim() != 2 or master.shape[1] % 32:
        raise ValueError(f"expected a BF16 master [N, K] with K % 32 == 0, got {master.dtype} {tuple(master.shape)}")
    if tuple(scale.shape) != scale_shape(kind, *master.shape) or scale.element_size() != 1:
        raise ValueError(f"{kind} scales of {tuple(master.shape)} are {scale_shape(kind, *master.shape)} bytes, got "
                         f"{scale.dtype} {tuple(scale.shape)}")


def _derive(masters, scales, kind, native, outs, values):
    for m, s in zip(masters, scales):
        _check(m, s, kind)
    if not masters:
        return []
    if outs is None:
        n, k = masters[0].shape
        shape, dtype = ((n, k), torch.bfloat16) if values else (code_shape(kind, n, k), code_dtype(kind))
        outs = [torch.empty(shape, dtype=dtype, device=m.device) for m in masters]
    if masters[0].is_cuda:
        from ._extension import extension
        ext = extension()
        for at in range(0, len(masters), MAX_TENSORS):
            sl = slice(at, at + MAX_TENSORS)
            ext.derive([m.detach() for m in masters[sl]], [s.detach().view(torch.uint8) for s in scales[sl]],
                       [o.view(torch.uint8) if not values else o for o in outs[sl]], _kind(kind), bool(native),
                       bool(values))
        return list(outs)
    fn = reference_values if values else reference_codes
    for m, s, o in zip(masters, scales, outs):
        o.copy_(fn(m.detach(), s.detach(), kind, native=native).view(o.dtype).view(o.shape))
    return list(outs)


@torch.no_grad()
def derive_codes(masters: Sequence[torch.Tensor], scales: Sequence[torch.Tensor], kind: str, *, native: bool,
                 outs: Sequence[torch.Tensor] | None = None) -> list[torch.Tensor]:
    """The codes of each ``master`` at its ``scale`` (one geometry; see the module docstring). ``outs``: contiguous
    byte-size tensors to write (e.g. slices of a stack), else new ones."""
    return _derive(list(masters), list(scales), kind, native, None if outs is None else list(outs), False)


@torch.no_grad()
def derive_values(masters: Sequence[torch.Tensor], scales: Sequence[torch.Tensor], kind: str, *, native: bool,
                  outs: Sequence[torch.Tensor] | None = None) -> list[torch.Tensor]:
    """``W_deq``: the exact BF16 decode of each ``derive_codes`` output, written in one pass (no codes formed)."""
    return _derive(list(masters), list(scales), kind, native, None if outs is None else list(outs), True)


@dataclass(frozen=True, eq=False)
class Derived:
    """One projection's operand as a consumer reads it at one point (a forward and its backward): the master, the
    resident scale and the sign rule, with the parameters' versions then, so a later read (the backward's ``W_deq``)
    refuses an in-place change between the two."""

    kind: str
    master: torch.Tensor
    scale: torch.Tensor
    native: bool
    versions: tuple = field(default=())

    @classmethod
    def of(cls, kind: str, master: torch.Tensor, scale: torch.Tensor, native: bool) -> "Derived":
        return cls(kind, master, scale, bool(native), (master._version, scale._version))

    def _current(self) -> None:
        if self.versions and self.versions != (self.master._version, self.scale._version):
            raise RuntimeError("a derived operand's master or scale was modified in place after the forward read it")

    @property
    def shape(self) -> tuple[int, int]:
        return code_shape(self.kind, *self.master.shape)

    def codes(self, out: torch.Tensor | None = None) -> torch.Tensor:
        self._current()
        return derive_codes([self.master], [self.scale], self.kind, native=self.native,
                            outs=None if out is None else [out])[0]

    def values(self, out: torch.Tensor | None = None) -> torch.Tensor:
        """``W_deq`` BF16 ``[N, K]``: under the release rule the master itself (copied into ``out`` if given), else
        the decode of the derived codes."""
        self._current()
        if not self.native:
            if out is None:
                return self.master.detach()
            return out.copy_(self.master.detach())
        return derive_values([self.master], [self.scale], self.kind, native=True,
                             outs=None if out is None else [out])[0]


def derive_many(operands: Sequence[Derived], outs: Sequence[torch.Tensor], *, values: bool) -> None:
    """``Derived.codes`` / ``Derived.values`` of several operands into ``outs`` (e.g. the slices of an expert stack),
    batched into one launch per (geometry, kind, rule)."""
    groups: dict = {}
    for d, o in zip(operands, outs):
        d._current()
        if values and not d.native:
            o.copy_(d.master.detach())
            continue
        groups.setdefault((tuple(d.master.shape), d.kind, d.native), []).append((d, o))
    for (_, kind, native), members in groups.items():
        _derive([d.master for d, _ in members], [d.scale for d, _ in members], kind, native,
                [o for _, o in members], values)


__all__ = ["Derived", "KINDS", "MAX_TENSORS", "code_dtype", "code_shape", "derive_codes", "derive_many",
           "derive_values", "reference_codes", "reference_values", "scale_shape"]
