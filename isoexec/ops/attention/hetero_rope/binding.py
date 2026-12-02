"""One side of the class's RoPE and fused q/k norm: ``rope_sm90/csrc`` built for that side's device behind a
private instance of ``rope_sm90``'s torch binding, with the cos/sin table built on the CPU from the recipe's
definition (never by the device) and the callable factories ``ops/attention/resolve.py`` and
``ops/norms/resolve.py`` read off a rope seam package."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch

from isoexec.ops import _hetero_source as hs
from isoexec.ops.attention import hetero_recipe_rope as recipe


class TableDigestError(RuntimeError):
    """The CPU-built table is not the recipe's pinned table."""


@lru_cache(maxsize=8)
def cpu_table(theta: float, rotary_dim: int, positions: int) -> torch.Tensor:
    """The recipe's table as a CPU fp32 tensor ``[positions, rotary_dim]``; checked against the pin if there is one."""
    from isoexec.ops.attention.hetero_rope import table as T

    tab, _ = T.build(float(theta), int(rotary_dim), int(positions))
    want = recipe.TABLE_SHA256.get((float(theta), int(rotary_dim), int(positions)))
    if want is not None:
        got = T.sha256(tab)
        if got != want:
            raise TableDigestError(
                f"RoPE table (theta={theta}, rotary_dim={rotary_dim}, positions={positions}) has SHA-256 {got}, the "
                f"recipe pins {want}: this host's NumPy cos/sin is further than {T.GUARD} fp32 ulps from the true "
                f"value somewhere. Refusing: the other device would rotate by different angles.")
    return torch.from_numpy(tab)


class Side:
    ROPE_IMPL, QK_IMPL = recipe.ROPE_IMPL, recipe.QK_IMPL

    def __init__(self, arch: str):
        self.arch = arch
        self._ext, self._ready = None, False
        self._tables: dict[tuple, Any] = {}
        self.ops = hs.rebind("isoexec.ops.attention.rope_sm90.ops", f"{__package__}._ops_{arch}",
                             extension=self.ext, build_table=self.build_table, RECIPE_VERSION=recipe.VERSION)

    def build(self):
        if self._ext is None:
            self._ext = hs.build("rope", self.arch, recipe.CSRC, recipe.SOURCES, digest=recipe.source_digest(),
                                 include_cccl=True)
        return self._ext

    def ext(self):
        """For RUNNING: the device arch is checked once, on the first use; from then on the rebound binding
        reads the loaded extension without a Python frame."""
        if not self._ready:
            hs.require_device(self.arch, f"rope_{'sm90_100' if self.arch == 'sm90' else 'sm100_90'}")
            self.build()
            self.ops.extension = hs.constant(self._ext)
            self._ready = True
        return self._ext

    # -- table -------------------------------------------------------------------------------------------
    def build_table(self, theta: float, rotary_dim: int, max_positions: int, device, *, mrope_section=None,
                    mrope_interleaved: bool = False):
        """The recipe's table on ``device`` (``rope_sm90.ops.build_table``'s signature; no device arithmetic)."""
        from isoexec.ops.attention.rope_sm90 import reference as ref

        m1, m2 = ref.mrope_masks(rotary_dim, mrope_section, bool(mrope_interleaved))
        table = cpu_table(float(theta), int(rotary_dim), int(max_positions)).to(device)
        return self.ops.RopeTable(table, int(rotary_dim), float(theta), m1, m2)

    def table(self, device, theta: float, rotary_dim: int, sections=None, interleaved: bool = False):
        """One read-only table per (device, constants, length) for the process (64 MiB at the 27B constants)."""
        from isoexec.ops.attention.rope_sm90.integration import max_positions

        key = (torch.device(device), float(theta), int(rotary_dim), tuple(sections) if sections else None,
               bool(interleaved), max_positions())
        tab = self._tables.get(key)
        if tab is None:
            tab = self._tables[key] = self.build_table(key[1], key[2], key[5], key[0], mrope_section=key[3],
                                                       mrope_interleaved=key[4])
        return tab

    def resident_tensors(self):
        return {repr(key): value.table for key, value in self._tables.items()}

    # -- the callables the resolvers bind ------------------------------------------------------------------
    def rope_apply_for(self, constants):
        """``rope.apply`` for rows without a q/k norm: fn(q, k, freqs=None, *, style, rotary_dim, seq, ...)."""
        side = self

        def apply(q, k, freqs=None, *, style: str, rotary_dim: int, seq: Any = None, rotary=None,
                  input_pairs: str | None = None):
            if style != "neox":
                raise ValueError(f"the heterogeneous class binds rotate-half rope rows only, got style={style!r}")
            if constants is None or rotary_dim != constants[1]:
                raise ValueError(f"hetero rope: rotary_dim {rotary_dim} does not match the model constants {constants}")
            theta, rot, sections, inter = constants
            tab = side.table(q.device, theta, rot, sections, inter)
            pairs = input_pairs or "neox"
            if pairs == "neox" and not torch.is_grad_enabled() and not q.requires_grad and not k.requires_grad:
                try:  # engine / scoring forward: rotate the layer's own projection views in place (same bits)
                    return side.ops.rope(q, k, seq.positions, tab, style="neox", inplace=True)
                except ValueError:
                    pass
            return side.ops.rope(q, k, seq.positions, tab, style=pairs, out_style="neox")

        setattr(apply, "resident_tensors", self.resident_tensors)
        return apply

    def qk_norm_rope(self, cfg=None, *, zero_centered: bool = True):
        """fn(q, k, wq, wk, eps, *, seq, rotary, spec) -> (q, k): the fused q/k norm + rotation."""
        del cfg
        if not zero_centered:
            raise ValueError(f"the heterogeneous class declares its fused q/k norm for {recipe.CONVENTIONS} only")
        side = self

        def fused(q, k, wq, wk, eps, *, seq, rotary, spec):
            if rotary.style != "neox":
                raise ValueError(f"hetero q/k norm + rope binds rotate-half rows only, got {rotary.style!r}")
            tab = side.table(q.device, rotary.theta, rotary.rotary_dim, spec.mrope_section, spec.mrope_interleaved)
            return side.ops.qk_norm_rope(q, k, wq, wk, seq.positions, tab, eps, zero_centered=True)

        setattr(fused, "resident_tensors", self.resident_tensors)
        setattr(fused, "fused_qk_norm_rope", True)
        return fused


@lru_cache(None)
def side(arch: str) -> Side:
    if arch not in ("sm90", "sm100"):
        raise ValueError(f"the heterogeneous class has a side for sm90 and sm100, not {arch!r}")
    return Side(arch)


__all__ = ["Side", "TableDigestError", "cpu_table", "side"]
