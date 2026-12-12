"""Prefix checkpoints for packed CPR records whose first bytes encode the chunk-boundary state."""

from __future__ import annotations

import torch

from .gdn_cpr_state import _dev_idx


def _check_boundaries(rows, positions, chunk_size):
    if len(rows) != len(positions) or any(row <= 0 for row in rows):
        raise ValueError("[isoexec-gdn] each boundary checkpoint needs one live, non-padding row and position")
    if any(p <= 0 or p % chunk_size for p in positions):
        raise ValueError(f"[isoexec-gdn] boundary checkpoints exist only at positive multiples of {chunk_size}: {positions}")


@torch.no_grad()
def capture(layers, rows, positions, *, boundary_bytes, chunk_size, out=None):
    """Snapshot each row's boundary bytes and convolution window across the whole stack on the current stream.

    Each checkpoint is written once into storage of its own: ``out[i] = (rec, win)`` when given (a store's slab
    slots, shaped ``(layers, Hv, boundary_bytes)`` / ``(layers, *conv_row)``), else a fresh pair per row. The
    only transient is one layer's gathered rows."""
    _check_boundaries(rows, positions, chunk_size)
    if not rows:
        return []
    first = layers[0]
    boundary_size = boundary_bytes()
    rows_t = _dev_idx(rows, torch.long, first.ssm_state.device)
    if out is None:
        out = [(first.ssm_state.new_empty((len(layers), first.num_v_heads, boundary_size)),
                first.conv_state.new_empty((len(layers), *first.conv_state.shape[1:]))) for _ in rows]
    elif len(out) != len(rows):
        raise ValueError("[isoexec-gdn] one capture destination per row")
    for j, layer in enumerate(layers):
        rec = layer.ssm_state[:, :, :boundary_size].index_select(0, rows_t)
        win = layer.conv_state.index_select(0, rows_t)
        for i, (dst_rec, dst_win) in enumerate(out):
            dst_rec[j].copy_(rec[i])
            dst_win[j].copy_(win[i])
    return list(out)


@torch.no_grad()
def install(layers, rows, positions, checkpoints, *, boundary_bytes, chunk_size):
    """Restore the causal record prefix, convolution and every CTA's position. Open-chunk scratch is dead here."""
    _check_boundaries(rows, positions, chunk_size)
    if len(checkpoints) != len(rows):
        raise ValueError("[isoexec-gdn] each destination row needs one boundary checkpoint")
    if not rows:
        return
    first = layers[0]
    boundary_size = boundary_bytes()
    dev = first.ssm_state.device
    for rec, win in checkpoints:
        if (rec.shape != (len(layers), first.num_v_heads, boundary_size) or rec.dtype != torch.uint8
                or win.shape != (len(layers), *first.conv_state.shape[1:]) or win.dtype != first.conv_state.dtype
                or rec.device != dev or win.device != dev):
            raise RuntimeError("[isoexec-gdn] boundary checkpoint does not fit the destination GDN stack")
    rows_t = _dev_idx(rows, torch.long, dev)
    rec = torch.stack([c[0] for c in checkpoints], dim=1)
    win = torch.stack([c[1] for c in checkpoints], dim=1)
    pos = _dev_idx(positions, torch.int32, dev).view(-1, 1, 1)
    for j, layer in enumerate(layers):
        layer.ssm_state[rows_t, :, :boundary_size] = rec[j]
        layer.conv_state[rows_t] = win[j]
        layer.records.pos[rows_t] = pos
        layer._row_pos.update(zip(rows, positions))
