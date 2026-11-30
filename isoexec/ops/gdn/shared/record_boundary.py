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
def capture(layers, rows, positions, *, boundary_bytes, chunk_size):
    """Snapshot each row's boundary bytes and convolution window across the whole stack on the current stream."""
    _check_boundaries(rows, positions, chunk_size)
    if not rows:
        return []
    first = layers[0]
    boundary_size = boundary_bytes()
    rows_t = _dev_idx(rows, torch.long, first.ssm_state.device)
    rec = first.ssm_state.new_empty((len(rows), len(layers), first.num_v_heads, boundary_size))
    win = first.conv_state.new_empty((len(rows), len(layers), *first.conv_state.shape[1:]))
    for j, layer in enumerate(layers):
        rec[:, j] = layer.ssm_state[:, :, :boundary_size].index_select(0, rows_t)
        win[:, j] = layer.conv_state.index_select(0, rows_t)
    if len(rows) == 1:
        return [(rec[0], win[0])]
    # The store evicts rows independently. Each entry must own only its own storage.
    return [(rec[i].clone(), win[i].clone()) for i in range(len(rows))]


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
