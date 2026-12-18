"""Prefix checkpoints for packed CPR records whose first bytes encode the chunk-boundary state."""

from __future__ import annotations

import torch

from .gdn_cpr_state import _dev_idx

#: Ceiling on the device bytes :func:`install` holds beyond the pools and the checkpoints themselves: the rows of
#: one layer it gathers from distinct checkpoints at a time. Independent of how many requests resume in a step.
INSTALL_TRANSIENT_BYTES = 64 << 20


def _check_boundaries(rows, positions, chunk_size):
    if len(rows) != len(positions) or any(row <= 0 for row in rows):
        raise ValueError("[isoexec-gdn] each boundary checkpoint needs one live, non-padding row and position")
    if any(p <= 0 or p % chunk_size for p in positions):
        raise ValueError(f"[isoexec-gdn] boundary checkpoints exist only at positive multiples of {chunk_size}: {positions}")


@torch.no_grad()
def capture(layers, rows, positions, *, boundary_bytes, chunk_size, out=None):
    """Snapshot each row's boundary bytes and convolution window across the whole stack on the current stream.

    Each checkpoint is written once into storage of its own: ``out[i] = (rec, win)`` when given (a store's slab
    slots, shaped ``(layers, Hv, boundary_bytes)`` / ``(layers, *conv_row)``), else a fresh pair per row. Each
    row is copied from the pool straight into its destination: no transient."""
    _check_boundaries(rows, positions, chunk_size)
    if not rows:
        return []
    first = layers[0]
    boundary_size = boundary_bytes()
    if out is None:
        out = [(first.ssm_state.new_empty((len(layers), first.num_v_heads, boundary_size)),
                first.conv_state.new_empty((len(layers), *first.conv_state.shape[1:]))) for _ in rows]
    elif len(out) != len(rows):
        raise ValueError("[isoexec-gdn] one capture destination per row")
    for j, layer in enumerate(layers):
        state, conv = layer.ssm_state, layer.conv_state
        for row, (dst_rec, dst_win) in zip(rows, out):
            dst_rec[j].copy_(state[row, :, :boundary_size])
            dst_win[j].copy_(conv[row])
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
    pos = _dev_idx(positions, torch.int32, dev).view(-1, 1, 1)
    # Stacking every checkpoint whole before the scatter holds a second copy of all of them (requests x layers x
    # Hv x boundary bytes: +2.4 GiB for 64 hits on the 27B TP4 stack), unbounded in the hit count and outside
    # the store's budget. Instead:
    #   - requests resuming the SAME checkpoint (one prompt sampled n times: the common hit) are written from its
    #     storage directly, broadcast over their rows -- no transient, the checkpoint is read once per layer;
    #   - the others are gathered one layer at a time, at most INSTALL_TRANSIENT_BYTES of rows per scatter.
    # Same bytes in the same rows either way.
    by_ckpt: dict[tuple[int, int], list[int]] = {}
    for i, c in enumerate(checkpoints):
        by_ckpt.setdefault((id(c[0]), id(c[1])), []).append(i)
    shared = [(checkpoints[idx[0]], _dev_idx([rows[i] for i in idx], torch.long, dev))
              for idx in by_ckpt.values() if len(idx) > 1]
    single = [idx[0] for idx in by_ckpt.values() if len(idx) == 1]
    single_rows = _dev_idx([rows[i] for i in single], torch.long, dev)
    rec0, win0 = checkpoints[0]
    per_row = (rec0[0].numel() * rec0.element_size() + win0[0].numel() * win0.element_size())
    step = max(1, INSTALL_TRANSIENT_BYTES // per_row)
    for j, layer in enumerate(layers):
        state, conv = layer.ssm_state, layer.conv_state
        for (rec, win), dst in shared:
            state[dst, :, :boundary_size] = rec[j]
            conv[dst] = win[j]
        for s in range(0, len(single), step):
            part = single[s:s + step]
            dst = single_rows[s:s + step]
            state[dst, :, :boundary_size] = torch.stack([checkpoints[i][0][j] for i in part])
            conv[dst] = torch.stack([checkpoints[i][1][j] for i in part])
        layer.records.pos[rows_t] = pos
        layer._row_pos.update(zip(rows, positions))
