"""The log-softmax recipe evaluated literally from the recipe module's own data (``hetero_recipe.members`` /
``shard_tree``): one rounded operation per statement, vectorised over rows, shards and lanes only -- never over
a lane's chain, the lane chain or a tree level's operand order.

Run on the CUDA device: the lane program needs libdevice's ``expf`` and the shard merge libdevice's fp64
``exp`` / ``log``; ``torch.exp`` / ``torch.log`` there are those functions, each one elementwise call. Every
other statement is an IEEE add / sub / mul / div / max / select. No entropy partial.
"""

from __future__ import annotations

import torch

from isoexec.ops.logprobs import hetero_recipe as recipe

NINF = float("-inf")


def _lanes(v: torch.Tensor):
    """``v [..., S]`` as ``(u [..., visits, LANES, strip], present [visits, LANES])`` in the lanes' own order."""
    s = v.shape[-1]
    visits = max(len(recipe.members(s, lane)) for lane in range(recipe.LANES)) // recipe.STRIP
    idx = torch.zeros(visits, recipe.LANES, recipe.STRIP, dtype=torch.long, device="cpu")
    present = torch.zeros(visits, recipe.LANES, dtype=torch.bool, device="cpu")
    for lane in range(recipe.LANES):
        cols = recipe.members(s, lane)
        if cols:
            n = len(cols) // recipe.STRIP
            idx[:n, lane] = torch.tensor(cols).view(n, recipe.STRIP)
            present[:n, lane] = True
    return v[..., idx.to(v.device)], present.to(v.device)


def segment_partial(v: torch.Tensor):
    """``(M, S)`` fp32 ``[...]`` of segments ``v [..., S]`` (fp32): the online lane program and the lane chain."""
    u, present = _lanes(v)
    shape = u.shape[:-3] + u.shape[-2:-1]
    m = torch.full(shape, NINF, device=v.device, dtype=torch.float32)
    s = torch.zeros(shape, device=v.device, dtype=torch.float32)
    for i in range(u.shape[-3]):
        for j in range(recipe.STRIP):
            x = u[..., i, :, j]
            rescaled = s * torch.exp(m - x)
            rescaled = rescaled + 1.0
            added = s + torch.exp(x - m)
            new = torch.where(x > m, rescaled, torch.where(x != NINF, added, s))
            s = torch.where(present[i], new, s)
            m = torch.where(present[i] & (x > m), x, m)
    top = m.amax(-1)
    scaled = s * torch.exp(m - top[..., None])
    lane = torch.where((m == NINF) & (s == 0), torch.zeros_like(s), scaled)
    total = lane[..., 0]
    for i in range(1, lane.shape[-1]):
        total = total + lane[..., i]
    return top, total


def shard_states(x: torch.Tensor, shards: int = recipe.VOCAB_SHARDS, temperature: float | None = None):
    """``(M, S)`` fp32 ``[rows, shards]`` for rows ``x [rows, shards * S]`` holding ``shards`` whole shards."""
    rows, width = x.shape
    seg = recipe.policy.reduce(width // shards)
    if (seg.G, seg.merge) != (1, "tree"):
        raise ValueError(f"the recipe states one segment per shard, not {seg}")
    v = x.float()
    if temperature is not None:
        v = v / torch.tensor(temperature, dtype=torch.float32, device=x.device)
    return segment_partial(v.view(rows, shards, seg.S))


def row_state(m: torch.Tensor, s: torch.Tensor):
    """The shard merge over all 8 partials ``[rows, 8]``: ``(M fp32, logS fp64)``."""
    if m.shape[-1] != recipe.VOCAB_SHARDS:
        raise ValueError("the row tree is over all d_max shards")
    top = m.amax(-1)
    nan = torch.full(s.shape, float("nan"), device=s.device, dtype=torch.float64)
    w = s.double() * torch.exp(m.double() - top.double()[:, None])
    w = torch.where(m == NINF, torch.where(s == 0, torch.zeros_like(w), nan), w)
    parts = [w[:, g] for g in range(w.shape[1])]
    for level in recipe.shard_tree(len(parts)):
        for left, right in level:
            parts[left] = parts[left] + parts[right]
    return top, torch.where(top == NINF, nan[:, 0], torch.log(parts[0]))


def full_logprobs(x: torch.Tensor, temperature: float | None = None) -> torch.Tensor:
    """fp32 ``[rows, V]``: ``(v - M) - RN32(logS)``."""
    m, ls = row_state(*shard_states(x, recipe.VOCAB_SHARDS, temperature))
    v = x.float()
    if temperature is not None:
        v = v / torch.tensor(temperature, dtype=torch.float32, device=x.device)
    return (v - m[:, None]) - ls.float()[:, None]


__all__ = ["full_logprobs", "row_state", "segment_partial", "shard_states"]
