"""Portable inputs and hashes for the heterogeneous attention's batteries (both sides run the same module).

Two bundles live in ``oracle/``:

``b200_attn_bitwise.json``  upstream's committed Blackwell run of its bitwise suite (reference hashes of ``out`` and
                            ``lse`` per case and exp variant). ``inputs`` regenerates a case's q/k/v with upstream's
                            generator (the vendored ``common/corpus.py``) and checks them against ``in_sha256``.
``h100_attn_isoexec.json``  IsoExec's own scenarios -- variable-length packed batches and paged decode steps at the
                            recipe's SEG, through the two cores -- hashed on Hopper through ``gqa_sm90_100``
                            (``python -m isoexec.ops.attention.hetero_attn.corpus --write`` on an sm90 device). The
                            Blackwell side's battery compares its own results with it.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import torch

from isoexec.ops import _hetero_build as hb
from isoexec.ops.attention import hetero_recipe as recipe
from isoexec.ops.attention.hetero_attn import ORACLE, TREE

TWIN_BUNDLE = ORACLE.with_name("h100_attn_isoexec.json")
D = recipe.HEAD_DIM


def vendored():
    return hb.vendored_module(TREE, "common/corpus.py")


def sha(t: torch.Tensor) -> str:
    return vendored().tensor_sha256(t)


@lru_cache(None)
def oracle() -> dict:
    return json.loads(ORACLE.read_text())["records"]


def inputs(rec: dict, device="cuda"):
    """Upstream ``attention/suite.py::make_inputs`` for one oracle record -> ``(q, k, v, in_sha256)``."""
    c = vendored()
    B, Sq, Sk, Hq, Hkv = rec["shape"]
    qs, ks = (B, Sq, Hq, D), (B, Sk, Hkv, D)
    kind, sc, s = rec["kind"], rec["in_scale"], rec["seed"]
    if kind == "ramp":  # K rows of tile t scaled by 1 + 1.5 t
        q = c.bf16_bits(qs, s, "normal")
        x = c.bf16_bits_to_f32(c.bf16_bits(ks, s + 1, "normal"))
        t = (np.arange(Sk) // 128).astype(np.float32)
        k = c.f32_to_bf16_bits((x * (np.float32(1) + np.float32(1.5) * t)[None, :, None, None]).astype(np.float32))
        v = c.bf16_bits(ks, s + 2, "normal")
    else:
        q, k, v = c.bf16_bits(qs, s, kind, sc), c.bf16_bits(ks, s + 1, kind, sc), c.bf16_bits(ks, s + 2, kind, sc)
    in_sha = c.array_sha256(np.concatenate([q.ravel(), k.ravel(), v.ravel()]))
    return c.to_torch_bf16(q, device), c.to_torch_bf16(k, device), c.to_torch_bf16(v, device), in_sha


# ----------------------------------------------------------------------------- packed / paged staging


def packed(lens, Hq: int, Hkv: int, seed: int, device="cuda", kind: str = "normal"):
    """Packed q [T, Hq, D], k/v [T, Hkv, D] and int32 ``cu_seqlens`` for sequences of ``lens`` (portable bytes)."""
    c = vendored()
    T = int(sum(lens))
    q = c.to_torch_bf16(c.bf16_bits((T, Hq, D), seed, kind), device)
    k = c.to_torch_bf16(c.bf16_bits((T, Hkv, D), seed + 1, kind), device)
    v = c.to_torch_bf16(c.bf16_bits((T, Hkv, D), seed + 2, kind), device)
    cu = torch.tensor(np.concatenate([[0], np.cumsum(lens)]), dtype=torch.int32, device=device)
    return q, k, v, cu


def paged(k: torch.Tensor, v: torch.Tensor, lens, page: int, seed: int, spare: int = 5, *, garbage: str = "normal",
          stacked: bool = False):
    """A paged cache holding the packed ``k``/``v`` of sequences ``lens`` at shuffled blocks.

    Unused blocks and the tail of each last block hold finite garbage, and block-table entries past a sequence's
    blocks are -1: a core that read either would not reproduce the dense result. ``garbage``: ``"normal"``
    (3 * N(0, 1)), or ``"hostile"`` -- K rows that would win every max if they were scored, and V rows that are
    large and all NEGATIVE: a kernel that reads the tail of a tile from the page multiplies exactly these V rows
    by P = +0, i.e. adds -0 terms where a dense call adds +0 (RECIPE 2.1; with ``signed_zero_values`` the whole
    sum is then signed zeros). ``stacked``: K and V are the two halves of one
    ``[num_blocks, 2, page, Hk, D]`` allocation (the engine's layout), returned as strided views.
    Returns ``(k_cache, v_cache [num_blocks, page, Hk, D], block_table [B, max_blocks] int32)``.
    """
    Hk = k.shape[1]
    nblk = [-(-int(L) // page) for L in lens]
    total = sum(nblk) + spare
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(total, generator=g).tolist()
    kc = (torch.randn((total, page, Hk, D), generator=g) * 3).to(torch.bfloat16).to(k.device)
    vc = (torch.randn((total, page, Hk, D), generator=g) * 3).to(torch.bfloat16).to(k.device)
    if garbage == "hostile":
        kc = (kc.float() * 40).to(torch.bfloat16)
        vc = (-(vc.float().abs() * 1000 + 1)).to(torch.bfloat16)
    elif garbage != "normal":
        raise ValueError(f"garbage must be normal or hostile (got {garbage!r})")
    if stacked:
        both = torch.stack([kc, vc], dim=1)
        kc, vc = both.unbind(1)
    table = torch.full((len(lens), max(nblk + [1])), -1, dtype=torch.int32, device="cpu")
    at = used = 0
    for b, L in enumerate(lens):
        L = int(L)
        blocks = order[used:used + nblk[b]]
        used += nblk[b]
        table[b, :nblk[b]] = torch.tensor(blocks, dtype=torch.int32)
        if L:
            idx = torch.tensor(blocks, device=k.device)
            pad = nblk[b] * page - L
            kk, vv = k[at:at + L], v[at:at + L]
            if pad:
                kk = torch.cat([kk, kc[blocks[-1], page - pad:]])
                vv = torch.cat([vv, vc[blocks[-1], page - pad:]])
            kc[idx] = kk.view(nblk[b], page, Hk, D)
            vc[idx] = vv.view(nblk[b], page, Hk, D)
        at += L
    return kc, vc, table.to(k.device)


def signed_zero_values(v: torch.Tensor, lens) -> torch.Tensor:
    """A copy of packed ``v`` in which, per sequence, whole feature columns are exact zeros: features 0..7 are +0
    and 8..15 are -0 for every key, and feature 16 is -0 for every key but the first. The sums over such a
    column are sums of signed zeros, the one place where an extra ``+0 * garbage`` term could show."""
    v = v.clone()
    bits = v.view(torch.int16)
    at = 0
    for L in lens:
        L = int(L)
        bits[at:at + L, :, 0:8] = 0
        bits[at:at + L, :, 8:16] = -32768
        if L > 1:
            bits[at + 1:at + L, :, 16] = -32768
        at += L
    return v


# ----------------------------------------------------------------------------- IsoExec scenarios

#: lengths around every boundary the recipe has: one key, the 128-key tile, the 8192-key segment (1 and 2 of them)
BOUNDARY_LENS = (1, 2, 5, 127, 128, 129, 1000, 4097, 8191, 8192, 8193, 16383, 16384, 16385)
SHORT_LENS = (1, 3, 127, 129, 300, 2000, 8200)
#: (id, Hq, Hkv, lens, softmax scale)
SCENARIOS = (
    ("h8x2_boundaries", 8, 2, BOUNDARY_LENS, D ** -0.5),
    ("h4x4", 4, 4, SHORT_LENS, D ** -0.5),
    ("h8x1", 8, 1, SHORT_LENS, D ** -0.5),
    ("h16x2", 16, 2, SHORT_LENS, D ** -0.5),
    ("h16x1", 16, 1, SHORT_LENS, D ** -0.5),
    ("h8x2_scale_0p05", 8, 2, SHORT_LENS, 0.05),
)
#: decode steps hashed per scenario: for each sequence, the query at these positions (clipped to the sequence)
DECODE_POSITIONS = (0, 126, 127, 128, 8190, 8191, 8192, 16383, 16384)


def decode_batch(lens):
    """``(sequence, position)`` pairs of a mixed decode step: one query per pair, over ``position + 1`` keys."""
    pairs = []
    for b, L in enumerate(lens):
        for p in sorted({min(p, L - 1) for p in DECODE_POSITIONS} | {L - 1}):
            pairs.append((b, p))
    return pairs


def run_scenarios(side, only=None) -> dict:
    """``{scenario id: hashes}`` through the two cores on ``side`` (an ``hetero_attn.binding.Side``)."""
    from isoexec.ops.attention.hetero_attn import cores

    out = {}
    for i, (sid, Hq, Hkv, lens, scale) in enumerate(SCENARIOS):
        if only and only not in sid:
            continue
        q, k, v, cu = packed(lens, Hq, Hkv, seed=9_000_011 * (i + 1))
        o, lse = cores.packed_fwd(side, q, k, v, cu, scale)
        rec = {"Hq": Hq, "Hkv": Hkv, "lens": list(lens), "softmax_scale": scale,
               "scale_log2_bits": f"{recipe.scale_log2_bits(scale):08x}",
               "packed_out": sha(o), "packed_lse": sha(lse)}
        # a mixed decode step over a paged cache: every (sequence, position) pair is its own engine sequence
        pairs = decode_batch(lens)
        starts = np.concatenate([[0], np.cumsum(lens)])
        kc, vc, table = paged(k, v, lens, page=16, seed=77 + i)
        rows = torch.tensor([int(starts[b]) + p for b, p in pairs], device=q.device)
        dq = q.index_select(0, rows)
        dout = torch.empty_like(dq)
        cores.paged_fwd(side, dq, kc, vc, torch.arange(len(pairs) + 1, dtype=torch.int32, device=q.device),
                        torch.tensor([p + 1 for _, p in pairs], dtype=torch.int32, device=q.device),
                        table.index_select(0, torch.tensor([b for b, _ in pairs], device=q.device)), scale, out=dout)
        rec["decode_pairs"] = len(pairs)
        rec["decode_out"] = sha(dout)
        rec["decode_equals_packed_rows"] = bool(torch.equal(dout.view(torch.int16), o.index_select(0, rows).view(torch.int16)))
        # the same step over whole-tile pages, which the kernels read in place (the engine's configuration)
        kc, vc, table = paged(k, v, lens, page=recipe.PAGE_MULTIPLE, seed=78 + i, garbage="hostile", stacked=True)
        din = torch.empty_like(dq)
        cores.paged_fwd(side, dq, kc, vc, torch.arange(len(pairs) + 1, dtype=torch.int32, device=q.device),
                        torch.tensor([p + 1 for _, p in pairs], dtype=torch.int32, device=q.device),
                        table.index_select(0, torch.tensor([b for b, _ in pairs], device=q.device)), scale, out=din)
        rec["decode_in_kernel_equals_packed_rows"] = bool(torch.equal(din.view(torch.int16), dout.view(torch.int16)))
        out[sid] = rec
        del q, k, v, o, lse, kc, vc
        torch.cuda.empty_cache()
    return out


def write_twin_bundle() -> dict:
    """Hash the scenarios on this Hopper device and write ``TWIN_BUNDLE``."""
    from isoexec.ops.attention.hetero_attn import binding

    side = binding.side("sm90")
    side.require_device()
    props = torch.cuda.get_device_properties(0)
    bundle = {
        "suite": "isoexec_hetero_attn_scenarios",
        "written_by": "gqa_sm90_100 (python -m isoexec.ops.attention.hetero_attn.corpus --write)",
        "env": {"gpu": props.name, "sm": f"{props.major}{props.minor}", "torch": torch.__version__,
                "torch_cuda": torch.version.cuda},
        "recipe": recipe.record(),
        "records": run_scenarios(side),
    }
    TWIN_BUNDLE.write_text(json.dumps(bundle, indent=0, sort_keys=True) + "\n")
    return bundle


def twin_bundle() -> dict | None:
    return json.loads(TWIN_BUNDLE.read_text()) if TWIN_BUNDLE.is_file() else None


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["--write"]:
        raise SystemExit("usage: python -m isoexec.ops.attention.hetero_attn.corpus --write   (on an sm90 device)")
    written = write_twin_bundle()
    print(f"wrote {TWIN_BUNDLE} ({len(written['records'])} records, recipe digest {written['recipe']['recipe_digest']})")
