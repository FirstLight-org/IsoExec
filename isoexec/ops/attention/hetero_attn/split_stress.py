"""The split leaf (decode/split.cuh, sm_100a) under stress schedules: a test build of the decode extension
(``-DHETERO_SPLIT_STRESS``, never the shipped one) holds chosen warp roles back by pseudo-random delays at every
tile and puts a watchdog on every mbarrier wait, so each ring of the split leaf runs to the bound its capacity is
argued for (split.cuh, SCfg) in many interleavings. A wrong capacity shows as a hang (the watchdog traps the grid)
or as a wrong value; each call is checked bitwise against the leaf (``set_split(-1)``, which never runs split.cuh).

Run in its own process (a trapped grid poisons the CUDA context): ``python -m
isoexec.ops.attention.hetero_attn.split_stress``; prints one JSON line and exits 1 on a mismatch, nonzero on a trap.
Blackwell only; ``gqa_sm100_90/tests/test_split_stress_gpu.py`` runs it with a timeout."""

from __future__ import annotations

import itertools
import json
import sys

import torch

from isoexec.ops import _hetero_build as hb
from isoexec.ops.attention import hetero_recipe as recipe
from isoexec.ops.attention.hetero_attn.binding import TREE_V2

D = 256
#: SPLIT_DELAY roles (split.cuh): 0 S warps, 1 E warps before mready, 2 E warps before xfree, 3 M warp, 4 K warp,
#: 5 PV warps at a batch's end, 6 R and V warps.
MODES = {
    "E": (1 << 1) | (1 << 2),  # the E warps held back: the M warp runs to its lead (mready, bias / alpha rings)
    "PV": 1 << 5,  # the consumers held back: the exchange and V rings fill
    "M": 1 << 3,  # the chain held back: every consumer of bias and alpha waits on it
    "KS": (1 << 0) | (1 << 4),  # the maxima's producers held back
    "RV": 1 << 6,  # batch readiness and V refills held back
    "all": 0x7F,
}
SEEDS = (1, 2, 3, 4)
CLUSTERS = (2, 4, 8, 16)
#: (Hq, Hkv, q_lens, k_lens): a long sequence (2.5 wraps of the largest max ring), two sequences with two row
#: blocks, a speculative-decode shape.
CASES = (
    (6, 1, [1], [10240]),
    (12, 2, [1, 3], [7000, 3100]),
    (24, 4, [2], [5000]),
)
PAGE = 896


def build():
    return hb.build("attn2_decode_stress", "sm100", TREE_V2, ("attention/decode/ext.cu",),
                    include_dirs=("attention/common", "attention/decode"), host_opt="-O2",
                    extra_cuda_flags=("-DHETERO_SPLIT_STRESS",))


def inputs(Hq, Hkv, q_lens, k_lens, gen):
    dev = "cuda"
    q = torch.randn((sum(q_lens), Hq, D), device=dev, dtype=torch.bfloat16, generator=gen)
    cu = torch.tensor([0] + list(itertools.accumulate(q_lens)), dtype=torch.int32, device=dev)
    nblk = [-(-L // PAGE) for L in k_lens]
    total = sum(nblk) + 2
    kv = torch.randn((total, 2, PAGE, Hkv, D), device=dev, dtype=torch.bfloat16, generator=gen)
    perm = torch.randperm(total, device=dev, generator=gen).to(torch.int32)
    table = torch.zeros((len(q_lens), max(nblk) + 1), dtype=torch.int32, device=dev)
    at = 0
    for b, n in enumerate(nblk):
        table[b, :n] = perm[at:at + n]
        at += n
    seqk = torch.tensor(k_lens, dtype=torch.int32, device=dev)
    return q, kv[:, 0], kv[:, 1], cu, seqk, table


def call(ext, q, k, v, cu, seqk, table, q_lens, k_lens):
    out = torch.full_like(q.view(torch.int16), 0x7FC1).view(torch.bfloat16)
    lse = torch.full((q.shape[0], q.shape[1]), float("nan"), dtype=torch.float32, device=q.device)
    ext.hetero_attn_fwd_varlen(q, k, v, out, lse, cu, seqk, table, True, recipe.scale_log2_bits(D ** -0.5), 0, 0,
                               max(q_lens), 10240)
    torch.cuda.synchronize()
    return out.view(torch.int16).clone(), lse.view(torch.int32).clone()


def main() -> int:
    ext = build()
    gen = torch.Generator(device="cuda").manual_seed(0)
    calls = failing = 0
    fails = []
    for Hq, Hkv, q_lens, k_lens in CASES:
        args = inputs(Hq, Hkv, q_lens, k_lens, gen)
        ext.set_split_stress(0, 0)
        ext.set_split(-1)
        ref = call(ext, *args, q_lens, k_lens)
        for c, (mode, mask), seed in itertools.product(CLUSTERS, MODES.items(), SEEDS):
            ext.set_split(c)
            ext.set_split_stress(mask, seed)
            got = call(ext, *args, q_lens, k_lens)
            calls += 1
            if not (torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])):
                failing += 1
                fails.append(dict(Hq=Hq, Hkv=Hkv, q_lens=q_lens, k_lens=k_lens, C=c, mode=mode, seed=seed))
        ext.set_split_stress(0, 0)
        ext.set_split(0)
    print(json.dumps({"calls": calls, "failing": failing, "fails": fails[:8]}), flush=True)
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
