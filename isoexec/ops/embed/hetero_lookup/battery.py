"""The embedding-lookup battery, one code path for both devices: the bound op against ``weight[ids]`` on the
CPU as raw bits (NaN payloads included), invariance, and the scenario hashes of the twin bundle."""

from __future__ import annotations

import numpy as np
import torch

from isoexec.ops import _hetero_corpus as C
from isoexec.ops.embed import hetero_recipe as recipe
from isoexec.ops.embed.hetero_lookup import ORACLE

VOCAB, H = 248320, 5120


def _tables():
    """(tag, weight on CPU): the 27B vocabulary at a narrow width carrying EVERY bf16 bit pattern, and the 27B
    width at a small vocabulary."""
    wide = C.all_bf16().repeat(VOCAB * 64 // 65536 + 1)[: VOCAB * 64].view(VOCAB, 64).clone()
    wide = wide[torch.from_numpy(np.random.Generator(np.random.PCG64(7)).permutation(VOCAB))]
    return (("V=248320|W=64|all-bf16", wide), ("V=4096|W=5120", C.bf16("emb|w", (4096, H), 0.02)))


def _same_raw(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(C.bits(a.cpu()), C.bits(b.cpu())))


def reference(fn) -> dict:
    t = C.Tally("embed.lookup reference")
    with torch.no_grad():
        for tag, w in _tables():
            wd = w.cuda()
            for n in (1, 64, 257, 8192):
                ids = C.ints(f"emb|ids|{tag}|{n}", (n,), 0, w.shape[0])
                ids[0], ids[-1] = 0, w.shape[0] - 1
                t.true(_same_raw(fn(ids.cuda(), wd), w[ids]), f"{tag} n={n}: gather == weight[ids], raw bits")
            ids = C.ints(f"emb|ids2|{tag}", (7, 33), 0, w.shape[0])
            t.true(_same_raw(fn(ids.cuda(), wd), w[ids]), f"{tag}: 2-D ids")
    return t.done()


def invariance(fn) -> dict:
    t = C.Tally("embed.lookup invariance")
    with torch.no_grad():
        tag, w = _tables()[1]
        wd = w.cuda()
        ids = C.ints("emb|inv", (1024,), 0, w.shape[0]).cuda()
        want = fn(ids, wd)
        t.true(_same_raw(fn(ids, wd), want), "repeat")
        for b in (1, 2, 7, 64, 128, 256, 257):
            for start in sorted({0, (1024 - b) // 2, 1024 - b}):
                t.true(_same_raw(fn(ids[start:start + b], wd), want[start:start + b]), f"batch {b} at {start}")
        perm = torch.arange(1023, -1, -1, device="cuda")
        t.true(_same_raw(fn(ids[perm], wd), want[perm]), "row order")
    wg = wd.clone().requires_grad_(True)
    t.true(_same_raw(fn(ids[:65], wg).detach(), want[:65]), "trainer (autograd) == engine (no grad)")
    return t.done()


def run_scenarios(fn) -> dict:
    records = {}
    with torch.no_grad():
        for tag, w in _tables():
            for n in (64, 256, 8192):
                ids = C.ints(f"sc|emb|{tag}|{n}", (n,), 0, w.shape[0])
                records[f"lookup|{tag}|n={n}"] = {"in": C.sha_raw(ids, w), "out": C.sha_raw(fn(ids.cuda(), w.cuda()))}
    return records


def recipe_record() -> dict:
    return {"recipe": recipe.RECIPE_ID, "version": recipe.VERSION, "digest": recipe.digest()}


def scenarios(fn) -> dict:
    t = C.Tally("embed.lookup scenarios")
    records = run_scenarios(fn)
    n = C.compare_bundle(t, C.read_bundle(ORACLE), records, recipe_record())
    return t.done(records=len(records), twin_bundle_hashes_compared=n)


def write_bundle(fn) -> dict:
    records = run_scenarios(fn)
    C.write_bundle(ORACLE, suite="isoexec_hetero_embed_lookup_scenarios", recipe=recipe_record(), records=records,
                   written_by="embed.lookup under ISOEXEC_OP_CLASS=sm90_100 (isoexec.ops.embed.hetero_lookup.battery.write_bundle)")
    return {"records": len(records), "path": str(ORACLE)}


__all__ = ["invariance", "recipe_record", "reference", "run_scenarios", "scenarios", "write_bundle"]
