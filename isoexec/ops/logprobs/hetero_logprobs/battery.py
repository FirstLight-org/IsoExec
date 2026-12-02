"""The log-softmax battery both sides run (``logprobs_sm90_100`` on Hopper, ``logprobs_sm100_90`` on Blackwell).

``reference``   kernels == the literal lane program / shard tree of the recipe (``reference.py``)
``invariance``  bitwise: repeats, batch size, row position, batch composition, views, bf16 == widened fp32,
                engine full rows == trainer sampled logprobs (grad and no-grad, with the entropy pass), the
                engine's temperature == the trainer's divide, vocabulary shards of TP 1 / 2 / 4 / 8 (trainer
                merge and the engine's vocab-parallel sampling head)
``scenarios``   output hashes of a fixed corpus at the 27B vocabulary, compared with (or written to) the bundle
"""

from __future__ import annotations

import torch

from isoexec.ops import _hetero_corpus as C
from isoexec.ops.logprobs import hetero_recipe as recipe
from isoexec.ops.logprobs.hetero_logprobs import ORACLE, reference as R
from isoexec.ops.logprobs.hetero_logprobs.binding import Side

V = recipe.VOCAB_27B
G = recipe.VOCAB_SHARDS
NINF = float("-inf")


def _logits(tag, rows, vocab=V, dtype=torch.bfloat16, scale=4.0):
    x = C.normal(f"lp|{tag}|{rows}|{vocab}", (rows, vocab), scale)
    return (x.to(torch.bfloat16) if dtype is torch.bfloat16 else x).cuda()


def _targets(tag, rows, vocab=V):
    return C.ints(f"lp|t|{tag}|{rows}|{vocab}", (rows,), 0, vocab).cuda()


def _masked(tag, rows, vocab=V, dtype=torch.bfloat16):
    """Rows with -inf structure: a whole shard masked, all but one column masked, a constrained-decoding mask."""
    x = _logits(tag, rows, vocab, dtype)
    x[1, : vocab // G] = NINF
    x[2] = NINF
    x[2, vocab - 3] = 1.5
    x[3, ::3] = NINF
    x[4, vocab // 2:] = NINF
    return x


def tp_sampled(side: Side, x: torch.Tensor, t: torch.Tensor, tp: int) -> torch.Tensor:
    """The trainer's TP path on one GPU: each rank's leaf states over its shard, the gathered states and the
    owner's raw target logit, then the row merge (what ``ops._sampled_forward`` does across ranks)."""
    ext, (rows, vocab) = side.ext(), x.shape
    width = vocab // tp
    ms, ss = [], []
    for r in range(tp):
        m = torch.empty(rows, G // tp, device="cuda", dtype=torch.float32)
        s = torch.empty_like(m)
        ext.leaf_states(x[:, r * width:(r + 1) * width].contiguous(), G // tp, m, s, None)
        ms.append(m)
        ss.append(s)
    raw = torch.full((rows,), -0.0, device="cuda", dtype=torch.float32)
    for r in range(tp):
        own = (t >= r * width) & (t < (r + 1) * width)
        val = x[:, r * width:(r + 1) * width].gather(1, (t - r * width).clamp(0, width - 1)[:, None]).squeeze(1).float()
        raw = raw + torch.where(own, val, torch.full_like(val, -0.0))
    rM, rL = (torch.empty(rows, device="cuda", dtype=torch.float32) for _ in range(2))
    lse, out = torch.empty(rows, device="cuda", dtype=torch.float64), torch.empty(rows, device="cuda", dtype=torch.float32)
    ext.merge_rows(torch.cat(ms, 1), torch.cat(ss, 1), rM, rL, lse, out, None, t.to(torch.int64), raw, vocab, None)
    return out


def shard_head(side: Side, x: torch.Tensor, world: int, temperature=None):
    """The engine's vocab-parallel sampling head on one GPU: per-shard pass, concatenated payloads, finish.
    Rows alternate greedy (request temperature 0) and sampled. Returns ``(token, logprob)``."""
    ext, (rows, vocab) = side.shard_ext(), x.shape
    width, ll = vocab // world, G // world
    req = torch.arange(rows, device="cuda", dtype=torch.int32)
    rtemp = torch.where(req % 2 == 0, 0.0, 0.8).to(torch.float32)
    seed = (req.to(torch.int64) * 7919 + 17)
    pos = torch.arange(rows, device="cuda", dtype=torch.int64) + 5
    parts = []
    for r in range(world):
        p = torch.empty(5 * rows * ll, device="cuda", dtype=torch.float32)
        ext.shard_pass(x[:, r * width:(r + 1) * width].contiguous(), ll, r * width, req, rtemp, seed, pos, p, temperature)
        parts.append(p)
    gathered, outs = torch.cat(parts), []
    for r in range(world):
        s = torch.empty(rows, device="cuda", dtype=torch.int64)
        lp = torch.empty(rows, device="cuda", dtype=torch.float32)
        c = torch.empty(rows, device="cuda", dtype=torch.int64)
        ext.shard_finish(gathered, world, ll, x[:, r * width:(r + 1) * width].contiguous(), s, lp, c, temperature, 0)
        outs.append((s, lp))
    return outs


def reference(side: Side) -> dict:
    O, t = side.ops, C.Tally("logprobs reference")
    with torch.no_grad():
        for vocab, rows in ((V, 33), (4096, 65), (151680, 9)):
            for dtype in (torch.bfloat16, torch.float32):
                for name, x in (("dense", _logits("ref", rows, vocab, dtype)), ("masked", _masked("refm", rows, vocab, dtype))):
                    t.eqv(O.full_logprobs(x), R.full_logprobs(x), f"full rows V={vocab} {dtype} {name}")
                    m, s = O.leaf_states(x)
                    rm, rs = R.shard_states(x)
                    t.eqv(m, rm, f"shard M V={vocab} {dtype} {name}")
                    t.eqv(s, rs, f"shard S V={vocab} {dtype} {name}")
        x = _logits("ref-temp", 17)
        for temp in (0.7, 1.0, 1.3):
            tt = torch.tensor([temp], device="cuda", dtype=torch.float32)
            t.eqv(O.full_logprobs(x, temperature=tt), R.full_logprobs(x, temp), f"full rows at temperature {temp}")
        # adversarial order: ascending rows rescale the online normalizer at every column
        xs = torch.sort(_logits("ref-sort", 5, V, torch.float32), -1).values.contiguous()
        t.eqv(O.full_logprobs(xs), R.full_logprobs(xs), "ascending rows")
        err = (O.full_logprobs(x).double() - torch.log_softmax(x.double(), -1)).abs().max().item()
        t.true(err < 1e-5, f"accuracy vs float64 log_softmax: {err:.2e}")
    return t.done(max_abs_err_vs_fp64=err)


def invariance(side: Side) -> dict:
    O, I, t = side.ops, side.integration, C.Tally("logprobs invariance")
    with torch.no_grad():
        big = _masked("inv", 513)
        tg = _targets("inv", 513)
        want = O.full_logprobs(big)
        t.eq(O.full_logprobs(big), want, "repeat full rows")
        t.eq(O.full_logprobs(big.float()), want, "bf16 logits == the same values widened to fp32")
        t.eq(I.full_logprobs(big), want, "the engine adapter's full rows")
        samp = O.sampled_logprobs(big, tg)
        t.eq(O.sampled_logprobs(big, tg), samp, "repeat sampled")
        # engine full row, gathered at the target == trainer sampled logprob
        t.eq(want.gather(1, tg[:, None]).squeeze(1), samp, "engine full rows [target] == trainer sampled")
        lp, ent = O.sampled_logprobs_entropy(big, tg)
        t.eq(lp, samp, "sampled with the entropy pass == sampled")
        t.true(bool(torch.isfinite(ent[5:]).all()), "entropy of dense rows is finite")
        for b in (1, 2, 3, 7, 64, 65, 128, 256, 257):          # decode batches and beyond
            for start in sorted({0, (513 - b) // 2, 513 - b}):
                sl = slice(start, start + b)
                t.eq(O.full_logprobs(big[sl]), want[sl], f"full rows batch {b} at {start}")
                t.eq(O.sampled_logprobs(big[sl], tg[sl]), samp[sl], f"sampled batch {b} at {start}")
        probe = big[7:8]
        for name, fill in (("-inf", NINF), ("nan", float("nan")), ("+inf", float("inf")), ("huge", 3e38), ("zeros", 0.0)):
            other = torch.full_like(big[:8], fill)
            mix = torch.cat([other[:5], probe, other[5:]])
            t.eq(O.full_logprobs(mix)[5:6], want[7:8], f"composition {name}")
        wide = torch.empty(9, 2 * V, dtype=torch.bfloat16, device="cuda").normal_()
        wide[:, ::2] = big[:9]
        t.eq(O.full_logprobs(wide[:, ::2]), want[:9], "column-strided view")
        t.eq(O.full_logprobs(big[:12].view(3, 4, V)).view(12, V), want[:12], "3-D rows")
        t.eq(O.full_logprobs(big[::5]), want[::5], "row-strided view")
        # temperature: the engine passes it to the kernel, the trainer divides first (ops/logprobs/temperature.py)
        from isoexec.ops.logprobs.temperature import temperature_divide

        for temp in (0.7, 1.3):
            eng = O.full_logprobs(big[:65], temperature=torch.tensor([temp], device="cuda"))
            trn = O.sampled_logprobs(temperature_divide(big[:65].float(), temp), tg[:65])
            t.eq(eng.gather(1, tg[:65, None]).squeeze(1), trn, f"engine temperature {temp} == trainer divide + sampled")
        # vocabulary shards: trainer TP 2 / 4 / 8 (leaf states per rank + merge) == world 1
        for vocab in (V, 151680):
            x = big[:129] if vocab == V else _masked("inv-v2", 129, vocab)
            tt = tg[:129] if vocab == V else _targets("inv-v2", 129, vocab)
            ref = O.sampled_logprobs(x, tt)
            for tp in (1, 2, 4, 8):
                t.eq(tp_sampled(side, x, tt, tp), ref, f"trainer TP{tp} shards V={vocab}")
                t.eq(tp_sampled(side, x.float(), tt, tp), ref, f"trainer TP{tp} shards V={vocab} fp32")
        # the engine's vocab-parallel sampling head (TP1 / TP2 / TP4): its logprob is the full row's at its token
        for temp in (None, torch.tensor([0.7], device="cuda")):
            rows = O.full_logprobs(big[:129], temperature=temp)
            tok1 = None
            for world in (1, 2, 4):
                outs = shard_head(side, big[:129], world, temp)
                tok, lp = outs[0]
                for other_tok, other_lp in outs[1:]:
                    t.eq(other_tok, tok, f"shard head world {world}: every rank derives the token")
                    t.eq(other_lp, lp, f"shard head world {world}: every rank derives the logprob")
                t.eq(lp, rows.gather(1, tok[:, None]).squeeze(1), f"shard head world {world} logprob == full row [token]"
                     + ("" if temp is None else " (temperature)"))
                tok1 = tok if tok1 is None else tok1
                t.eq(tok, tok1, f"shard head world {world} token == world 1")
    # trainer path with autograd == engine
    xg = big[:65].float().requires_grad_(True)
    out = O.sampled_logprobs(xg, tg[:65])
    t.eq(out.detach(), samp[:65], "trainer (grad) sampled == engine full rows [target]")
    out.sum().backward()
    g = xg.grad[5:]                                             # dense rows: grad = onehot - softmax, sums to 0
    t.true(bool(torch.isfinite(g).all()) and float(g.double().sum(-1).abs().max()) < 1e-3, "trainer backward: finite, rows sum to 0")
    i = I.sampled_logprobs(big[:65], tg[:65], vocab_start_index=0, vocab_end_index=V, group=None)
    t.eq(i, samp[:65], "the trainer adapter's sampled logprobs")
    return t.done()


def _cases():
    """(case id, logits on CPU, targets or None, temperature or None)."""
    out = []
    for rows in (1, 64, 256):                                    # engine decode batches, bf16 logits
        out.append((f"full|bf16|V={V}|rows={rows}", C.normal(f"sc|lp|{rows}", (rows, V), 4.0).to(torch.bfloat16), None, None))
    out.append((f"full|bf16|V={V}|rows=64|T=0.7", C.normal("sc|lp|64", (64, V), 4.0).to(torch.bfloat16), None, 0.7))
    out.append((f"full|bf16|V={V}|rows=33|masked", _masked("sc-m", 33).cpu(), None, None))
    out.append((f"full|fp32|V={V}|rows=64", C.normal("sc|lp32|64", (64, V), 4.0), None, None))
    for rows in (256, 1024):                                     # trainer packed streams, sampled tokens
        out.append((f"sampled|fp32|V={V}|rows={rows}", C.normal(f"sc|lps|{rows}", (rows, V), 4.0).to(torch.bfloat16).float(),
                    C.ints(f"sc|t|{rows}", (rows,), 0, V), None))
    out.append(("full|bf16|V=151680|rows=64", C.normal("sc|lp|151680", (64, 151680), 4.0).to(torch.bfloat16), None, None))
    return out


def run_scenarios(side: Side) -> dict:
    O, records = side.ops, {}
    with torch.no_grad():
        for case, x, tg, temp in _cases():
            xd = x.cuda()
            if tg is None:
                tt = None if temp is None else torch.tensor([temp], device="cuda", dtype=torch.float32)
                out, ins = O.full_logprobs(xd, temperature=tt), C.sha(x)
            else:
                out, ins = O.sampled_logprobs(xd, tg.cuda()), C.sha(x, tg)
                for tp in (2, 4):                                # the trainer's TP shards, same bits (asserted)
                    assert C.same(tp_sampled(side, xd, tg.cuda(), tp), out), (case, tp)
            records[case] = {"in": ins, "out": C.sha(out)}
            del xd, out
    return records


def recipe_record() -> dict:
    return {"recipe": recipe.RECIPE_ID, "version": recipe.VERSION, "digest": recipe.digest()}


def scenarios(side: Side) -> dict:
    t = C.Tally("logprobs scenarios")
    records = run_scenarios(side)
    n = C.compare_bundle(t, C.read_bundle(ORACLE), records, recipe_record())
    return t.done(records=len(records), twin_bundle_hashes_compared=n)


def write_bundle(side: Side) -> dict:
    records = run_scenarios(side)
    C.write_bundle(ORACLE, suite="isoexec_hetero_logprobs_scenarios", recipe=recipe_record(), records=records,
                   written_by=f"logprobs_sm90_100 on {side.arch} (isoexec.ops.logprobs.hetero_logprobs.battery.write_bundle)")
    return {"records": len(records), "path": str(ORACLE)}


__all__ = ["invariance", "recipe_record", "reference", "run_scenarios", "scenarios", "shard_head", "tp_sampled", "write_bundle"]
