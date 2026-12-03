"""The token draw's battery both sides run (recipe ``ops/logprobs/hetero_recipe_draw.py``; kernels: the log-softmax
recipe's vocab-parallel head, ``logprobs_sm90/csrc/shard_sample.cu``, built per side by ``binding.Side``).

``vs_vllm``    on THIS device, the head equals vLLM's gathered implementation at the recipe's pins: the Gumbel value of
               all 2^32 hash outputs against Triton's compile of vLLM's expression, vLLM's per-block winners, the
               (token, logprob, rank) of the head at TP 1, 2, 4 and 8 against ``gumbel_sample`` + the class's full rows
               + vLLM's ``_ranks_kernel`` (greedy, sampled and padding rows, scoring temperature 1 and 0.7), ties that
               straddle shards, all-NaN rows, and the head under CUDA graph capture
``head_chain`` hidden states -> the class's head GEMM (``logprobs.head``) on the vocabulary shards of TP 1, 2, 4 ->
               the head == the TP1 logits -> vLLM's gathered draw, at the 27B head (hidden 5120, vocabulary 248320),
               across batch sizes (needs ``ISOEXEC_OP_CLASS`` set: the GEMM is the class's ``mm``)
``scenarios``  hashes of a fixed corpus at the 27B vocabulary -- the head's (token, logprob, rank) with every TP world
               asserted equal first, the noise over all 2^32 hash outputs, and vLLM's gathered draw on rows the recipe
               makes no claim for (some columns NaN) with its all-NaN column, and the top-N alternative columns of
               ``logprobs=N`` on tied rows (``alternatives``) -- compared with the other device's bundle, or written
               to this device's.

Bundles (``oracle/``): ``b200_draw_bitwise.json`` written on a B200, ``h100_draw_isoexec.json`` written on an H100
(``write_bundle(side, path)``). Each side's test compares its records with the OTHER device's file.
"""

from __future__ import annotations

import hashlib

import torch

from isoexec.ops import _hetero_corpus as C
from isoexec.ops.logprobs import hetero_recipe as recipe
from isoexec.ops.logprobs import hetero_recipe_draw as draw
from isoexec.ops.logprobs.hetero_logprobs.binding import Side

V = recipe.VOCAB_27B
G = recipe.VOCAB_SHARDS
HIDDEN_27B = 5120
WORLDS = (1, 2, 4, 8)
NAN = float("nan")


# ----------------------------------------------------------------------------- the head on one GPU, any TP world
def head(side: Side, x: torch.Tensor, world: int, req, rtemp, seed, pos, nan_col: int, temperature=None):
    """``shard_sample`` at TP ``world`` on one GPU: each rank's pass over its contiguous shard, the payloads
    concatenated in rank order (the all-gather), each rank's finish (asserted to agree), the counts summed (the
    all-reduce). ``x`` is the full row ``[rows, V]`` or the list of rank shards. Returns (token, logprob, rank)."""
    ext = side.shard_ext()
    shards = list(x) if isinstance(x, (list, tuple)) else None
    rows = shards[0].shape[0] if shards else x.shape[0]
    if shards is None:
        width = x.shape[1] // world
        shards = [x[:, r * width:(r + 1) * width].contiguous() for r in range(world)]
    width, ll = shards[0].shape[1], G // world
    parts = []
    for r in range(world):
        p = torch.empty(5 * rows * ll, device="cuda", dtype=torch.float32)
        ext.shard_pass(shards[r], ll, r * width, req, rtemp, seed, pos, p, temperature)
        parts.append(p)
    gathered, outs = torch.cat(parts), []
    for r in range(world):
        s = torch.empty(rows, device="cuda", dtype=torch.int64)
        lp = torch.empty(rows, device="cuda", dtype=torch.float32)
        c = torch.empty(rows, device="cuda", dtype=torch.int64)
        ext.shard_finish(gathered, world, ll, shards[r], s, lp, c, temperature, int(nan_col))
        outs.append((s, lp, c))
    for s, lp, _ in outs[1:]:
        if not (C.same(s, outs[0][0]) and C.same(lp, outs[0][1])):
            raise AssertionError(f"head at world {world}: the ranks derived different tokens / logprobs")
    return outs[0][0], outs[0][1], sum(c for _, _, c in outs)


def gathered(side: Side, x: torch.Tensor, req, rtemp, seed, pos, temperature=None):
    """vLLM's gathered path on the fp32 row: ``gumbel_sample`` (fp32 noise, no temperature applied), the class's
    full row at the token, vLLM's ``_ranks_kernel``. Returns (token, logprob, rank)."""
    from vllm.v1.worker.gpu.sample import gumbel
    from vllm.v1.worker.gpu.sample import logprob as vlp

    xf = x.float()
    tok = gumbel.gumbel_sample(xf, req, rtemp, seed, pos, apply_temperature=False, is_drafting=False)
    lp = side.ops.full_logprobs(xf, temperature=temperature).gather(1, tok[:, None]).squeeze(1)
    ranks = torch.empty(x.shape[0], dtype=torch.int64, device="cuda")
    vlp._ranks_kernel[(x.shape[0],)](ranks, xf, xf.stride(0), tok, x.shape[1], BLOCK_SIZE=8192)
    return tok, lp, ranks


def alternatives(x: torch.Tensor, ks=(1, 5, 20, V)) -> list[torch.Tensor]:
    """The top-N alternative columns vLLM returns with ``logprobs=N`` (``compute_topk_scores``: ``torch.topk`` of the
    fp32 row), for each N in ``ks``; each row's columns are asserted the same when the row is ranked alone (batch
    composition). Among equal values the order and the membership at the N boundary are torch's, not the recipe's."""
    xf, out = x.float(), []
    for k in ks:
        ids = torch.topk(xf, k, dim=-1).indices
        for r in (0, x.shape[0] - 1):
            assert C.same(torch.topk(xf[r:r + 1], k, dim=-1).indices[0], ids[r]), ("alternatives vs batch", k, r)
        out.append(ids)
    return out


def nan_column(vocab: int = V) -> int:
    from isoexec.runtimes.vllm.vllm_patches import vllm_all_nan_column

    col = vllm_all_nan_column(vocab, torch.device("cuda", torch.cuda.current_device()))
    if col is None:
        raise AssertionError("vLLM's all-NaN token is not one in-range column on this device")
    return col


def requests(tag: str, rows: int, *, greedy: str = "alternate", pad_every: int = 0):
    """Portable request mapping: (req_of_row int32, request temperature fp32, seed int64, position int64)."""
    nreq = rows + 3
    perm = torch.argsort(C.ints(f"draw|perm|{tag}|{rows}", (nreq,), 0, 1 << 30), stable=True)[:rows].to(torch.int32)
    if pad_every:
        perm[::pad_every] = -1
    if greedy == "alternate":
        rtemp = (torch.arange(nreq) % 2).to(torch.float32)
    elif greedy == "all":
        rtemp = torch.zeros(nreq, dtype=torch.float32)
    else:
        rtemp = torch.ones(nreq, dtype=torch.float32)
    seed = C.ints(f"draw|seed|{tag}|{rows}", (nreq,), -(2 ** 63), 2 ** 63 - 1)
    pos = C.ints(f"draw|pos|{tag}|{rows}", (rows,), 0, 1 << 20)
    return perm, rtemp, seed, pos


def _cuda(*ts):
    return tuple(t.cuda() for t in ts)


def _logits(tag: str, rows: int, scale: float = 4.0) -> torch.Tensor:
    return C.normal(f"draw|x|{tag}|{rows}", (rows, V), scale).to(torch.bfloat16)


def _ties(tag: str, rows: int) -> torch.Tensor:
    """Coarse logits (whole numbers: many equal maxima) with the row maximum planted in several shards."""
    x = torch.round(C.normal(f"draw|x|{tag}|{rows}", (rows, V), 2.0)).clamp(-8, 7)
    cols = C.ints(f"draw|tiecols|{tag}|{rows}", (rows, 3), 0, V // G)
    for r in range(rows):
        for k, shard in enumerate((1, 4, 6)):
            x[r, shard * (V // G) + int(cols[r, k])] = 8.0
    return x.to(torch.bfloat16)


def _masked(tag: str, rows: int) -> torch.Tensor:
    x = _logits(tag, rows).float()
    x[1, : V // G] = float("-inf")
    x[2] = float("-inf")
    x[2, V - 3] = 1.5
    x[3, ::3] = float("-inf")
    x[4, V // 2:] = float("-inf")
    return x.to(torch.bfloat16)


# ----------------------------------------------------------------------------- same-device proof
_TRITON_NOISE = None


def _triton_noise():
    """Triton's compile of vLLM's Gumbel expression as a function of the raw uint32 hash (cached)."""
    global _TRITON_NOISE
    if _TRITON_NOISE is None:
        import triton
        import triton.language as tl
        from vllm.v1.worker.gpu.sample import gumbel

        log1p_neg_stable = gumbel._log1p_neg_stable

        @triton.jit
        def _noise(out_ptr, first, n, BLOCK: tl.constexpr):
            i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            random32 = (first + i).to(tl.uint32)
            hi16 = (random32 >> 16).to(tl.int32)
            lo16 = (random32 & 0xFFFF).to(tl.int32)
            u = hi16.to(tl.float32) * 1.52587890625e-05 + (lo16.to(tl.float32) + 0.5) * 2.3283064365386963e-10
            noise = -tl.log(-log1p_neg_stable(u))
            logits = tl.zeros([BLOCK], dtype=tl.float32)
            tl.store(out_ptr + i, logits + noise, mask=i < n)

        _TRITON_NOISE = _noise
    return _TRITON_NOISE


def noise_table(side: Side, *, against_triton: bool = False, chunk: int = 1 << 28) -> tuple[str, int]:
    """SHA-256 of the head's Gumbel value at x = 0 for every uint32 hash output, in order (fp32 bytes); with
    ``against_triton`` also the count of values that differ from Triton's compile of vLLM's expression."""
    ext, h, bad = side.shard_ext(), hashlib.sha256(), 0
    a = torch.empty(chunk, device="cuda", dtype=torch.float32)
    b = torch.empty_like(a) if against_triton else None
    for first in range(0, 1 << 32, chunk):
        ext.gumbel_range_probe(first, a)
        if against_triton:
            _triton_noise()[(chunk // 1024,)](b, first, chunk, BLOCK=1024)
            bad += int((a.view(torch.int32) != b.view(torch.int32)).sum())
        h.update(a.cpu().numpy().tobytes())
    return h.hexdigest(), bad


def vs_vllm(side: Side) -> dict:
    from vllm.v1.worker.gpu.sample import gumbel

    from isoexec.runtimes.vllm.vllm_patches import shard_sampler_version_refusal

    t = C.Tally("draw: head == vLLM's gathered draw on this device")
    t.true(shard_sampler_version_refusal() is None, "vLLM / Triton are the versions the draw recipe pins")
    nan_col = nan_column()
    table, bad = noise_table(side, against_triton=True)
    t.true(bad == 0, f"noise: {bad} of 2^32 hash outputs differ from Triton's compile of vLLM's expression")
    ext = side.shard_ext()
    with torch.no_grad():
        for trial in range(4):                       # vLLM's per-1024-column block winners
            x = _logits(f"winners{trial}", 32)
            req, rtemp, seed, pos = _cuda(*requests(f"winners{trial}", 32, greedy="none"))
            xf, rows = x.cuda().float(), 32
            nb = (V + 1023) // 1024
            la = torch.empty(rows, nb, dtype=torch.int64, device="cuda")
            lm = torch.empty(rows, nb, dtype=torch.float32, device="cuda")
            gumbel._gumbel_sample_kernel[(rows, nb)](
                la, la.stride(0), lm, lm.stride(0), None, 0, 0, None, None, 0, xf, xf.stride(0), req, seed, pos, rtemp,
                V, BLOCK_SIZE=1024, IS_DRAFTING=False, APPLY_TEMPERATURE=False, USE_FP64=False, PER_TOKEN_COL=False)
            r = req.long()
            mine = ext.gumbel_probe(xf.gather(1, la).reshape(-1), seed[r][:, None].expand(rows, nb).reshape(-1),
                                    pos[:, None].expand(rows, nb).reshape(-1), la.reshape(-1))
            t.eq(mine, lm.reshape(-1), f"block winners trial {trial}")
        cases = [("dense", _logits("vs", 48), {}), ("narrow", _logits("vs-n", 48, 0.05), {}),
                 ("wide-pad", _logits("vs-w", 48, 8.0), {"pad_every": 7}), ("ties", _ties("vs-t", 16), {}),
                 ("masked", _masked("vs-m", 9), {}), ("greedy", _logits("vs-g", 33), {"greedy": "all"})]
        for name, x, kw in cases:
            xd = x.cuda()
            req, rtemp, seed, pos = _cuda(*requests(f"vs|{name}", x.shape[0], **kw))
            for temperature in (None, torch.tensor([0.7], device="cuda")):
                ref = gathered(side, xd, req, rtemp, seed, pos, temperature)
                for world in WORLDS:
                    got = head(side, xd, world, req, rtemp, seed, pos, nan_col, temperature)
                    for what, a, b in zip(("token", "logprob", "rank"), got, ref):
                        t.eq(a, b, f"{name} TP{world} {what}" + ("" if temperature is None else " (T 0.7)"))
        # ties straddling shards at temperature 0: the lowest column; a constant row: column 0
        x = torch.zeros(8, V, dtype=torch.bfloat16, device="cuda")
        x[:, 70000] = 1.0
        x[:, 200000] = 1.0
        req, rtemp, seed, pos = _cuda(*requests("vs|straddle", 8, greedy="all"))
        for world in WORLDS:
            tok = head(side, x, world, req, rtemp, seed, pos, nan_col)[0]
            t.true(bool((tok == 70000).all()), f"tie across shards at TP{world}: lowest column")
            t.true(bool((head(side, torch.zeros_like(x), world, req, rtemp, seed, pos, nan_col)[0] == 0).all()),
                   f"constant row at TP{world}: column 0")
        t.eq(gathered(side, x, req, rtemp, seed, pos)[0], torch.full((8,), 70000, device="cuda"), "vLLM: lowest column")
        # rows NaN in every column, next to ordinary rows
        x = _logits("vs-nan", 8).cuda()
        x[1] = NAN
        x[6] = NAN
        req, rtemp, seed, pos = _cuda(*requests("vs|nan", 8))
        ref = gathered(side, x, req, rtemp, seed, pos)
        for world in WORLDS:
            for what, a, b in zip(("token", "logprob", "rank"), head(side, x, world, req, rtemp, seed, pos, nan_col), ref):
                t.eq(a, b, f"all-NaN rows TP{world} {what}")
        # the head under CUDA graph capture
        x = _logits("vs-graph", 16).cuda()
        req, rtemp, seed, pos = _cuda(*requests("vs|graph", 16))
        p = torch.empty(5 * 16 * G, device="cuda")
        s, c = torch.empty(16, device="cuda", dtype=torch.int64), torch.empty(16, device="cuda", dtype=torch.int64)
        lp = torch.empty(16, device="cuda")
        ext.shard_pass(x, G, 0, req, rtemp, seed, pos, p, None)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ext.shard_pass(x, G, 0, req, rtemp, seed, pos, p, None)
            ext.shard_finish(p, 1, G, x, s, lp, c, None, nan_col)
        graph.replay()
        for what, a, b in zip(("token", "logprob", "rank"), (s, lp, c), gathered(side, x, req, rtemp, seed, pos)):
            t.eq(a, b, f"graph replay {what}")
    return t.done(noise_table=table, nan_column=nan_col)


def head_chain(side: Side, rows_list=(1, 3, 64, 130, 256)) -> dict:
    """Hidden -> the bound ``logprobs.head`` (the class's mm) per vocabulary shard -> the head, at the 27B head."""
    from isoexec.ops import _op_class, _resolve

    t = C.Tally("draw: class head GEMM shards -> head == TP1 logits -> vLLM's draw")
    bound = _resolve.resolve("logprobs.head", site="draw_battery.head_chain")
    t.true(_op_class.requested() is not None and bound.owns.get("mm") is not None and _op_class.fell_back() == {},
           f"the head GEMM is the class's mm ({bound.owns})")
    nan_col = nan_column()
    w = C.normal("draw|head|w", (V, HIDDEN_27B), 0.02).to(torch.bfloat16).cuda()
    with torch.no_grad():
        for rows in rows_list:
            x = C.bf16(f"draw|head|x|{rows}", (rows, HIDDEN_27B), 1.0).cuda()
            req, rtemp, seed, pos = _cuda(*requests(f"chain|{rows}", rows))
            full = bound.fn(x, w)
            ref = gathered(side, full, req, rtemp, seed, pos)
            for tp in (1, 2, 4):
                width = V // tp
                local = [bound.fn(x, w[r * width:(r + 1) * width]) for r in range(tp)]
                t.eq(torch.cat(local, 1), full, f"rows {rows}: head GEMM vocabulary shards of TP{tp} == TP1")
                for what, a, b in zip(("token", "logprob", "rank"), head(side, local, tp, req, rtemp, seed, pos, nan_col), ref):
                    t.eq(a, b, f"rows {rows}: head over the TP{tp} shards == vLLM's draw on the TP1 row ({what})")
            if rows > 1:
                t.eq(bound.fn(x[:1].contiguous(), w), full[:1], f"rows {rows}: the first row alone")
    del w
    return t.done()


# ----------------------------------------------------------------------------- cross-device hashes
def _cases():
    """(case, logits CPU, request kwargs, scoring temperature)."""
    return [
        (f"head|V={V}|rows=1|greedy", _logits("sc-1", 1), {"greedy": "all"}, None),
        (f"head|V={V}|rows=64|mixed", _logits("sc-64", 64), {}, None),
        (f"head|V={V}|rows=64|mixed|T=0.7", _logits("sc-64", 64), {}, 0.7),
        (f"head|V={V}|rows=256|mixed|pad", _logits("sc-256", 256), {"pad_every": 9}, None),
        (f"head|V={V}|rows=48|ties", _ties("sc-ties", 48), {}, None),
        (f"head|V={V}|rows=33|masked", _masked("sc-m", 33), {}, None),
    ]


def _nan_rows() -> torch.Tensor:
    x = _logits("sc-nan", 8)
    x[1] = NAN
    x[6] = NAN
    return x


def _partial_nan_rows() -> torch.Tensor:
    x = _logits("sc-pnan", 16)
    x[:, 5::97] = NAN
    x[3, : V // 2] = NAN
    return x


def run_records(side: Side) -> dict:
    records = {}
    nan_col = nan_column()
    with torch.no_grad():
        for case, x, kw, temp in _cases():
            rq = requests(case, x.shape[0], **kw)
            xd, (req, rtemp, seed, pos) = x.cuda(), _cuda(*rq)
            tt = None if temp is None else torch.tensor([temp], device="cuda", dtype=torch.float32)
            out = head(side, xd, 1, req, rtemp, seed, pos, nan_col, tt)
            for world in WORLDS[1:]:                 # every TP world: the same bits (asserted, not recorded twice)
                assert all(C.same(a, b) for a, b in zip(head(side, xd, world, req, rtemp, seed, pos, nan_col, tt), out)), (case, world)
            records[case] = {"in": C.sha(x, *rq), "out": C.sha(*out)}
        x = _nan_rows()
        rq = requests("sc-nan", 8)
        out = head(side, x.cuda(), 1, *_cuda(*rq), nan_col)
        records[f"head|V={V}|rows=8|all-nan"] = {"in": C.sha(x, *rq), "out": C.sha(*out)}
        x = _partial_nan_rows()
        rq = requests("sc-pnan", 16)
        records[f"head|V={V}|rows=16|partial-nan"] = {"in": C.sha(x, *rq), "out": C.sha(*head(side, x.cuda(), 1, *_cuda(*rq), nan_col))}
        records[f"gathered|V={V}|rows=16|partial-nan"] = {"in": C.sha(x, *rq),
                                                          "out": C.sha(*gathered(side, x.cuda(), *_cuda(*rq)))}
        x = _ties("sc-ties", 48)
        records[f"alternatives|V={V}|rows=48|ties|k=1,5,20,V"] = {"in": C.sha(x), "out": C.sha(*alternatives(x.cuda()))}
    records[f"gathered|V={V}|all-nan column"] = {"in": C.sha(torch.tensor([V])), "out": C.sha(torch.tensor([nan_col]))}
    table, _ = noise_table(side)
    records["noise|x=0|every uint32 hash output"] = {"in": C.sha(torch.tensor([0, 1 << 32])), "out": table}
    return records


def recipe_record() -> dict:
    return {"recipe": draw.RECIPE_ID, "version": draw.VERSION, "digest": draw.digest()}


def scenarios(side: Side, bundle_path) -> dict:
    t = C.Tally(f"draw scenarios vs {bundle_path.name}")
    records = run_records(side)
    n = C.compare_bundle(t, C.read_bundle(bundle_path), records, recipe_record())
    return t.done(records=len(records), twin_bundle_hashes_compared=n)


def write_bundle(side: Side, path) -> dict:
    records = run_records(side)
    C.write_bundle(path, suite="isoexec_hetero_draw_scenarios", recipe=recipe_record(), records=records,
                   written_by=f"logprobs head on {side.arch} (isoexec.ops.logprobs.hetero_logprobs.draw_battery.write_bundle)")
    return {"records": len(records), "path": str(path)}


__all__ = ["alternatives", "gathered", "head", "head_chain", "nan_column", "noise_table", "recipe_record", "requests", "run_records",
           "scenarios", "vs_vllm", "write_bundle"]
