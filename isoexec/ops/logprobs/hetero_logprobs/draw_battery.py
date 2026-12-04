"""The token draw's battery both sides run (recipe ``ops/logprobs/hetero_recipe_draw.py``; kernels: the log-softmax
recipe's vocab-parallel head, ``logprobs_sm90/csrc/shard_sample.cu``, and the draw kernel, ``csrc/draw.cu``, built per
side by ``binding.Side``).

``vs_vllm``    on THIS device, the head equals vLLM's gathered implementation at the recipe's pins: the Gumbel value of
               all 2^32 hash outputs against Triton's compile of vLLM's expression, vLLM's per-block winners, the
               (token, logprob, rank) of the head at TP 1, 2, 4 and 8 against ``gumbel_sample`` + the class's full rows
               + vLLM's ``_ranks_kernel`` (greedy, sampled and padding rows, scoring temperature 1 and 0.7), ties that
               straddle shards, all-NaN rows, and the head under CUDA graph capture
``head_chain`` hidden states -> the class's head GEMM (``logprobs.head``) on the vocabulary shards of TP 1, 2, 4 ->
               the head == the TP1 logits -> vLLM's gathered draw, at the 27B head (hidden 5120, vocabulary 248320),
               across batch sizes (needs ``ISOEXEC_OP_CLASS`` set: the GEMM is the class's ``mm``)
``conformance`` the draw kernel's integer mass (every bf16 value at six temperatures and six maxima, a sweep of d over
               [-80, 0]) and its P = ceil(p * Z) (random and edge (p, Z)) == ``draw_reference`` (numpy, Python integers)
``topkp_vs_reference`` the draw kernel's token == the CPU reference on a corpus of peaked, flat, dense, tied, masked
               and special rows (NaN / inf / all -inf / huge) over a grid of (temperature, top-k, top-p), bf16 and fp32
               inputs; the same token for a row alone, in a reversed batch, next to padding; temperature 0 / 1 rows
               == the head at TP 1, 2, 4, 8 and vLLM's gathered draw; ties at the k and P boundaries across leaves
``topkp_vs_vllm`` measured, not asserted: how often vLLM 0.33's seeded path draws the class's token, and keeps its set
``scenarios``  hashes of a fixed corpus at the 27B vocabulary -- the head's (token, logprob, rank) with every TP world
               asserted equal first, the noise over all 2^32 hash outputs, and vLLM's gathered draw on rows the recipe
               makes no claim for (some columns NaN) with its all-NaN column, and the top-N alternative columns of
               ``logprobs=N`` on tied rows (``alternatives``), and the draw kernel's tokens on its corpus -- compared
               with the other device's bundle, or written to this device's.

Bundles (``oracle/``): ``b200_draw_bitwise.json`` written on a B200, ``h100_draw_isoexec.json`` written on an H100
(``write_bundle(side, path)``). Each side's test compares its records with the OTHER device's file.
"""

from __future__ import annotations

import hashlib

import numpy as np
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
        rtemp = torch.zeros(nreq, dtype=torch.float32, device="cpu")
    else:
        rtemp = torch.ones(nreq, dtype=torch.float32, device="cpu")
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


def noise_table(side: Side, *, against_triton: bool = False, chunk: int = 1 << 28,
                bounds: list | None = None) -> tuple[str, int]:
    """SHA-256 of the head's Gumbel value at x = 0 for every uint32 hash output, in order (fp32 bytes); with
    ``against_triton`` also the count of values that differ from Triton's compile of vLLM's expression. ``bounds``
    (a list) receives the smallest and the largest of the 2^32 values, then the largest of each 2^24 consecutive ones
    (a tensor), instead of the hash ("")."""
    ext, h, bad, top = side.shard_ext(), hashlib.sha256(), 0, []
    a = torch.empty(chunk, device="cuda", dtype=torch.float32)
    b = torch.empty_like(a) if against_triton else None
    lo, hi = float("inf"), -float("inf")
    for first in range(0, 1 << 32, chunk):
        ext.gumbel_range_probe(first, a)
        if against_triton:
            _triton_noise()[(chunk // 1024,)](b, first, chunk, BLOCK=1024)
            bad += int((a.view(torch.int32) != b.view(torch.int32)).sum())
        if bounds is not None:
            lo, hi = min(lo, float(a.min())), max(hi, float(a.max()))
            top.append(a.view(-1, 1 << 24).amax(1).cpu())
        else:
            h.update(a.cpu().numpy().tobytes())
    if bounds is not None:
        bounds[:] = [lo, hi, torch.cat(top)]
        return "", bad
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
        lowest = torch.full((8,), 70000, dtype=torch.int64, device="cuda")
        t.eq(gathered(side, x, req, rtemp, seed, pos)[0], lowest, "vLLM: lowest column")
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
        p = torch.empty(5 * 16 * G, dtype=torch.float32, device="cuda")
        s, c = torch.empty(16, device="cuda", dtype=torch.int64), torch.empty(16, device="cuda", dtype=torch.int64)
        lp = torch.empty(16, dtype=torch.float32, device="cuda")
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


# ----------------------------------------------------------------------------- the draw kernel (version 2)
#: (temperature, top_k, top_p) per request, cycled over a corpus's rows: off values, small and large k, p near 0
#: and 1, k and p together, t tiny (x / t overflows) and huge, greedy rows carrying k and p.
TOPKP_GRID = (
    (1.0, V, 1.0), (0.7, V, 1.0), (0.7, 50, 1.0), (0.7, V, 0.9), (0.7, 50, 0.9), (1.3, 1000, 0.5), (1.0, 1, 1.0),
    (1.0, 20, 0.95), (0.0, 50, 0.9), (0.6, V, 1e-7), (0.9, 7, 0.99999994), (1.0, V - 1, 0.95), (1e-3, 20, 0.8),
    (50.0, 100000, 0.97), (0.7, 200000, 0.999), (2.0, 5, 0.3), (0.0, V, 1.0), (1.0, 2, 1.0), (0.25, 64, 0.6),
    (1e-30, V, 0.9),
)


def topkp_requests(tag: str, rows: int, *, pad_every: int = 0, grid=TOPKP_GRID):
    """(req_of_row int32, temperature fp32, top_k int32, top_p fp32, seed int64, position int64), CPU; request i has
    the grid's entry i, rows map to a permutation of the requests (``pad_every``: every n-th row is padding, -1)."""
    nreq = rows + 2
    perm = torch.argsort(C.ints(f"topkp|perm|{tag}|{rows}", (nreq,), 0, 1 << 30), stable=True)[:rows].to(torch.int32)
    if pad_every:
        perm[::pad_every] = -1
    g = [grid[i % len(grid)] for i in range(nreq)]
    temp = torch.tensor([e[0] for e in g], dtype=torch.float32)
    top_k = torch.tensor([e[1] for e in g], dtype=torch.int32)
    top_p = torch.tensor([e[2] for e in g], dtype=torch.float32)
    seed = C.ints(f"topkp|seed|{tag}|{rows}", (nreq,), -(2 ** 63), 2 ** 63 - 1)
    pos = C.ints(f"topkp|pos|{tag}|{rows}", (rows,), 0, 1 << 20)
    return perm, temp, top_k, top_p, seed, pos


def _peaked(tag: str, rows: int) -> torch.Tensor:
    """A language model's shape: N(0, 3) with 64 boosted columns per row (a few dominate the mass)."""
    x = C.normal(f"topkp|x|{tag}|{rows}", (rows, V), 3.0)
    cols = C.ints(f"topkp|boost|{tag}|{rows}", (rows, 64), 0, V)
    boost = C.normal(f"topkp|bv|{tag}|{rows}", (rows, 64), 1.0).abs() * 6.0 + 6.0
    x.scatter_add_(1, cols, boost)
    return x.to(torch.bfloat16)


def _specials(tag: str, rows: int) -> torch.Tensor:
    """NaN columns, +-inf, rows of -inf with few finite columns, an all -inf row, an all-NaN row, huge values."""
    x = _logits(tag, rows).float()
    x[0, 5::97] = NAN
    x[1, : V // 2] = float("-inf")
    x[2] = float("-inf")
    x[2, [3, V - 3, 77777]] = torch.tensor([1.5, 1.5, -2.0])
    x[3] = float("-inf")
    x[4, [10, 200000]] = float("inf")
    x[5] = NAN
    x[6, ::5] = 3.0e38
    x[7, 1000:1100] = -0.0
    x[7, 1100:1200] = 0.0
    return x.to(torch.bfloat16)


def topkp_corpus():
    """(name, logits CPU bf16, request kwargs) of the draw kernel's corpus at the 27B vocabulary."""
    return [
        ("peaked", _peaked("pk", 60), {}),
        ("flat", _logits("flat", 40, 0.25), {}),
        ("dense", _logits("dense", 40, 4.0), {"pad_every": 7}),
        ("ties", _ties("ties-k", 40), {}),
        ("masked", _masked("masked-k", 20), {}),
        ("specials", _specials("sp", 20), {}),
    ]


def neg_noise(side: Side, seed: torch.Tensor, pos: torch.Tensor, req: torch.Tensor) -> np.ndarray:
    """-G(r) of every (row, column) (the head's Gumbel value at x = 0), fp32 [rows, V] on the CPU; padding rows 0."""
    ext, rows = side.shard_ext(), req.shape[0]
    out = np.zeros((rows, V), dtype=np.float32)
    zeros = torch.zeros(V, dtype=torch.float32, device="cuda")
    cols = torch.arange(V, device="cuda")
    for r in range(rows):
        q = int(req[r])
        if q >= 0:
            out[r] = ext.gumbel_probe(zeros, torch.full((V,), int(seed[q]), dtype=torch.int64, device="cuda"),
                                      torch.full((V,), int(pos[r]), dtype=torch.int64, device="cuda"), cols).cpu().numpy()
    return out


def reference_tokens(x: torch.Tensor, rq, noise: np.ndarray, nan_col: int) -> torch.Tensor:
    """``draw_reference`` for a batch (padding rows: temperature 0, k and p off, as the kernel reads them)."""
    from isoexec.ops.logprobs.hetero_logprobs import draw_reference as R

    req, temp, top_k, top_p, _, _ = rq
    xs = x.float().numpy()
    out = []
    for r in range(x.shape[0]):
        q = int(req[r])
        t, k, p = (float(temp[q]), int(top_k[q]), float(top_p[q])) if q >= 0 else (0.0, 0, 1.0)
        out.append(R.draw_row(xs[r], t, k, p, noise[r], nan_col))
    return torch.tensor(out, dtype=torch.int64)


def topkp(side: Side, x: torch.Tensor, rq, nan_col: int) -> torch.Tensor:
    req, temp, top_k, top_p, seed, pos = rq
    return side.topkp_draw(x, req, temp, top_k, top_p, seed, pos, nan_col)


def conformance(side: Side) -> dict:
    """The kernel's mass and P against ``draw_reference`` (numpy / Python integers): every bf16 value at several
    temperatures up to several maxima M (y <= M, the kernel's domain), a sweep of d over [-80, 0], P over random and
    edge (p, Z), and the noise bounds the kernel prunes by over all 2^32 hash outputs."""
    from isoexec.ops.logprobs.hetero_logprobs import draw_reference as R

    t = C.Tally("draw: mass and P == the CPU reference")
    ext = side.draw_ext()
    xs = C.all_bf16().float()
    xs = xs[~torch.isnan(xs)]
    for temp in (1.0, 0.7, 0.3, 1.7, 1e-3, 1e3):
        y = torch.from_numpy(R.processed(xs.numpy(), temp))
        finite = y[torch.isfinite(y)]
        for M in (float(finite.max()), 0.0, 1.0, 50.0, float("inf"), float(finite.min())):
            yl = y[~(y > M)]  # the kernel's domain: M is the row's largest y
            got = ext.mass_probe(yl.cuda(), torch.full_like(yl, M).cuda()).cpu()
            want = torch.from_numpy(R.mass(yl.numpy(), np.float32(M)).astype(np.int64))
            t.eq(got, want, f"mass: every bf16 value / {temp} up to M = {M} ({yl.numel()})")
    lo, hi = np.float32(-80.0).view(np.uint32), np.uint32(0x80000000)
    d = (np.arange(int(hi), int(lo) + 1, 61, dtype=np.int64).astype(np.uint32)).view(np.float32)
    for part in np.array_split(d, 8):
        y = torch.from_numpy(part.copy())
        got = ext.mass_probe(y.cuda(), torch.zeros_like(y).cuda()).cpu()
        t.eq(got, torch.from_numpy(R.mass(part, np.float32(0.0)).astype(np.int64)), f"mass: d sweep ({part.size})")
    from fractions import Fraction
    from math import ceil

    p = (C.ints("topkp|p", (20000,), 1, 1 << 24).double() / float(1 << 24)).float()
    p = torch.cat([p, torch.tensor([1e-45, 1e-38, 1e-7, 0.5, 0.9, 0.99999994, 2.0 ** -24, 0.75], dtype=torch.float32)])
    Z = torch.cat([C.ints("topkp|Z", (20000,), 1, 1 << 58),
                   torch.tensor([1, 2, 3, 1 << 40, (1 << 58) - 1, 248320 << 40, 7, 1 << 62], dtype=torch.int64)])
    got = ext.target_probe(p.cuda(), Z.cuda()).cpu()
    want = torch.tensor([ceil(Fraction(a) * b) for a, b in zip(p.tolist(), Z.tolist())], dtype=torch.int64)
    t.eq(got, want, f"P = ceil(p * Z), exact, over {p.numel()} (p, Z)")
    bounds: list = []
    noise_table(side, bounds=bounds)
    t.true(draw.NOISE_BOUNDS[0] <= bounds[0] and bounds[1] <= draw.NOISE_BOUNDS[1],
           f"every Gumbel term of the 2^32 hash outputs, [{bounds[0]!r}, {bounds[1]!r}], lies in the kernel's "
           f"pruning bounds {draw.NOISE_BOUNDS}")
    bucket = ext.bucket_probe(Z.cuda()).cpu()  # the kernel's bound per 2^24 hash outputs (r >> 24)
    over = int((bounds[2] > bucket).sum())
    t.true(bucket.numel() == bounds[2].numel() and over == 0,
           f"every Gumbel term lies under its hash bucket's bound ({bucket.numel()} buckets, {over} over)")
    return t.done(noise_range=bounds[:2], bucket_slack_min=float((bucket - bounds[2]).min()))


def topkp_vs_reference(side: Side) -> dict:
    """The draw kernel == the CPU reference on every corpus row (bf16 and fp32 inputs), and the same token for the row
    alone, in a reversed batch and next to padding rows (batch composition); rows of version 1 == the head."""
    t = C.Tally("draw: kernel == CPU reference; batch composition; version 1 rows == the head")
    nan_col = nan_column()
    with torch.no_grad():
        for name, x, kw in topkp_corpus():
            rq = topkp_requests(name, x.shape[0], **kw)
            rqd, xd = _cuda(*rq), x.cuda()
            noise = neg_noise(side, rq[4], rq[5], rq[0])
            want = reference_tokens(x, rq, noise, nan_col)
            got = topkp(side, xd, rqd, nan_col)
            t.eq(got.cpu(), want, f"{name}: bf16 rows == reference")
            t.eq(topkp(side, xd.float(), rqd, nan_col), got, f"{name}: fp32 rows of the same values == bf16 rows")
            rev = torch.arange(x.shape[0] - 1, -1, -1, device="cuda")
            req, temp, top_k, top_p, seed, pos = rqd
            t.eq(topkp(side, xd[rev], (req[rev].contiguous(), temp, top_k, top_p, seed, pos[rev].contiguous()), nan_col),
                 got[rev], f"{name}: reversed batch")
            for r in range(0, x.shape[0], max(1, x.shape[0] // 6)):
                one = topkp(side, xd[r:r + 1], (req[r:r + 1], temp, top_k, top_p, seed, pos[r:r + 1]), nan_col)
                t.eq(one, got[r:r + 1], f"{name}: row {r} alone")
        # version 1 rows: temperature 0 / 1, no k or p -> the head at every TP world, vLLM's gathered draw
        x = _logits("v1rows", 48)
        rq = requests("v1rows", 48, pad_every=11)
        req, rtemp, seed, pos = _cuda(*rq)
        ones = torch.full_like(rtemp, 1.0)
        vk = torch.full(rtemp.shape, V, dtype=torch.int32, device="cuda")
        tok = side.topkp_draw(x.cuda(), req, rtemp, vk, ones, seed, pos, nan_col)
        for world in WORLDS:
            t.eq(tok, head(side, x.cuda(), world, req, rtemp, seed, pos, nan_col)[0], f"version 1 rows == head TP{world}")
        t.eq(tok, gathered(side, x.cuda(), req, rtemp, seed, pos)[0], "version 1 rows == vLLM's gathered draw")
        # ties of the k-th and the P boundary straddling the kernel's slices (16 per row for a small batch, 8 for a
        # large one; groups of 4 tied 1.0s at every sixteenth of the row): lowest columns first, either slicing
        S = 16
        x = torch.zeros(4, V, dtype=torch.bfloat16, device="cpu")
        x[:, 1000:1010] = 2.0
        for g in range(S):
            x[:, g * (V // S) + 5: g * (V // S) + 9] = 1.0
        grid = ((0.7, 10 + 13, 1.0), (1.0, V, 0.6), (0.7, 12, 0.99), (1.0, 40, 1.0))
        rq = topkp_requests("straddle", 4, grid=grid)
        rq = (torch.arange(4, dtype=torch.int32), *rq[1:])
        rqd = _cuda(*rq)
        noise = neg_noise(side, rq[4], rq[5], rq[0])
        small = topkp(side, x.cuda(), rqd, nan_col)
        t.eq(small.cpu(), reference_tokens(x, rq, noise, nan_col),
             "ties straddling the slices at the k and P boundaries == reference (4 rows: 16 CTAs per row)")
        tiled = (rqd[0].repeat(16), *rqd[1:5], rqd[5].repeat(16))
        t.eq(topkp(side, x.cuda().repeat(16, 1), tiled, nan_col), small.repeat(16),
             "the same rows in a batch of 64 (8 CTAs per row) == 16 CTAs per row")
        from isoexec.ops.logprobs.hetero_logprobs import draw_reference as R
        kept = R.kept_set(x[0].float().numpy(), 0.7, 23, 1.0)
        W = V // S
        t.true(list(kept) == list(range(1000, 1010)) + [g * W + c for g in range(3) for c in (5, 6, 7, 8)] + [3 * W + 5],
               "reference: k = 23 keeps the 10 maxima, then the 13 lowest columns of the tied 1.0s (4 groups)")
    return t.done(nan_column=nan_col)


def topkp_vs_vllm(side: Side) -> dict:
    """Counts, on this device, how often the class's token is vLLM 0.33's seeded path's (Triton temperature,
    ``apply_top_k_top_p``, ``gumbel_sample``) on the peaked and flat corpora, and how often the kept sets agree at
    t = 1 (where y is x on both). Agreement is measured, not asserted: the recipe states where they differ."""
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
    from vllm.v1.worker.gpu.sample import gumbel

    from isoexec.ops.logprobs.hetero_logprobs import draw_reference as R

    nan_col = nan_column()
    out = {}
    with torch.no_grad():
        for name, x in (("peaked", _peaked("vv-pk", 64)), ("flat", _logits("vv-flat", 64, 0.25))):
            for t1 in (True, False):
                grid = tuple((1.0 if t1 else 0.7, k, p) for k, p in ((50, 1.0), (V, 0.9), (50, 0.9), (1000, 0.95)))
                rq = topkp_requests(f"vv|{name}|{t1}", x.shape[0], grid=grid)
                rqd = _cuda(*rq)
                req, temp, top_k, top_p, seed, pos = rqd
                xf = x.cuda().float()
                mine = topkp(side, x.cuda(), rqd, nan_col)
                y = xf.clone()
                if not t1:
                    gumbel.apply_temperature(y, req, temp)
                r = req.long()
                yk = apply_top_k_top_p(y, top_k[r], top_p[r])
                theirs = gumbel.gumbel_sample(yk, req, temp, seed, pos, apply_temperature=False, is_drafting=False)
                key = f"{name}|t={'1' if t1 else '0.7'}"
                out[f"{key}|tokens_equal"] = f"{int((mine == theirs).sum())}/{x.shape[0]}"
                if t1:
                    xs, kept_ok = x.float().numpy(), 0
                    fin = torch.isfinite(yk).cpu().numpy()
                    for i in range(x.shape[0]):
                        q = int(rq[0][i])
                        want = set(R.kept_set(xs[i], 1.0, int(rq[2][q]), float(rq[3][q])).tolist())
                        kept_ok += set(np.nonzero(fin[i])[0].tolist()) == want
                    out[f"{key}|kept_sets_equal"] = f"{kept_ok}/{x.shape[0]}"
    return out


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
        for name, x, kw in topkp_corpus():       # the draw kernel (temperature, top-k, top-p)
            rq = topkp_requests(name, x.shape[0], **kw)
            records[f"topkp|V={V}|{name}|rows={x.shape[0]}"] = {
                "in": C.sha(x, *rq), "out": C.sha(topkp(side, x.cuda(), _cuda(*rq), nan_col))}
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


__all__ = ["TOPKP_GRID", "alternatives", "conformance", "gathered", "head", "head_chain", "nan_column", "neg_noise",
           "noise_table", "recipe_record", "reference_tokens", "requests", "run_records", "scenarios", "topkp",
           "topkp_corpus", "topkp_requests", "topkp_vs_reference", "topkp_vs_vllm", "vs_vllm", "write_bundle"]
