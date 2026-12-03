"""The heterogeneous GQA attention's battery, written once and run by both sides' test files on their own device.

Each function takes a ``binding.Side`` and returns a dict of counts; every relation that fails is collected and
raised together at the end (``Failures``).

``oracle``      every record of the committed Blackwell bundle: the vendored dense kernels and the v2 kernels'
                variable-length entry (packed and paged), and -- for the records that are the recipe's own
                configuration -- the paged and packed cores
``invariance``  the bitwise relations the class claims on one device, around every tile / segment boundary
``in_kernel``   the v2 kernels' variable-length entry against the vendored reference, one sequence at a time:
                mixed lengths, paged caches with hostile garbage, signed-zero values, q_len </>/= k_len, SEG and
                exp-variant sweeps, batch composition
``capture``     CUDA-graph capture of the two cores, replayed over other lengths and block tables
``decode_skewed`` large decode steps with a few long sequences among many short ones (the engine's), head dim
                256, against the vendored reference: on sm_100a the hybrid launch's ownership and its switches
``scenarios``   IsoExec's variable-length scenarios; compared with the Hopper-written twin bundle when present
"""

from __future__ import annotations

import numpy as np
import torch

from isoexec.ops.attention import hetero_recipe as recipe
from isoexec.ops.attention.hetero_attn import cores, corpus
from isoexec.ops.attention.hetero_attn import plan as planner
from isoexec.ops.attention.hetero_attn.binding import DECODE_MAX_ROWS, Side

D = recipe.HEAD_DIM
VARIANTS = {"mufu": 0, "emu25": 1}


class Failures(AssertionError):
    pass


class _Skip(Exception):
    pass


class _Tally:
    def __init__(self, what: str):
        self.what, self.checks, self.bad = what, 0, []

    def eq(self, got, want, label: str) -> bool:
        self.checks += 1
        if isinstance(got, str) or isinstance(want, str):
            got = got if isinstance(got, str) else corpus.sha(got)
            want = want if isinstance(want, str) else corpus.sha(want)
            ok = got == want
        else:
            ok = got.dtype == want.dtype and got.shape == want.shape and torch.equal(_bits(got), _bits(want))
        if not ok:
            self.bad.append(label)
        return ok

    def done(self, **extra) -> dict:
        if self.bad:
            raise Failures(f"{self.what}: {len(self.bad)} of {self.checks} checks failed: {self.bad[:40]}")
        return {"what": self.what, "checks": self.checks, "failed": 0, **extra}


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _i32(values, device) -> torch.Tensor:
    return torch.tensor(list(values), dtype=torch.int32, device=device)


def _cu(lens, device) -> torch.Tensor:
    return _i32(np.concatenate([[0], np.cumsum(lens)]), device)


def paged_call(side: Side, q_rows, kc, vc, table, q_lens, k_lens, scale, impl="auto") -> torch.Tensor:
    """The engine's call shape: ``q_rows`` packed, sequence b = ``q_lens[b]`` queries over ``k_lens[b]`` keys."""
    out = torch.empty_like(q_rows)
    cores.paged_fwd(side, q_rows, kc, vc, _cu(q_lens, q_rows.device), _i32(k_lens, q_rows.device), table, scale,
                    out=out, impl=impl)
    return out


def varlen_impls(max_q: int, Hq: int, Hkv: int) -> list[str]:
    return ["reference", "arch", "auto"] + (["decode"] if max_q * (Hq // Hkv) <= DECODE_MAX_ROWS else [])


def dense_reference(side: Side, q, k, v, q_lens, k_lens, scale, **kw):
    """The rows everything must equal: every sequence ALONE through the literal mma.sync reference (``q`` packed
    over ``q_lens``, ``k``/``v`` packed over ``k_lens``; K/V past a sequence's keys are +0).
    -> ``(out [T, Hq, D], lse [T, Hq])``. A sequence without keys: +0 / -inf.

    Head dim 128: upstream's vendored reference on one dense rectangle (every ``Hq / Hkv``). Head dim 256 (recipe
    v2; upstream has no kernel there): the v2 tree's reference, which is the same literal code templated on
    (head dim, key tile) -- its head-dim-128 instantiation is compared with the vendored one by ``in_kernel``
    and by the B200 oracle, its head-dim-256 instantiation with float64 by ``accuracy``."""
    outs, lses, qa, ka = [], [], 0, 0
    Hq, D_ = q.shape[1], q.shape[2]
    one = torch.tensor([0, 0], dtype=torch.int32, device=q.device)
    for ql, kl in zip(q_lens, k_lens):
        ql, kl = int(ql), int(kl)
        if ql and kl and D_ == recipe.HEAD_DIM:
            o, lse = side.attention(q[qa:qa + ql][None], k[ka:ka + kl][None], v[ka:ka + kl][None], scale=scale,
                                    impl="reference", **kw)
            outs.append(o[0])
            lses.append(lse[0].t())
        elif ql and kl:
            cq, ck = one.clone(), one.clone()
            cq[1], ck[1] = ql, kl
            o, lse = side.varlen(q[qa:qa + ql].contiguous(), k[ka:ka + kl].contiguous(), v[ka:ka + kl].contiguous(),
                                 cq, ck, None, scale=scale, max_seqlen_q=ql, max_seqlen_k=kl, impl="reference", **kw)
            outs.append(o)
            lses.append(lse)
        elif ql:
            outs.append(torch.zeros((ql, Hq, D_), dtype=q.dtype, device=q.device))
            lses.append(torch.full((ql, Hq), float("-inf"), dtype=torch.float32, device=q.device))
        qa += ql
        ka += kl
    if not outs:
        return q[:0].clone(), torch.empty((0, Hq), dtype=torch.float32, device=q.device)
    return torch.cat(outs), torch.cat(lses).contiguous()


def varlen_packed(side: Side, q, k, v, q_lens, k_lens, scale, *, impl="auto", **kw):
    """The v2 entry, packed K/V: ``(out, lse)``."""
    dev = q.device
    return side.varlen(q, k, v, _cu(q_lens, dev), _cu(k_lens, dev), None, scale=scale,
                       max_seqlen_q=max(list(q_lens) + [0]), max_seqlen_k=max(list(k_lens) + [0]), impl=impl, **kw)


def varlen_paged(side: Side, q, kc, vc, table, q_lens, k_lens, scale, *, impl="auto", **kw):
    """The v2 entry, paged K/V (the page must hold whole key tiles): ``(out, lse)``."""
    dev = q.device
    return side.varlen(q, kc, vc, _cu(q_lens, dev), _i32(k_lens, dev), table, scale=scale,
                       max_seqlen_q=max(list(q_lens) + [0]), max_seqlen_k=max(list(k_lens) + [0]), impl=impl, **kw)


# ----------------------------------------------------------------------------- the Blackwell hash bundle


def oracle(side: Side, *, select=None, progress=None) -> dict:
    """Reproduce the committed B200 hashes on this device.

    Per record: the reference, the arch prefill kernel, the decode kernel (where it applies) and ``auto``, at the
    record's SEG, mask and exp variant. Records that are upstream's configuration (causal, variant ``mufu``, and
    SEG 8192 or no row past 8192 keys, where SEG 8192 and SEG infinity are the same program) also go through
    IsoExec's cores, bound to upstream's span (``recipe.bound_span(recipe.SEG_KEYS)``: the deployment's span is
    the schedule policy's, which no B200 has hashed yet): the paged core as a prefill of B sequences (shuffled 16-token pages), as a chunked prefill,
    as a decode step (the last query row of each sequence), and the packed core when Sq == Sk.
    """
    recs = corpus.oracle()
    t = _Tally("B200 oracle (attention)")
    n = via_paged = via_packed = via_varlen = 0
    cached = (None, None)
    for cid in sorted(recs, key=lambda c: (c.split("|")[0], c)):
        r = recs[cid]
        if select is not None and not select(cid, r):
            continue
        B, Sq, Sk, Hq, Hkv = r["shape"]
        if cached[0] != cid.split("|")[0]:
            cached = (None, None)
            torch.cuda.empty_cache()
            cached = (cid.split("|")[0], corpus.inputs(r))
        q, k, v, in_sha = cached[1]
        if not t.eq(in_sha, r["in_sha256"], f"{cid}:inputs"):
            continue
        n += 1
        kw = dict(scale=r["softmax_scale"], seg_keys=r["seg_keys"], causal=r["causal"], variant=VARIANTS[r["variant"]])
        t.eq(f"{recipe.scale_log2_bits(r['softmax_scale']):08x}", r["scale_log2_bits"], f"{cid}:scale_log2_bits")
        impls = ["reference", "arch", "auto"] + (["decode"] if Sq * (Hq // Hkv) <= DECODE_MAX_ROWS else [])
        ref = None
        for impl in impls:
            o, lse = side.attention(q, k, v, impl=impl, **kw)
            t.eq(o, r["out_o"], f"{cid}:{impl}:out")
            t.eq(lse, r["out_lse"], f"{cid}:{impl}:lse")
            ref = (o, lse) if impl == "reference" else ref
        # the v2 kernels' variable-length entry on the same record (B sequences of Sq queries over Sk keys, at the
        # record's mask, SEG and exp variant): packed K/V, and a paged cache of whole-tile pages read in place
        pq, pk, pv = q.reshape(B * Sq, Hq, D), k.reshape(B * Sk, Hkv, D), v.reshape(B * Sk, Hkv, D)
        want_o, want_l = ref[0].reshape(B * Sq, Hq, D), ref[1].permute(0, 2, 1).reshape(B * Sq, Hq)
        vkw = dict(seg_keys=r["seg_keys"], causal=r["causal"], variant=VARIANTS[r["variant"]])
        page = recipe.PAGE_MULTIPLE * (1 + n % 3)
        kc, vc, table = corpus.paged(pk, pv, [Sk] * B, page, seed=1000 + n, garbage="hostile", stacked=bool(n % 2))
        for impl in varlen_impls(Sq, Hq, Hkv):
            o, lse = varlen_packed(side, pq, pk, pv, [Sq] * B, [Sk] * B, r["softmax_scale"], impl=impl, **vkw)
            t.eq(o, want_o, f"{cid}:varlen_packed:{impl}:out")
            t.eq(lse, want_l, f"{cid}:varlen_packed:{impl}:lse")
            o, lse = varlen_paged(side, pq, kc, vc, table, [Sq] * B, [Sk] * B, r["softmax_scale"], impl=impl, **vkw)
            t.eq(o, want_o, f"{cid}:varlen_page{page}:{impl}:out")
            t.eq(lse, want_l, f"{cid}:varlen_page{page}:{impl}:lse")
            via_varlen += impl == "auto"
        del kc, vc, table
        recipe_config = (r["causal"] and r["variant"] == recipe.VARIANT and Sq <= Sk
                         and (r["seg_keys"] == recipe.SEG_KEYS or (r["seg_keys"] == 0 and Sk <= recipe.SEG_KEYS)))
        if recipe_config:
            span = recipe.bound_span(recipe.SEG_KEYS)
            span.__enter__()
            try:
                via_paged += 1
                o = ref[0]
                kc, vc, table = corpus.paged(k.reshape(B * Sk, Hkv, D), v.reshape(B * Sk, Hkv, D), [Sk] * B, 16, seed=n)
                got = paged_call(side, q.reshape(B * Sq, Hq, D), kc, vc, table, [Sq] * B, [Sk] * B, r["softmax_scale"])
                t.eq(got.view(B, Sq, Hq, D), o, f"{cid}:paged_core")
                t.eq(got.view(B, Sq, Hq, D), r["out_o"], f"{cid}:paged_core_hash")
                cut = Sq // 3                                           # chunked prefill: the last Sq - cut queries
                got = paged_call(side, q[:, cut:].reshape(-1, Hq, D), kc, vc, table, [Sq - cut] * B, [Sk] * B,
                                 r["softmax_scale"])
                t.eq(got.view(B, Sq - cut, Hq, D), o[:, cut:], f"{cid}:paged_core_chunked")
                got = paged_call(side, q[:, -1].contiguous(), kc, vc, table, [1] * B, [Sk] * B, r["softmax_scale"])
                t.eq(got, o[:, -1], f"{cid}:paged_core_decode")
                # the same three engine calls over whole-tile pages: the kernels read the cache in place
                kc, vc, table = corpus.paged(k.reshape(B * Sk, Hkv, D), v.reshape(B * Sk, Hkv, D), [Sk] * B,
                                             recipe.PAGE_MULTIPLE, seed=n, garbage="hostile", stacked=True)
                got = paged_call(side, q.reshape(B * Sq, Hq, D), kc, vc, table, [Sq] * B, [Sk] * B, r["softmax_scale"])
                t.eq(got.view(B, Sq, Hq, D), r["out_o"], f"{cid}:paged_core_in_kernel_hash")
                got = paged_call(side, q[:, cut:].reshape(-1, Hq, D), kc, vc, table, [Sq - cut] * B, [Sk] * B,
                                 r["softmax_scale"])
                t.eq(got.view(B, Sq - cut, Hq, D), o[:, cut:], f"{cid}:paged_core_in_kernel_chunked")
                got = paged_call(side, q[:, -1].contiguous(), kc, vc, table, [1] * B, [Sk] * B, r["softmax_scale"])
                t.eq(got, o[:, -1], f"{cid}:paged_core_in_kernel_decode")
                if Sq == Sk:
                    via_packed += 1
                    po, pl = cores.packed_fwd(side, q.reshape(B * Sq, Hq, D), k.reshape(B * Sk, Hkv, D),
                                              v.reshape(B * Sk, Hkv, D), _cu([Sq] * B, q.device), r["softmax_scale"])
                    t.eq(po.view(B, Sq, Hq, D), r["out_o"], f"{cid}:packed_core_hash")
                    t.eq(pl.view(B, Sq, Hq).permute(0, 2, 1), r["out_lse"], f"{cid}:packed_core_lse_hash")
                del kc, vc
            finally:
                span.__exit__(None, None, None)
        if progress is not None and n % 20 == 0:
            progress(f"  attention oracle: {n} records, {t.checks} checks, {len(t.bad)} failed")
    return t.done(records=n, records_in_bundle=len(recs), records_through_paged_core=via_paged,
                  records_through_packed_core=via_packed, records_through_varlen_entry=via_varlen)


# ----------------------------------------------------------------------------- invariance on one device


def _reference_rows(side: Side, q, k, v, lens, scale):
    """Every sequence alone through the mma.sync reference kernel: the rows everything else must equal."""
    outs, lses, at = [], [], 0
    for L in lens:
        o, lse = side.attention(q[at:at + L][None], k[at:at + L][None], v[at:at + L][None], scale=scale, impl="reference")
        outs.append(o[0])
        lses.append(lse[0].t())
        at += L
    return torch.cat(outs), torch.cat(lses)


#: (Hq, Hkv, lens[, head dim = 128]); 8 kv heads: head-shard TP 2, 4 and 8
INVARIANCE_GEOMETRIES = ((8, 2, corpus.BOUNDARY_LENS), (4, 4, corpus.SHORT_LENS), (16, 2, corpus.SHORT_LENS),
                         (8, 1, corpus.SHORT_LENS), (16, 8, corpus.SHORT_LENS))
#: Qwen3.8-27B: 24 x 4 heads of 256 (ratio 6); the engine's TP2 rank holds 12 x 2, the trainer's TP4 rank 6 x 1.
#: Head-shard TP 2 and 4 of the first geometry ARE the other two.
INVARIANCE_GEOMETRIES_27B = ((24, 4, corpus.SHORT_LENS_64, 256), (12, 2, corpus.SHORT_LENS_64, 256),
                             (6, 1, corpus.BOUNDARY_LENS + (63, 64, 65), 256))
#: ratios that are not powers of two at head dim 128, and head dim 256 at power-of-two ratios
#: lengths one below / at / one past the segment boundaries of every policy span: run under each ``bound_span``
INVARIANCE_GEOMETRIES_SPANS = ((8, 2, corpus.POLICY_LENS), (12, 2, corpus.POLICY_LENS, 256))
INVARIANCE_GEOMETRIES_V2 = ((12, 2, corpus.SHORT_LENS), (6, 2, corpus.SHORT_LENS), (8, 8, corpus.SHORT_LENS_64, 256),
                            (16, 4, corpus.SHORT_LENS_64, 256), (8, 1, corpus.SHORT_LENS_64, 256))


def invariance(side: Side, *, geometries=INVARIANCE_GEOMETRIES, progress=None, seed0: int = 0) -> dict:
    t = _Tally("invariance (attention)")
    head_tp: list[str] = []
    for gi, (Hq, Hkv, lens, *rest) in enumerate(geometries):
        dim = rest[0] if rest else D
        scale = dim ** -0.5
        tile = recipe.KEY_TILES[dim]
        span = recipe.segment_span(dim)                                      # the bound SEG (policy, or a test binding)
        rectangles = recipe.rectangle_refuse_reason(dim, Hq, Hkv) is None    # the vendored dense kernels' geometry
        tag = f"h{Hq}x{Hkv}" + ("" if dim == D else f"d{dim}")
        lens = list(lens)
        B = len(lens)
        q, k, v, cu = corpus.packed(lens, Hq, Hkv, seed=5_000_001 * (gi + 1) + seed0, D=dim)
        dev = q.device
        starts = np.concatenate([[0], np.cumsum(lens)])
        ref, ref_lse = dense_reference(side, q, k, v, lens, lens, scale)

        def seq(b):
            return slice(int(starts[b]), int(starts[b + 1]))

        # --- trainer path: one packed call; repeat runs
        out, lse = cores.packed_fwd(side, q, k, v, cu, scale)
        t.eq(out, ref, f"{tag}:trainer_rows_vs_reference")
        t.eq(lse, ref_lse, f"{tag}:trainer_lse_vs_reference")
        for i in range(2):
            t.eq(cores.packed_fwd(side, q, k, v, cu, scale)[0], ref, f"{tag}:repeat{i}")
        # --- batch size / row position / batch composition (trainer): alone, reversed, random subsets
        for b in range(B):
            o1 = cores.packed_fwd(side, q[seq(b)], k[seq(b)], v[seq(b)], _cu([lens[b]], dev), scale)[0]
            t.eq(o1, ref[seq(b)], f"{tag}:sequence{b}_alone(L={lens[b]})")
        rng = np.random.default_rng(gi)
        for trial in range(4):
            order = list(rng.permutation(B)) if trial else list(range(B))[::-1]
            order = order[: max(2, B - trial * 2)]
            idx = torch.cat([torch.arange(starts[b], starts[b + 1]) for b in order]).to(dev)
            o2 = cores.packed_fwd(side, q[idx], k[idx], v[idx], _cu([lens[b] for b in order], dev), scale)[0]
            t.eq(o2, ref[idx], f"{tag}:composition_trial{trial}")
        # --- which kernel serves a rectangle; how the planner groups sequences
        for impl in ("arch", "reference"):
            t.eq(cores.packed_fwd(side, q, k, v, cu, scale, impl=impl)[0], ref, f"{tag}:trainer_impl_{impl}")
        # the rectangle path (what a cache with a page that is not a tile multiple runs), and its planner's knobs
        saved = (planner.CALL_COST, cores.MAX_DENSE_BYTES, cores.IN_KERNEL)
        try:
            if not rectangles:
                raise _Skip
            cores.IN_KERNEL = False
            t.eq(cores.packed_fwd(side, q, k, v, cu, scale)[0], ref, f"{tag}:rectangles")
            for impl in ("arch", "reference"):
                t.eq(cores.packed_fwd(side, q, k, v, cu, scale, impl=impl)[0], ref, f"{tag}:rectangles_impl_{impl}")
            for name, call_cost, dense in (("every_sequence_alone", 0, saved[1]), ("merge_everything", 1 << 62, 1 << 62),
                                           ("small_staging", saved[0], 1 << 22)):
                planner.CALL_COST, cores.MAX_DENSE_BYTES = call_cost, dense
                t.eq(cores.packed_fwd(side, q, k, v, cu, scale)[0], ref, f"{tag}:plan_{name}")
        except _Skip:
            pass
        finally:
            planner.CALL_COST, cores.MAX_DENSE_BYTES, cores.IN_KERNEL = saved

        # --- engine path over a paged cache: prefill == chunked prefill == prefix-cache continuation == decode
        # pages 16 and 20 are not tile multiples: the rectangle path gathers them (head dim 128, packed ratios)
        for page in ((16, 128, 20, 384) if rectangles else (128, 384, 256)):
            kc, vc, table = corpus.paged(k, v, lens, page, seed=gi * 10 + page, stacked=page == 256,
                                         garbage="hostile" if page == 256 else "normal")
            tp = f"{tag}:page{page}"
            t.eq(paged_call(side, q, kc, vc, table, lens, lens, scale), ref, f"{tp}:prefill")
            # chunked prefill / prefix-cache continuation: the first `cut` tokens are already cached
            for name, cut_of in (("third", lambda L: L // 3), ("all_but_last", lambda L: L - 1),
                                 ("after_first", lambda L: min(1, L - 1)), ("seg_minus_1", lambda L: min(L - 1, span - 1)),
                                 ("seg", lambda L: min(L - 1, span)), ("seg_plus_1", lambda L: min(L - 1, span + 1)),
                                 ("tile", lambda L: min(L - 1, tile)), ("page_multiple", lambda L: (L - 1) // page * page)):
                cuts = [cut_of(L) for L in lens]
                idx = torch.cat([torch.arange(starts[b] + cuts[b], starts[b + 1]) for b in range(B)]).to(dev)
                got = paged_call(side, q[idx], kc, vc, table, [L - c for L, c in zip(lens, cuts)], lens, scale)
                t.eq(got, ref[idx], f"{tp}:continuation_{name}")
            # a mixed step: some sequences prefill whole, some continue, some decode one token
            mixed = [(L if b % 3 == 0 else (L - L // 2 if b % 3 == 1 else 1)) for b, L in enumerate(lens)]
            idx = torch.cat([torch.arange(starts[b + 1] - mixed[b], starts[b + 1]) for b in range(B)]).to(dev)
            t.eq(paged_call(side, q[idx], kc, vc, table, mixed, lens, scale), ref[idx], f"{tp}:mixed_step")
            # decode: one query per (sequence, position), every position next to a tile / segment boundary
            pairs = corpus.decode_batch(lens, corpus.DECODE_POSITIONS if dim == D else corpus.DECODE_POSITIONS_64)
            rows = torch.tensor([int(starts[b]) + p for b, p in pairs], device=dev)
            seq_of = torch.tensor([b for b, _ in pairs], device=dev)
            klens = [p + 1 for _, p in pairs]
            dq = q.index_select(0, rows)
            want = ref.index_select(0, rows)
            dtable = table.index_select(0, seq_of)
            t.eq(paged_call(side, dq, kc, vc, dtable, [1] * len(pairs), klens, scale), want, f"{tp}:decode_step")
            if page in (16, 128):
                # decode batch size / position / composition: reversed, halves, each alone
                rev = torch.arange(len(pairs) - 1, -1, -1, device=dev)
                got = paged_call(side, dq[rev], kc, vc, dtable[rev], [1] * len(pairs), klens[::-1], scale)
                t.eq(got, want[rev], f"{tp}:decode_reversed")
                half = len(pairs) // 2
                got = paged_call(side, dq[:half], kc, vc, dtable[:half], [1] * half, klens[:half], scale)
                t.eq(got, want[:half], f"{tp}:decode_first_half")
                for j in range(0, len(pairs), max(1, len(pairs) // 12)):
                    got = paged_call(side, dq[j:j + 1], kc, vc, dtable[j:j + 1], [1], klens[j:j + 1], scale)
                    t.eq(got, want[j:j + 1], f"{tp}:decode_pair{j}_alone")
                for impl in ("arch", "reference"):
                    got = paged_call(side, dq, kc, vc, dtable, [1] * len(pairs), klens, scale, impl=impl)
                    t.eq(got, want, f"{tp}:decode_impl_{impl}")
                saved = planner.CALL_COST
                try:
                    planner.CALL_COST = 0   # one query row per rectangle, so the decode kernel's row limit holds
                    got = paged_call(side, dq, kc, vc, dtable, [1] * len(pairs), klens, scale, impl="decode")
                    t.eq(got, want, f"{tp}:decode_impl_decode")
                    for name, call_cost in (("every_sequence_alone", 0), ("merge_everything", 1 << 62)):
                        planner.CALL_COST = call_cost
                        got = paged_call(side, dq, kc, vc, dtable, [1] * len(pairs), klens, scale)
                        t.eq(got, want, f"{tp}:decode_plan_{name}")
                finally:
                    planner.CALL_COST = saved
                # a uniform decode batch (every sequence at the same length): the no-staging path
                Lmin = min(L for L in lens if L >= 300) if any(L >= 300 for L in lens) else max(lens)
                same = [b for b, L in enumerate(lens) if L >= Lmin]
                urows = torch.tensor([int(starts[b]) + Lmin - 1 for b in same], device=dev)
                got = paged_call(side, q.index_select(0, urows), kc, vc, table.index_select(0, torch.tensor(same, device=dev)),
                                 [1] * len(same), [Lmin] * len(same), scale)
                t.eq(got, ref.index_select(0, urows), f"{tp}:decode_uniform_batch")
            del kc, vc
        # --- head shards (TP 2/4/8 splits the heads; every head group is its own work item)
        for tp_deg in (2, 4, 8):
            if Hkv % tp_deg:
                continue
            hq, hk = Hq // tp_deg, Hkv // tp_deg
            parts = [cores.packed_fwd(side, q[:, r * hq:(r + 1) * hq].contiguous(), k[:, r * hk:(r + 1) * hk].contiguous(),
                                      v[:, r * hk:(r + 1) * hk].contiguous(), cu, scale)[0] for r in range(tp_deg)]
            t.eq(torch.cat(parts, dim=1), ref, f"{tag}:head_tp{tp_deg}")
        head_tp += [f"{tag}:tp{d}" for d in (2, 4, 8) if Hkv % d == 0]
        if progress is not None:
            progress(f"  attention invariance {tag}: {t.checks} checks so far, {len(t.bad)} failed")
        del q, k, v, ref, ref_lse, out, lse
        torch.cuda.empty_cache()
    return t.done(geometries=len(geometries), head_shard_tp_cases=head_tp)


# ----------------------------------------------------------------------------- the variable-length entry

#: key counts around one key, the key tile (128; 64 at head dim 256), the 128-row query block and the 8192-key segment
VARLEN_LENS = (1, 2, 127, 128, 129, 255, 257, 1000, 8191, 8192, 8193, 16385)
VARLEN_SHORT = (1, 2, 63, 64, 65, 127, 128, 129, 255, 257, 385, 1000, 1025, 2100)
#: (Hq, Hkv, key counts, SEG / exp-variant sweep?[, head dim = 128])
VARLEN_GEOMETRIES = ((8, 2, VARLEN_LENS, False), (8, 2, VARLEN_SHORT, True), (4, 4, VARLEN_SHORT, False),
                     (16, 1, VARLEN_SHORT, False), (16, 8, VARLEN_SHORT, False))
#: recipe v2 at head dim 128: Hq / Hkv = 6 and 3 (the oracle is still upstream's vendored reference)
VARLEN_GEOMETRIES_RATIOS = ((12, 2, VARLEN_LENS, False), (12, 2, VARLEN_SHORT, True), (6, 1, VARLEN_SHORT, False),
                            (6, 2, VARLEN_SHORT, False), (24, 4, VARLEN_SHORT, False))
#: recipe v2 at head dim 256 (key tile 64): ratios 1 / 2 / 4 / 6 / 8 and the 27B geometries
VARLEN_GEOMETRIES_D256 = ((8, 2, VARLEN_LENS, False, 256), (8, 2, VARLEN_SHORT, True, 256), (4, 4, VARLEN_SHORT, False, 256),
                          (8, 1, VARLEN_SHORT, False, 256), (4, 2, VARLEN_SHORT, False, 256))
VARLEN_GEOMETRIES_27B = ((24, 4, VARLEN_SHORT, False, 256), (12, 2, VARLEN_LENS, False, 256), (12, 2, VARLEN_SHORT, True, 256),
                         (6, 1, VARLEN_LENS, False, 256), (6, 1, VARLEN_SHORT, True, 256))


def _cases(k_lens, sweep: bool, tile: int = 128):
    """``(name, q_lens, kwargs)``: how many queries each sequence brings (right-aligned to its keys) and at which
    mask / SEG / exp variant. Sq > Sk rows have a clamped (possibly empty) border."""
    n = len(k_lens)
    base = [
        ("prefill", list(k_lens), {}),
        ("chunk", [L - L // 3 for L in k_lens], {}),
        ("decode", [1] * n, {}),
        ("mixed_step", [(L, L - L // 2, 1, 0)[b % 4] for b, L in enumerate(k_lens)], {}),
        ("more_queries_than_keys", [L + 3 if L <= 300 else 2 for L in k_lens], {}),
        ("non_causal", [min(L, 130) + (b % 2) for b, L in enumerate(k_lens)], {"causal": False}),
        ("variant_b", [min(L, 200) for L in k_lens], {"variant": 1}),
    ]
    if sweep:
        for seg in (0, tile, 3 * tile, 1024):
            for var in (0, 1):
                base.append((f"seg{seg}_v{var}_prefill", list(k_lens), {"seg_keys": seg, "variant": var}))
                base.append((f"seg{seg}_v{var}_decode", [1] * n, {"seg_keys": seg, "variant": var}))
            base.append((f"seg{seg}_non_causal", [min(L, 70) for L in k_lens], {"seg_keys": seg, "causal": False}))
            base.append((f"seg{seg}_more_queries", [L + 2 if L <= 300 else 3 for L in k_lens], {"seg_keys": seg}))
    return base


def in_kernel(side: Side, *, geometries=VARLEN_GEOMETRIES, progress=None) -> dict:
    """The v2 kernels' variable-length entry == the literal reference on every sequence alone (``dense_reference``),
    bitwise, ``out`` and ``lse``: every kernel (reference, arch prefill, decode where its row limit allows, auto),
    K/V packed and paged (whole-tile pages of 128 / 256 / 384 keys, shuffled blocks, hostile garbage in the tails
    and unused blocks, -1 in unused table entries, K and V as strided halves of one allocation), values with
    signed-zero feature columns, extreme logits (keys ramped per tile; wide-exponent and outlier inputs), a
    sequence without keys, a sequence without queries, and batch order / composition."""
    t = _Tally("in-kernel variable lengths (attention)")
    calls = 0
    for gi, (Hq, Hkv, k_lens, sweep, *rest) in enumerate(geometries):
        dim = rest[0] if rest else D
        scale = dim ** -0.5
        tile = recipe.KEY_TILES[dim]
        tag = f"h{Hq}x{Hkv}{'s' if sweep else ''}" + ("" if dim == D else f"d{dim}")
        k_lens = list(k_lens)
        n = len(k_lens)
        _, k, v, _ = corpus.packed(k_lens, Hq, Hkv, seed=7_000_003 * (gi + 1), D=dim)
        v = corpus.signed_zero_values(v, k_lens)
        dev = k.device
        caches = {page: corpus.paged(k, v, k_lens, page, seed=gi * 100 + page, garbage="hostile", stacked=page != 128)
                  for page in (128, 256, 384)}
        # extreme logits: the same sequences with keys ramped per tile, and wide-exponent / outlier operands
        for kind in ("ramp", "wide", "outlier", "zeros_neg"):
            if sweep:
                break
            short = [L for L in k_lens if L <= 2100] or k_lens[:4]
            xq, xk, xv, _ = corpus.packed(short, Hq, Hkv, seed=7_300_003 * (gi + 1), kind="normal" if kind == "ramp" else kind,
                                          D=dim)
            if kind == "ramp":
                xk = corpus.ramp_keys(xk, short, tile)
            xc = corpus.paged(xk, xv, short, 128, seed=gi + 5, garbage="hostile", stacked=True)
            for name, q_lens in (("prefill", short), ("decode", [1] * len(short))):
                T = int(sum(q_lens))
                want_o, want_l = dense_reference(side, xq[:T], xk, xv, q_lens, short, scale)
                for impl in varlen_impls(max(q_lens), Hq, Hkv):
                    for mode in ("packed", 128):
                        o, lse = (varlen_packed(side, xq[:T], xk, xv, q_lens, short, scale, impl=impl) if mode == "packed"
                                  else varlen_paged(side, xq[:T], *xc, q_lens, short, scale, impl=impl))
                        calls += 1
                        t.eq(o, want_o, f"{tag}:{kind}_{name}:{impl}:{mode}:out")
                        t.eq(lse, want_l, f"{tag}:{kind}_{name}:{impl}:{mode}:lse")
            del xq, xk, xv, xc
        for ci, (name, q_lens, kw) in enumerate(_cases(k_lens, sweep, tile)):
            T = int(sum(q_lens))
            q = corpus.packed([T], Hq, Hkv, seed=7_100_003 * (gi + 1) + ci, D=dim)[0]
            want_o, want_l = dense_reference(side, q, k, v, q_lens, k_lens, scale, **kw)
            label = f"{tag}:{name}"
            for impl in varlen_impls(max(q_lens), Hq, Hkv):
                modes = ("packed", 128, 256, 384) if impl != "reference" else ("packed", 128)
                for mode in modes:
                    if mode == "packed":
                        o, lse = varlen_packed(side, q, k, v, q_lens, k_lens, scale, impl=impl, **kw)
                    else:
                        o, lse = varlen_paged(side, q, *caches[mode], q_lens, k_lens, scale, impl=impl, **kw)
                    calls += 1
                    t.eq(o, want_o, f"{label}:{impl}:{mode}:out")
                    t.eq(lse, want_l, f"{label}:{impl}:{mode}:lse")
            if name in ("prefill", "decode", "mixed_step"):
                # batch order / composition, a sequence without keys in the middle, overstated host bounds
                qs = np.concatenate([[0], np.cumsum(q_lens)])
                kc, vc, table = caches[128]
                for trial, order in enumerate((list(range(n))[::-1], list(range(0, n, 2)), [n - 1], [0, n - 1, 0])):
                    idx = torch.cat([torch.arange(qs[b], qs[b + 1]) for b in order]).to(dev)
                    ql, kl = [q_lens[b] for b in order], [k_lens[b] for b in order]
                    tb = table.index_select(0, torch.tensor(order, device=dev))
                    for impl in ("auto", "arch"):
                        o, lse = side.varlen(q[idx], kc, vc, _cu(ql, dev), _i32(kl, dev), tb, scale=scale, impl=impl,
                                             max_seqlen_q=max(ql) + 77 * trial, max_seqlen_k=max(kl) + 1000 * trial, **kw)
                        calls += 1
                        t.eq(o, want_o[idx], f"{label}:order{trial}:{impl}:out")
                        t.eq(lse, want_l[idx], f"{label}:order{trial}:{impl}:lse")
                # ... and with a sequence that has queries but no keys spliced in (its rows: +0 / -inf)
                extra = corpus.packed([3], Hq, Hkv, seed=99 + ci, D=dim)[0]
                q2 = torch.cat([q[:qs[1]], extra, q[qs[1]:]])
                ql, kl = [q_lens[0], 3] + q_lens[1:], [k_lens[0], 0] + k_lens[1:]
                tb = torch.cat([table[:1], torch.full_like(table[:1], -1), table[1:]])
                w_o = torch.cat([want_o[:qs[1]], torch.zeros_like(extra), want_o[qs[1]:]])
                w_l = torch.cat([want_l[:qs[1]], torch.full((3, Hq), float("-inf"), dtype=torch.float32, device=dev), want_l[qs[1]:]])
                for impl in varlen_impls(max(ql), Hq, Hkv)[1:]:
                    o, lse = varlen_paged(side, q2, kc, vc, tb, ql, kl, scale, impl=impl, **kw)
                    calls += 1
                    t.eq(o, w_o, f"{label}:no_keys_sequence:{impl}:out")
                    t.eq(lse, w_l, f"{label}:no_keys_sequence:{impl}:lse")
        if progress is not None:
            progress(f"  attention in-kernel {tag}: {t.checks} checks so far, {len(t.bad)} failed")
        del caches, k, v
        torch.cuda.empty_cache()
    return t.done(geometries=len(geometries), kernel_calls=calls)


def capture(side: Side, *, Hq: int = 8, Hkv: int = 2, head_dim: int = D, progress=None) -> dict:
    """Record the engine's and the trainer's calls in CUDA graphs and replay them over OTHER lengths and block
    tables written in place into the same tensors: every replay == the vendored reference rows. (A call that read a
    length on the host while capturing would raise or bake the captured lengths in.)"""
    t = _Tally("CUDA-graph capture (attention)")
    D = head_dim                                         # (shadows the module's upstream head dim)
    scale = D ** -0.5
    dev = torch.device("cuda")
    k_lens = [1, 127, 128, 129, 1000, 2049, 8193, 300]
    n = len(k_lens)
    _, k, v, _ = corpus.packed(k_lens, Hq, Hkv, seed=31337, D=D)
    kc, vc, table = corpus.paged(k, v, k_lens, recipe.PAGE_MULTIPLE, seed=5, garbage="hostile", stacked=True)
    replays = 0

    def run(name, q_buf, cu, used, tb, steps, max_q, max_k):
        nonlocal replays
        out = torch.zeros_like(q_buf)

        def call():
            cores.paged_fwd(side, q_buf, kc, vc, cu, used, tb, scale, out=out, max_seqlen_q=max_q, max_seqlen_k=max_k)

        q_lens, kl, order = steps[0]
        _load(q_lens, kl, order)
        call()                                              # warm (builds, descriptors, allocations)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        for si, (q_lens, kl, order) in enumerate(steps):
            want = _load(q_lens, kl, order)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            rows = int(sum(q_lens))
            replays += 1
            t.eq(out[:rows], want, f"{name}:replay{si}")

    # --- a decode graph: n sequences, one query each; the lengths, the table rows and the queries change
    q_buf = torch.empty((n, Hq, D), dtype=torch.bfloat16, device=dev)
    cu = torch.arange(n + 1, dtype=torch.int32, device=dev)
    used = torch.zeros(n, dtype=torch.int32, device=dev)
    tb = table.clone()

    def _load(q_lens, kl, order):
        rows = int(sum(q_lens))
        q = corpus.packed([rows], Hq, Hkv, seed=4000 + rows + sum(kl) % 1000, D=D)[0]
        q_buf[:rows].copy_(q)
        cu.copy_(_cu(list(q_lens) + [0] * (cu.numel() - 1 - len(q_lens)), dev))
        used.zero_()
        used[:len(kl)].copy_(_i32(kl, dev))
        tb.fill_(-1)
        tb[:len(order)].copy_(table.index_select(0, torch.tensor(order, device=dev)))
        ks = np.concatenate([[0], np.cumsum(k_lens)])
        want = []
        qa = 0
        for ql, L, b in zip(q_lens, kl, order):
            if ql:
                want.append(dense_reference(side, q[qa:qa + ql], k[ks[b]:ks[b] + L], v[ks[b]:ks[b] + L], [ql], [L],
                                            scale)[0])
            qa += ql
        return torch.cat(want)

    ident = list(range(n))
    shorter = [max(1, L - 1 - (b % 3) * 60) if L > 200 else L for b, L in enumerate(k_lens)]
    steps = [([1] * n, k_lens, ident), ([1] * n, shorter, ident), ([1] * n, k_lens[::-1], ident[::-1]),
             ([1] * (n - 3), [k_lens[b] for b in (6, 0, 4, 2, 7)], [6, 0, 4, 2, 7])]
    run("decode", q_buf, cu, used, tb, steps, 1, max(k_lens))
    run("decode_bound_max_model_len", q_buf, cu, used, tb, steps, 1, 16384)
    # --- a mixed prefill graph: up to n sequences sharing a fixed token budget
    budget = 2600
    q_buf = torch.empty((budget, Hq, D), dtype=torch.bfloat16, device=dev)
    steps = [([1, 127, 128, 129, 1000, 600, 500, 115], k_lens, ident),
             ([1, 100, 1, 129, 700, 1300, 1, 300], k_lens, ident),
             ([budget], [8193], [6]),
             ([300, 1000, 1, 1000], [300, 1000, 8193, 2049], [7, 4, 6, 5])]
    run("prefill", q_buf, cu, used, tb, steps, budget, max(k_lens))

    # --- the trainer's packed call
    lens_a, lens_b = [5, 129, 300, 1, 64, 513], [129, 1, 64, 300, 513, 5]
    T = sum(lens_a)
    q, kk, vv, cu_t = corpus.packed(lens_a, Hq, Hkv, seed=777, D=D)
    box = {}

    def packed_call():
        box["out"], box["lse"] = cores.packed_fwd(side, q, kk, vv, cu_t, scale, max_seqlen=T)

    packed_call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        packed_call()
    for name, lens in (("a", lens_a), ("b", lens_b), ("one", [T])):
        cu_t.copy_(_cu(lens + [0] * (len(lens_a) - len(lens)), dev))
        want_o, want_l = dense_reference(side, q, kk, vv, lens, lens, scale)
        graph.replay()
        torch.cuda.synchronize()
        replays += 1
        t.eq(box["out"], want_o, f"packed:replay_{name}:out")
        t.eq(box["lse"], want_l, f"packed:replay_{name}:lse")
    return t.done(replays=replays)


def bounds(side: Side, *, geometries=((8, 2, 128), (16, 4, 128), (12, 2, 256), (6, 1, 256)),
           k_lens=(300, 1000, 2100, 129, 5000), understated_impls=("arch", "decode"), progress=None) -> dict:
    """The host bounds ``max_seqlen_q`` / ``max_seqlen_k`` size grids and workspaces only.

    * OVERSTATING them changes no bit (exact, 2x, the engine's ``max_model_len`` at capture, 131072), for every
      kernel, packed and paged, prefill and decode.
    * UNDERSTATING ``max_seqlen_k`` is loud and memory safe: the rows (out and lse) of a sequence with more keys
      than the bound are NaN -- never the attention over a truncated prefix -- and every other sequence of the
      batch keeps its bits."""
    t = _Tally("host bounds (attention)")
    k_lens = list(k_lens)
    for gi, (Hq, Hkv, dim) in enumerate(geometries):
        scale = dim ** -0.5
        tag = f"h{Hq}x{Hkv}d{dim}"
        _, k, v, _ = corpus.packed(k_lens, Hq, Hkv, seed=8_000_009 * (gi + 1), D=dim)
        dev = k.device
        kc, vc, table = corpus.paged(k, v, k_lens, recipe.PAGE_MULTIPLE, seed=gi, garbage="hostile", stacked=True)
        for name, q_lens in (("prefill", k_lens), ("decode", [1] * len(k_lens)), ("continuation", [min(L, 70) for L in k_lens])):
            T = int(sum(q_lens))
            q = corpus.packed([T], Hq, Hkv, seed=8_100_009 * (gi + 1), D=dim)[0]
            want_o, want_l = dense_reference(side, q, k, v, q_lens, k_lens, scale)
            cu_q, cu_k, used = _cu(q_lens, dev), _cu(k_lens, dev), _i32(k_lens, dev)
            starts = np.concatenate([[0], np.cumsum(q_lens)])
            for impl in varlen_impls(max(q_lens), Hq, Hkv):
                for mk in (max(k_lens), 2 * max(k_lens), 16384, 131072):
                    for mq in (max(q_lens), 4 * max(q_lens)):
                        if impl in ("decode", "auto") and mq * (Hq // Hkv) > DECODE_MAX_ROWS and name != "prefill":
                            continue                      # (the bound, not the data, decides the decode kernel's limit)
                        o, lse = side.varlen(q, k, v, cu_q, cu_k, None, scale=scale, max_seqlen_q=mq, max_seqlen_k=mk, impl=impl)
                        t.eq(o, want_o, f"{tag}:{name}:{impl}:packed:mq{mq}:mk{mk}:out")
                        t.eq(lse, want_l, f"{tag}:{name}:{impl}:packed:mq{mq}:mk{mk}:lse")
                        o, lse = side.varlen(q, kc, vc, cu_q, used, table, scale=scale, max_seqlen_q=mq, max_seqlen_k=mk, impl=impl)
                        t.eq(o, want_o, f"{tag}:{name}:{impl}:paged:mq{mq}:mk{mk}:out")
                        t.eq(lse, want_l, f"{tag}:{name}:{impl}:paged:mq{mq}:mk{mk}:lse")
                if impl not in understated_impls:
                    continue
                for mk in (1000, 2048, 128):
                    o, lse = side.varlen(q, kc, vc, cu_q, used, table, scale=scale, max_seqlen_q=max(q_lens), max_seqlen_k=mk,
                                         impl=impl)
                    for b, L in enumerate(k_lens):
                        rows = slice(int(starts[b]), int(starts[b + 1]))
                        what = f"{tag}:{name}:{impl}:understated_mk{mk}:seq{b}(L={L})"
                        t.checks += 1
                        if L > mk:
                            if not (bool(torch.isnan(o[rows].float()).all()) and bool(torch.isnan(lse[rows]).all())):
                                t.bad.append(f"{what}:not_all_nan")
                        elif not (torch.equal(o[rows].view(torch.int16), want_o[rows].view(torch.int16))
                                  and torch.equal(lse[rows].view(torch.int32), want_l[rows].view(torch.int32))):
                            t.bad.append(f"{what}:other_sequence_changed")
            del q
        if progress is not None:
            progress(f"  attention bounds {tag}: {t.checks} checks so far, {len(t.bad)} failed")
        del k, v, kc, vc
        torch.cuda.empty_cache()
    return t.done(geometries=len(geometries))


#: (head dims' prefill module switch, value, default): every one is OWNERSHIP -- how rows are grouped into work tiles
#: (PackGQA), whether a row's segments run in one CTA or one CTA each (fold / split), how O is stored, how items map
#: to CTAs. None may change a bit.
OWNERSHIP_SWITCHES = {
    "sm90": (("set_pack", 0, -1), ("set_pack", 1, -1), ("set_split", 0, -1), ("set_split", 1, -1), ("set_tma_store", False, True)),
    "sm100": (("set_varlen_compact", 0, 1), ("set_varlen_compact", 2, 1), ("set_varlen_max_group", 2, 16),
              ("set_varlen_persist_causal", 2, 0)),
}
#: (decode module switch, value, default), the same contract for the decode module (one source for sm_90a and
#: sm_100a): on sm_100a, whether a head-dim-256 work item runs in one CTA (the leaf) or in a cluster of 2 / 4 / 8 / 16
#: CTAs (the split leaf: tiles' S and P by owner, O by feature slice); the default (0) picks by work-item count.
DECODE_OWNERSHIP_SWITCHES = {
    "sm90": (),
    "sm100": (("set_split", -1, 0), ("set_split", 2, 0), ("set_split", 4, 0), ("set_split", 8, 0),
              ("set_split", 16, 0)),
}
OWNERSHIP_GEOMETRIES = ((8, 2, VARLEN_SHORT, True), (12, 2, VARLEN_SHORT, False), (12, 2, VARLEN_SHORT, True, 256),
                        (6, 1, VARLEN_SHORT, False, 256), (8, 2, VARLEN_LENS, False), (6, 1, VARLEN_LENS, False, 256))


def ownership(side: Side, *, geometries=OWNERSHIP_GEOMETRIES, progress=None) -> dict:
    """``in_kernel`` (kernel == literal reference, bitwise) again with each ownership switch of this side's prefill
    kernel forced away from its default: unpacked and packed GQA, fold and split of multi-segment rows, the
    per-row O store, the CTA mappings; then each of the decode module's (DECODE_OWNERSHIP_SWITCHES)."""
    t = _Tally("ownership switches (attention)")
    done = []
    switches = [("", side.arch_ext_v2, sw) for sw in OWNERSHIP_SWITCHES[side.arch]]
    switches += [("decode.", side.decode_ext_v2, sw) for sw in DECODE_OWNERSHIP_SWITCHES[side.arch]]
    for prefix, module, (name, value, default) in switches:
        mod = module()
        if not hasattr(mod, name):
            t.bad.append(f"{prefix}{name}:missing_from_the_module")
            continue
        getattr(mod, name)(value)
        try:
            try:
                out = in_kernel(side, geometries=geometries)
                t.checks += out["checks"]
            except Failures as e:
                t.checks += 1
                t.bad.append(f"{prefix}{name}({value}): {str(e)[:600]}")
        finally:
            getattr(mod, name)(default)
        done.append(f"{prefix}{name}({value})")
        if progress is not None:
            progress(f"  attention ownership {prefix}{name}({value}): {t.checks} checks so far, {len(t.bad)} failed")
    return t.done(switches=done)


#: Large skewed decode steps, head dim 256 at the 27B rank geometries: (Hq, Hkv, batch, query tokens per sequence).
#: On sm_100a the decode module serves such a step with the hybrid launch (decode/ext.cu hybrid_threshold: the
#: longest sequences in split-leaf clusters, the rest in the leaf, as two grids at once); elsewhere with the leaf.
DECODE_SKEWED_GEOMETRIES = ((24, 4, 128, 1), (12, 2, 128, 1), (6, 1, 128, 1), (12, 2, 200, 1), (12, 2, 96, 2),
                            (6, 1, 160, 2))
#: decode module switches each step also runs under, forced away from the default: (switch, value, default)
DECODE_SKEWED_SWITCHES = {"sm90": (), "sm100": (("set_hybrid", 0, 1), ("set_split", -1, 0))}


def skewed_lens(B: int, seed: int) -> list[int]:
    """Key counts of a skewed decode step: log-uniform over 16 .. 3200 keys (an engine's prompt lengths plus the
    generated tokens), in shuffled order, with a few at the key-tile borders and the hybrid plan's 16-tile floor."""
    rng = np.random.default_rng(seed)
    lens = [int(16 * 200 ** u) for u in rng.random(B)]
    for i, L in enumerate((3200, 1024, 1025, 1, 64, 65, 2111)):
        lens[(7 * i + seed) % B] = L
    return lens


def hybrid_long(k_lens, Hkv: int, sms: int, *, alpha10: int = 12, cap: int = 32, min_tiles: int = 16) -> int:
    """How many sequences the sm_100a hybrid plan (decode/ext.cu hybrid_threshold, default constants) gives the
    split clusters, for a one-query-per-row decode step at head dim 256 (key tile 64) under one segment; for the
    record only (the plan is ownership)."""
    tiles = [-(-int(L) // 64) for L in k_lens]
    tot, mx = sum(tiles), max(tiles)
    T0 = max(min_tiles, -(-(alpha10 * tot * Hkv) // (20 * sms)))
    K = cap // Hkv
    if mx <= T0 or K <= 0:
        return 0
    T = next(T for T in range(T0, mx + 1) if sum(t > T for t in tiles) <= K)
    return sum(t > T for t in tiles) if T < mx else 0


def decode_skewed(side: Side, *, geometries=DECODE_SKEWED_GEOMETRIES, progress=None) -> dict:
    """Skewed decode steps (``skewed_lens``; one or two queries per sequence) through the decode kernel and ``auto``
    over a paged cache with hostile garbage == the vendored reference, bitwise, ``out`` and ``lse``, under the
    default dispatch and each of ``DECODE_SKEWED_SWITCHES`` (hybrid launch off; the leaf only)."""
    t = _Tally("skewed decode batches (attention)")
    dim, scale = 256, 256 ** -0.5
    dec = side.decode_ext_v2()
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    calls = long_seqs = 0
    for gi, (Hq, Hkv, B, ql) in enumerate(geometries):
        k_lens = [max(ql, L) for L in skewed_lens(B, seed=gi)]
        q_lens = [ql] * B
        _, k, v, _ = corpus.packed(k_lens, Hq, Hkv, seed=7_500_003 * (gi + 1), D=dim)
        q = corpus.packed([sum(q_lens)], Hq, Hkv, seed=7_600_003 * (gi + 1), D=dim)[0]
        want_o, want_l = dense_reference(side, q, k, v, q_lens, k_lens, scale)
        kc, vc, table = corpus.paged(k, v, k_lens, 128, seed=gi, garbage="hostile", stacked=True)
        if side.arch == "sm100":
            long_seqs += hybrid_long(k_lens, Hkv, sms)
        for name, value, default in ((None, None, None),) + DECODE_SKEWED_SWITCHES[side.arch]:
            if name is not None:
                if not hasattr(dec, name):
                    t.bad.append(f"decode.{name}:missing_from_the_module")
                    continue
                getattr(dec, name)(value)
            try:
                for impl in ("decode", "auto"):
                    o, lse = varlen_paged(side, q, kc, vc, table, q_lens, k_lens, scale, impl=impl)
                    calls += 1
                    label = f"h{Hq}x{Hkv}:B{B}:q{ql}:{name or 'default'}{'' if name is None else f'({value})'}:{impl}"
                    t.eq(o, want_o, f"{label}:out")
                    t.eq(lse, want_l, f"{label}:lse")
            finally:
                if name is not None:
                    getattr(dec, name)(default)
        if progress is not None:
            progress(f"  attention skewed decode h{Hq}x{Hkv} B{B} q{ql}: {t.checks} checks so far, {len(t.bad)} failed")
        del k, v, q, kc, vc, table
        torch.cuda.empty_cache()
    return t.done(geometries=len(geometries), kernel_calls=calls, hybrid_long_sequences=long_seqs)


def accuracy(side: Side, *, geometries=((8, 2, 128), (12, 2, 128), (24, 4, 256), (12, 2, 256), (6, 1, 256), (8, 8, 256)),
             lens=(1, 5, 63, 64, 65, 129, 300, 1000), tol_out: float = 0.02, tol_lse: float = 2e-3) -> dict:
    """The literal reference against float64 softmax attention (tolerance, not bits): what makes the head-dim-256
    reference an oracle. Reported per geometry: max |out - exact| relative to the row's largest |exact| and max
    |lse - exact|; head dim 256 must be as accurate as head dim 128 on the same kind of input."""
    t = _Tally("reference accuracy (attention)")
    stats = {}
    for gi, (Hq, Hkv, dim) in enumerate(geometries):
        scale = dim ** -0.5
        q, k, v, _ = corpus.packed(list(lens), Hq, Hkv, seed=6_000_007 * (gi + 1), D=dim)
        o, lse = dense_reference(side, q, k, v, lens, lens, scale)
        rep, at, worst_o, worst_l = Hq // Hkv, 0, 0.0, 0.0
        for L in lens:
            qd = q[at:at + L].double().permute(1, 0, 2)
            kd = k[at:at + L].double().repeat_interleave(rep, dim=1).permute(1, 0, 2)
            vd = v[at:at + L].double().repeat_interleave(rep, dim=1).permute(1, 0, 2)
            sc = torch.matmul(qd, kd.transpose(-1, -2)) * scale
            sc = sc.masked_fill(torch.triu(torch.ones(L, L, dtype=torch.bool, device=q.device), 1), float("-inf"))
            exact = torch.matmul(torch.softmax(sc, dim=-1), vd).permute(1, 0, 2)
            exact_l = torch.logsumexp(sc, dim=-1).t()
            err = (o[at:at + L].double() - exact).abs().amax(dim=-1) / exact.abs().amax(dim=-1).clamp_min(1e-3)
            worst_o = max(worst_o, float(err.max()))
            worst_l = max(worst_l, float((lse[at:at + L].double() - exact_l).abs().max()))
            at += L
        stats[f"h{Hq}x{Hkv}d{dim}"] = (round(worst_o, 5), round(worst_l, 6))
        t.checks += 2
        if not worst_o <= tol_out:
            t.bad.append(f"h{Hq}x{Hkv}d{dim}:out_rel_err={worst_o}")
        if not worst_l <= tol_lse:
            t.bad.append(f"h{Hq}x{Hkv}d{dim}:lse_err={worst_l}")
    return t.done(max_rel_out_and_abs_lse_error=stats)


# ----------------------------------------------------------------------------- IsoExec scenarios


def scenarios(side: Side, *, only=None, spans=None) -> dict:
    """The IsoExec scenarios (trainer packed forward; mixed decode step over the paged cache) on this device, at
    the bound span (``spans=None``) or at each of ``spans`` (``"bundle"``: every span the twin bundle holds --
    the schedule policy's for every declarable target batch, and upstream's 8192), compared with the hashes the
    Hopper side committed for that span."""
    t = _Tally("scenarios (attention)")
    bundle = corpus.twin_bundle()
    if bundle is not None and bundle.get("recipe") != recipe.numerics_record():
        raise Failures(f"the twin bundle was written under recipe {bundle.get('recipe')}, this tree is "
                       f"{recipe.numerics_record()}; rewrite it on Hopper (hetero_attn/corpus.py --write)")
    if spans == "bundle":
        spans = corpus.bundle_spans()
    compared = records = 0
    done = []
    for span in ([None] if spans is None else spans):
        if span is None:
            got = corpus.run_scenarios(side, only=only)
        else:
            with recipe.bound_span(span):
                got = corpus.run_scenarios(side, only=only)
        records += len(got)
        for sid, rec in got.items():
            at = recipe.segment_span(rec["head_dim"]) if span is None else span
            tag = f"span{at}:{sid}"
            done.append(at)
            t.checks += 1
            if not rec["decode_equals_packed_rows"]:
                t.bad.append(f"{tag}:decode_step_vs_packed_rows")
            t.checks += 1
            if not rec.get("decode_rectangles_equal_packed_rows", True):
                t.bad.append(f"{tag}:decode_step_on_rectangles_vs_packed_rows")
            if bundle is None:
                continue
            want = bundle["spans"].get(str(at), {}).get(sid)
            if want is None:
                t.bad.append(f"{tag}:missing_from_twin_bundle")
                continue
            for key, value in rec.items():
                compared += 1
                t.eq(str(value), str(want.get(key)), f"{tag}:{key}_vs_h100_bundle")
    return t.done(records=records, spans=sorted(set(done)), twin_bundle_hashes_compared=compared,
                  twin_bundle_present=bundle is not None)


__all__ = ["Failures", "accuracy", "bounds", "capture", "ownership", "dense_reference", "in_kernel", "invariance", "oracle", "paged_call", "scenarios",
           "varlen_packed", "varlen_paged"]
