"""The heterogeneous GEMM's battery, written once and run by both sides' test files on their own device.

Each function takes a ``binding.Side`` and returns a dict of counts; every relation that fails is collected and
raised together at the end (``Failures``), so one run names every broken case.

``oracle``      every record of the committed Blackwell bundle, through the class's entry points
``invariance``  the bitwise relations the class claims on one device
``scenarios``   IsoExec's 27B shapes; compared with the Hopper-written twin bundle when it is present
"""

from __future__ import annotations

import itertools

import torch

from isoexec.ops.mm import hetero_recipe as recipe
from isoexec.ops.mm.hetero_gemm import corpus
from isoexec.ops.mm.hetero_gemm.binding import DECODE_MAX_M, Side


class Failures(AssertionError):
    pass


class _Tally:
    def __init__(self, what: str):
        self.what, self.checks, self.bad = what, 0, []

    def eq(self, got, want, label: str) -> bool:
        """Bitwise equality of two tensors, or of two hash strings."""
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


def _rand(shape, seed: int, scale: float = 1.0, device="cuda") -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(torch.bfloat16).to(device)


# ----------------------------------------------------------------------------- the Blackwell hash bundle


def oracle(side: Side, *, select=None, progress=None) -> dict:
    """Reproduce the committed B200 hashes on this device, through the class's entry points.

    Per record (S = the record's forced / published S, 1 for the chain cases): the mma.sync reference and the
    fast path, bf16 and fp32; for M <= 128 the decode and arch kernels explicitly; for S = 1 the provider entry
    ``Side.mm`` (``matmul_persistent`` convention); for S = ROW_LEAVES with K % (16 S) == 0 the row-parallel entry
    ``row_parallel_node`` and the cross-rank tree at every TP degree (per-rank FP32 nodes combined in rank order,
    rounded once) -- so the B200 one-device hash also certifies the TP decomposition this class publishes.
    """
    from isoexec.ops.mm.hetero_gemm import plans

    recs = corpus.oracle()
    ops = corpus.Operands()
    t = _Tally("B200 oracle (gemm)")
    n = entry_mm = entry_row = entry_dmax = tp_checks = fam_records = f32_tile_checks = 0
    fam = side.family_ext() if side.arch == "sm90" else None
    fam_kinds, fam_tried = set(), set()
    for cid in corpus.oracle_order():
        r = recs[cid]
        if select is not None and not select(cid, r):
            continue
        M, N, K, S = r["M"], r["N"], r["K"], int(r.get("S", 1))
        if S > recipe.MAX_SEGMENTS:
            continue
        a, w, in_sha = ops.get(M, N, K, r["kind"], r["a_mmax"])
        if not t.eq(in_sha, r["in_sha256"], f"{cid}:inputs"):
            continue
        n += 1
        t.eq(side.reference(a, w, torch.bfloat16, segments=S), r["out_ref_bf16"], f"{cid}:ref_bf16")
        t.eq(side.reference(a, w, torch.float32, segments=S), r["out_ref_fp32"], f"{cid}:ref_fp32")
        fast16 = side.gemm(a, w, torch.bfloat16, segments=S)
        fast32 = side.gemm(a, w, torch.float32, segments=S)
        t.eq(fast16, r["out_fast_bf16"], f"{cid}:fast_bf16")
        t.eq(fast32, r["out_fast_fp32"], f"{cid}:fast_fp32")
        # torch's fp32 -> bf16 cast is the rounding the kernels apply at the root (the pik root cast relies on it)
        t.eq(fast32.to(torch.bfloat16), r["out_ref_bf16"], f"{cid}:torch_cast_of_fp32_root")
        if M <= 128:
            t.eq(side.gemm(a, w, torch.bfloat16, segments=S, path="decode"), r["out_ref_bf16"], f"{cid}:decode")
            t.eq(side.gemm(a, w, torch.bfloat16, segments=S, path="arch"), r["out_ref_bf16"], f"{cid}:arch")
        if S == recipe.COLUMN_SEGMENTS:
            entry_mm += 1
            t.eq(side.mm(a, w.t()), r["out_ref_bf16"], f"{cid}:entry_mm")
            # The vendored SM90 family kernel as a launch plan (plans.py ``m<cfg>``): the B200 hash through two
            # of its configurations per record and output type, rotating so every configuration meets records.
            for f32, want in ((False, r["out_ref_bf16"]), (True, r["out_ref_fp32"])):
                cands = plans.family_candidates(M, N, K, S, f32, fam)
                ran = 0
                for j in range(len(cands)):
                    plan = cands[(entry_mm + j * (len(cands) // 2 or 1)) % len(cands)]
                    got = torch.zeros((M, N), dtype=torch.float32 if f32 else torch.bfloat16, device=a.device)
                    if plan in fam_tried or not plans.run(side, plan, a, w, got, S):
                        continue  # a tile that does not take this shape; the next one
                    fam_tried.add(plan)
                    t.eq(got, want, f"{cid}:family_plan[{plan},{'f32' if f32 else 'bf16'}]")
                    fam_kinds.add(plan)
                    ran += 1
                    if ran == 2:
                        break
                fam_tried.clear()
                fam_records += bool(ran) and not f32
                if f32 and fam is not None and plans.family_ok(N, K, S, True):
                    # the owned FP32-node tiles over the same template (``f<id>``), whatever the M
                    for i in range(side.family_f32_ext().num_tiles()):
                        got = torch.zeros((M, N), dtype=torch.float32, device=a.device)
                        if plans.run(side, f"f{i}", a, w, got, S):
                            t.eq(got, want, f"{cid}:family_f32_plan[f{i}]")
                            fam_kinds.add(f"f{i}")
                            f32_tile_checks += 1
        if S == recipe.ROW_LEAVES and K % (recipe.K_STEP * S) == 0:
            entry_row += 1
            root = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
            t.eq(side.row_parallel_node(a, w, S, root), r["out_ref_bf16"], f"{cid}:entry_row_parallel")
            for tp in corpus.TP_DEGREES:
                tp_checks += 1
                root32 = corpus.combine(corpus.rank_nodes(side, a, w, tp))
                t.eq(root32, r["out_ref_fp32"], f"{cid}:tp{tp}_root_fp32")
                t.eq(root32.to(torch.bfloat16), r["out_ref_bf16"], f"{cid}:tp{tp}_root_bf16")
        if S > 1 and S != recipe.ROW_LEAVES and K % (recipe.K_STEP * S) == 0:
            # Every other declared d_max: this record's forced S IS the schedule policy's output for a
            # row-parallel weight of a deployment that declares d_max = S (recipe.row_segments(K, S) == S), so
            # the B200 hash certifies that configuration and its TP decomposition too.
            assert recipe.row_segments(K, S) == S
            entry_dmax += 1
            root = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
            t.eq(side.row_parallel_node(a, w, S, root, leaves=S), r["out_ref_bf16"], f"{cid}:entry_row_parallel_dmax{S}")
            for tp in corpus.tp_degrees(S):
                tp_checks += 1
                root32 = corpus.combine(corpus.rank_nodes(side, a, w, tp, S))
                t.eq(root32, r["out_ref_fp32"], f"{cid}:dmax{S}_tp{tp}_root_fp32")
                t.eq(root32.to(torch.bfloat16), r["out_ref_bf16"], f"{cid}:dmax{S}_tp{tp}_root_bf16")
        if progress is not None and n % 50 == 0:
            progress(f"  gemm oracle: {n} records, {t.checks} checks, {len(t.bad)} failed")
    return t.done(records=n, records_in_bundle=len(recs), entry_mm_records=entry_mm, entry_row_records=entry_row,
                  entry_row_other_dmax_records=entry_dmax, tp_emulations=tp_checks,
                  family_plan_records=fam_records, family_plan_configs=len(fam_kinds),
                  family_f32_tile_checks=f32_tile_checks)


# ----------------------------------------------------------------------------- invariance on one device

#: (N, K): an unsharded K axis (S = 1). K tails (K % 16 != 0), N tails (N % 8 != 0), 27B's K.
COLUMN_SHAPES = ((1024, 5120), (1030, 5120), (517, 5128), (256, 40), (64, 8), (2048, 4096))
#: (N, K): row-parallel weights (S = 8 over K); K = 128 is the shortest legal K (one K16 step per segment).
ROW_SHAPES = ((640, 6144), (512, 17408), (1030, 1024), (64, 128))
M_BIG = 300
M_SWEEP = (1, 2, 7, 16, 31, 32, 33, 64, 128, 255, 300)


def invariance(side: Side) -> dict:
    t = _Tally("invariance (gemm)")
    for kind, shapes in (("column", COLUMN_SHAPES), ("row", ROW_SHAPES)):
        for N, K in shapes:
            S = recipe.column_segments(K) if kind == "column" else recipe.row_segments(K)
            tag = f"{kind}[N={N},K={K},S={S}]"
            a = _rand((M_BIG, K), 1000 + N + K)
            w = _rand((N, K), 2000 + N + K, K ** -0.5)

            def run(x, ww=w, dtype=torch.bfloat16, **kw):
                return side.gemm(x, ww, dtype, segments=S, **kw)

            big = run(a)
            # repeat runs
            for i in range(3):
                t.eq(run(a), big, f"{tag}:repeat{i}")
            # the reference agrees (both dtypes), and one rounding at the root
            t.eq(side.reference(a, w, torch.bfloat16, segments=S), big, f"{tag}:reference")
            root32 = run(a, dtype=torch.float32)
            t.eq(side.reference(a, w, torch.float32, segments=S), root32, f"{tag}:reference_fp32")
            t.eq(root32.to(torch.bfloat16), big, f"{tag}:one_rounding")
            # batch size: a row's bits do not depend on M (the sweep crosses the decode/arch kernel boundary)
            for M in M_SWEEP:
                t.eq(run(a[:M].contiguous()), big[:M], f"{tag}:batch_size_M{M}")
            # row position: any row, alone or moved inside the batch
            perm = torch.randperm(M_BIG, generator=torch.Generator().manual_seed(N + K)).to(a.device)
            t.eq(run(a[perm].contiguous()), big[perm], f"{tag}:row_permutation")
            for r in (0, 1, 31, 32, 150, M_BIG - 1):
                t.eq(run(a[r:r + 1].contiguous()), big[r:r + 1], f"{tag}:row{r}_alone")
                for M2, pos in ((8, 3), (33, 32), (200, 77)):
                    other = _rand((M2, K), 7 * r + M2)
                    other[pos] = a[r]
                    t.eq(run(other)[pos:pos + 1], big[r:r + 1], f"{tag}:row{r}_at_{pos}_of_{M2}_other_rows")
            # which kernel: the decode kernel and the arch kernel, at decode sizes
            for M in (1, 16, DECODE_MAX_M):
                t.eq(run(a[:M].contiguous(), path="decode"), big[:M], f"{tag}:decode_kernel_M{M}")
                t.eq(run(a[:M].contiguous(), path="arch"), big[:M], f"{tag}:arch_kernel_M{M}")
            # column shards / packing: an output column reads one W row, so splitting N (column TP 2/4/8,
            # trainer's separate projections) or packing more rows under it (engine's packed projections) is free
            for d in (2, 4, 8):
                if N % d == 0:
                    parts = [run(a, ww=w[i * (N // d):(i + 1) * (N // d)].contiguous()) for i in range(d)]
                    t.eq(torch.cat(parts, dim=1), big, f"{tag}:column_tp{d}")
            extra = _rand((24, K), 31 + N)
            t.eq(run(a, ww=torch.cat([w, extra]))[:, :N], big, f"{tag}:packed_below")
            t.eq(run(a, ww=torch.cat([extra, w]))[:, 24:], big, f"{tag}:packed_above")
            # operand storage: strided / offset views give the same bits
            t.eq(run(torch.cat([a, a], dim=1)[:, :K]), big, f"{tag}:strided_a")
            if kind == "row":
                # row-parallel TP 1/2/4/8 on one device: per-rank FP32 nodes over K shards, combined in rank
                # order, rounded once -- at decode and prefill sizes
                for M in (1, 16, 33, M_BIG):
                    x = a[:M].contiguous()
                    root = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
                    t.eq(side.row_parallel_node(x, w, S, root), big[:M], f"{tag}:row_parallel_entry_M{M}")
                    for tp in corpus.TP_DEGREES:
                        nodes = corpus.rank_nodes(side, x, w, tp)
                        t.eq(corpus.combine(nodes), root32[:M], f"{tag}:tp{tp}_root_fp32_M{M}")
                        t.eq(corpus.combine(nodes).to(torch.bfloat16), big[:M], f"{tag}:tp{tp}_root_bf16_M{M}")
                # every other declared d_max (the schedule policy's S = d_max): entry == reference, and every
                # TP degree's tree == the one-device root
                for d_max in corpus.D_MAXES:
                    if d_max == recipe.DEFAULT_D_MAX or K % (recipe.K_STEP * d_max):
                        continue
                    Sd = recipe.row_segments(K, d_max)
                    for M in (1, 33, M_BIG):
                        x = a[:M].contiguous()
                        ref16 = side.reference(x, w, torch.bfloat16, segments=Sd)
                        ref32 = side.reference(x, w, torch.float32, segments=Sd)
                        root = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
                        t.eq(side.row_parallel_node(x, w, Sd, root, leaves=Sd), ref16, f"{tag}:dmax{d_max}_entry_M{M}")
                        for tp in corpus.tp_degrees(d_max):
                            nodes = corpus.rank_nodes(side, x, w, tp, d_max)
                            t.eq(corpus.combine(nodes), ref32, f"{tag}:dmax{d_max}_tp{tp}_root_fp32_M{M}")
                            t.eq(corpus.combine(nodes).to(torch.bfloat16), ref16, f"{tag}:dmax{d_max}_tp{tp}_root_bf16_M{M}")
            else:
                t.eq(side.mm(a, w.t()), big, f"{tag}:entry_mm")
                t.eq(side.mm(a, w.t().contiguous()), big, f"{tag}:entry_mm_materialized_transpose")
    return t.done()


# ----------------------------------------------------------------------------- launch plans (ownership)

#: (N, K, S): shapes the plan battery runs every candidate plan on. K / S % 64 == 0 where the owned one-launch
#: plans apply; N tails; the 27B row-parallel K at every rank segment count; one shape the owned plans refuse.
PLAN_SHAPES = ((640, 6144, 8), (640, 6144, 4), (640, 6144, 2), (1030, 3072, 4), (328, 17408, 8), (328, 8704, 4),
               (328, 4352, 2), (1024, 512, 8), (64, 1024, 16), (520, 2176, 1), (648, 5120, 1), (200, 6144 + 128, 8))
PLAN_MS = (1, 33, 64, 200, 1100)
#: Ms of the segment-fused decode check: one row, one m16 block partly / wholly, two blocks.
SEG_MS = (1, 9, 16, 17, 32)


def launch_plans(side: Side) -> dict:
    """Every launch plan (``plans.py``: owned one-launch plans, forced upstream configurations, the decode
    kernel, upstream's heuristic) and what ``plans.pick`` serves == the literal reference, bf16 and fp32 roots.
    Also every plan the tuned table names, on its own (N, K, S) at a decode and a tall M (vs upstream's path:
    the reference is slow at those sizes; upstream's path is what the oracle certifies)."""
    from isoexec.ops.mm.hetero_gemm import plans

    t = _Tally("launch plans (gemm)")
    ran = set()
    if side.arch == "sm100":
        return _launch_plans_sm100(side, t)
    if side.arch != "sm90":
        return t.done(plans=0)
    ext = side.arch_ext()
    fam = side.family_ext()
    f32ext = side.family_f32_ext()
    for N, K, S in PLAN_SHAPES:
        w = _rand((N, K), 4000 + N + K, K ** -0.5)
        for M in PLAN_MS:
            a = _rand((M, K), 5000 + M + K)
            for f32 in (False, True):
                dt = torch.float32 if f32 else torch.bfloat16
                ref = side.reference(a, w, dt, segments=S)
                tag = f"plan[M={M},N={N},K={K},S={S},{'f32' if f32 else 'bf16'}]"
                t.eq(side.gemm(a, w, dt, segments=S), ref, f"{tag}:pick={plans.pick(M, N, K, S, f32)}")
                if N % (4 if f32 else 8):
                    continue  # an unaligned N is served by Side.gemm's padded path (pick is None), checked above
                cands = plans.candidates(M, N, K, S, f32, ext, fam, f32ext)[1:]
                if M == max(PLAN_MS):
                    cands += [k for p in plans.family_candidates(M, N, K, S, f32, fam)
                              + plans.family_f32_candidates(M, N, K, S, f32, f32ext) for k in plans.family_knobs(p, fam)]
                for plan in cands:
                    out = torch.zeros((M, N), dtype=dt, device=a.device)
                    if plans.run(side, plan, a, w, out, S):
                        ran.add(plan.split(":")[0])
                        t.eq(out, ref, f"{tag}:{plan}")
    tuned = 0
    for key, rows in plans.table().items():
        N, K, S, kind = key.split(",")
        N, K, S, f32 = int(N), int(K), int(S), kind == "f32"
        if N > 40000:
            continue
        dt = torch.float32 if f32 else torch.bfloat16
        w = _rand((N, K), 6000 + N + K, K ** -0.5)
        for M in sorted({m for m, _ in rows} | {1, 33, 100}):
            if M > 2048:
                continue
            a = _rand((M, K), 7000 + M)
            want = side.gemm(a, w, dt, segments=S, path="arch")
            tuned += 1
            t.eq(side.gemm(a, w, dt, segments=S), want, f"tuned[{key}]M{M}:{plans.pick(M, N, K, S, f32)}")
    return t.done(plans=len(ran), plan_kinds=sorted(ran), tuned_points=tuned)


def _launch_plans_sm100(side: Side, t: _Tally) -> dict:
    """The Blackwell side's plans (``plans_sm100.py``): every compiled owned tcgen05 configuration at every split
    count it can take, short-A stages where M fits them, the PDL decode launch, the segment-fused mma.sync launch,
    every light tcgen05 configuration, and what ``plans_sm100.pick`` serves
    == the literal reference, bf16 and fp32 roots; then every plan the tuned table names, on its own (N, K, S) at its
    measured Ms and between them (vs the vendored path, which the oracle certifies)."""
    from isoexec.ops.mm.hetero_gemm import plans_sm100

    configs = [tuple(c) for c in side.sm100_plan_ext().configs()]
    ran = set()
    for N, K, S in PLAN_SHAPES:
        w = _rand((N, K), 4000 + N + K, K ** -0.5)
        for M in PLAN_MS:
            a = _rand((M, K), 5000 + M + K)
            for f32 in (False, True):
                dt = torch.float32 if f32 else torch.bfloat16
                ref = side.reference(a, w, dt, segments=S)
                tag = f"plan[M={M},N={N},K={K},S={S},{'f32' if f32 else 'bf16'}]"
                t.eq(side.gemm(a, w, dt, segments=S), ref, f"{tag}:pick={plans_sm100.pick(M, N, K, S, f32)}")
                cands = ["dec"]
                for bn, cl, ka, ar in configs:
                    if not plans_sm100.holds(M, cl, ar):
                        continue
                    splits = 1
                    while splits <= S:
                        if plans_sm100.spc_fits(bn, S // splits):
                            cands.append(plans_sm100.name(bn, cl, ka, ar, splits))
                        splits *= 2
                for plan in cands:
                    out = torch.full((M, N), float("nan"), dtype=dt, device=a.device)
                    if plans_sm100.run(side, plan, a, w, out, S):
                        ran.add(plan)
                        t.eq(out, ref, f"{tag}:{plan}")
    # the segment-fused decode launch (csrc/sm100/segdec_sm100.cu): every tile at every row-block count that holds M,
    # per-atom and one-box stages
    seg_ran = 0
    for N, K, S in PLAN_SHAPES:
        if S not in (1, 2, 4):
            continue
        w = _rand((N, K), 4500 + N + K, K ** -0.5)
        for M in SEG_MS:
            a = _rand((M, K), 5500 + M + K)
            for f32 in (False, True):
                dt = torch.float32 if f32 else torch.bfloat16
                ref = side.reference(a, w, dt, segments=S)
                tag = f"seg[M={M},N={N},K={K},S={S},{'f32' if f32 else 'bf16'}]"
                for mt in (1, 2, 4, 8):
                    for (bn, j), box in itertools.product(plans_sm100.SEG_TILES, ("", ":1")):
                        plan = f"s{mt}:{bn}:{j}{box}"
                        out = torch.full((M, N), float("nan"), dtype=dt, device=a.device)
                        if plans_sm100.run(side, plan, a, w, out, S):
                            ran.add(plan)
                            seg_ran += 1
                            t.eq(out, ref, f"{tag}:{plan}")
    # the light tcgen05 launch (csrc/sm100/lite_sm100.cu): every compiled configuration (one CTA or a cta_group::2
    # pair per segment group, the tree folded across the cluster) at every M it takes, short-A stages included
    lite = side.lite_sm100_ext()
    lite_configs = [tuple(c[:6]) for c in lite.configs()]
    lite_ran = 0
    for N, K, S in PLAN_SHAPES:
        w = _rand((N, K), 4700 + N + K, K ** -0.5)
        for M in PLAN_MS:
            a = _rand((M, K), 5700 + M + K)
            for f32 in (False, True):
                dt = torch.float32 if f32 else torch.bfloat16
                ref = side.reference(a, w, dt, segments=S)
                tag = f"lite[M={M},N={N},K={K},S={S},{'f32' if f32 else 'bf16'}]"
                for bn, cl, ka, ar, split, budget in lite_configs:
                    if lite.cannot(bn, cl, ka, ar, split, budget, S, M):
                        continue
                    plan = f"l{bn}:{cl}:{ka}:{ar}:{split}:{budget}"
                    out = torch.full((M, N), float("nan"), dtype=dt, device=a.device)
                    if plans_sm100.run(side, plan, a, w, out, S):
                        ran.add(plan)
                        lite_ran += 1
                        t.eq(out, ref, f"{tag}:{plan}")
    tuned = 0
    for key, rows in plans_sm100.table().items():
        N, K, S, kind = key.split(",")
        N, K, S, f32 = int(N), int(K), int(S), kind == "f32"
        if N > 40000:
            continue
        dt = torch.float32 if f32 else torch.bfloat16
        w = _rand((N, K), 6000 + N + K, K ** -0.5)
        for M in sorted({m for m, _ in rows} | {1, 3, 33, 100, 700}):
            if M > 2048:
                continue
            a = _rand((M, K), 7000 + M)
            want = side.gemm(a, w, dt, segments=S, path="arch")
            tuned += 1
            t.eq(side.gemm(a, w, dt, segments=S), want, f"tuned[{key}]M{M}:{plans_sm100.pick(M, N, K, S, f32)}")
    return t.done(plans=len(ran), plan_kinds=sorted({p.split(":")[0] for p in ran}),
                  short_a=sum(1 for p in ran if p.startswith("t") and plans_sm100.parse(p)[4] < 128),
                  segment_fused_checks=seg_ran, lite_checks=lite_ran, tuned_points=tuned)


#: 27B column (unsharded-K) weights [N, K = 5120] and the Ms / operand scales of the family comparison.
FAMILY_N = (14336, 16480, 34816, 17408, 7168, 5120)
FAMILY_K = 5120
FAMILY_MS = (1, 8, 64, 256, 2048)
FAMILY_SCALES = (1.0, 37.0)


def family(side: Side) -> dict:
    """S = 1 on the 27B column shapes: what the class serves (``Side.mm``) == upstream's own kernel == the VENDORED
    SM90 family kernel (``plans.py`` ``m<cfg>``; every configuration up to M = 256, the table's and three others
    above) == the LIVE plain SM90 family (``ops/mm/mm_sm90``) of this tree. The last equality is a statement about
    the live family, not something the class depends on: the class launches the vendored copy."""
    from isoexec.ops.mm.hetero_gemm import plans
    from isoexec.ops.mm.mm_sm90 import ops as live

    t = _Tally("vendored SM90 family plan (gemm, S = 1)")
    if side.arch != "sm90":
        return t.done(outputs=0)
    fam = side.family_ext()
    g = torch.Generator(device="cuda").manual_seed(7)
    outputs, configs, live_equal = 0, set(), 0
    for N in FAMILY_N:
        K = FAMILY_K
        w = (torch.randn((N, K), generator=g, device="cuda") * K ** -0.5).to(torch.bfloat16)
        wt = w.t()
        for M in FAMILY_MS:
            for scale in FAMILY_SCALES:
                a = (torch.randn((M, K), generator=g, device="cuda") * scale).to(torch.bfloat16)
                tag = f"family[M={M},N={N},x{scale}]"
                want = side.gemm(a, w, torch.bfloat16, segments=1, path="arch")
                outputs += 1
                t.eq(side.mm(a, wt), want, f"{tag}:entry_mm={plans.pick(M, N, K, 1, False)}")
                live_equal += t.eq(live.mm_sm90(a, wt), want, f"{tag}:live_mm_sm90")
                cands = plans.family_candidates(M, N, K, 1, False, fam)
                picked = plans.pick(M, N, K, 1, False)
                if M > 256:
                    cands = cands[:: max(1, len(cands) // 3)] + ([picked] if picked and picked.startswith("m") else [])
                for plan in dict.fromkeys(cands):
                    out = torch.zeros((M, N), dtype=torch.bfloat16, device=a.device)
                    if plans.run(side, plan, a, w, out, 1):
                        configs.add(plan.split(":")[0])
                        t.eq(out, want, f"{tag}:{plan}")
                del a
        del w, wt
        torch.cuda.empty_cache()
    return t.done(outputs=outputs, live_family_equal=live_equal, family_configs=len(configs))


# ----------------------------------------------------------------------------- IsoExec scenarios (27B shapes)


def scenarios(side: Side, *, only=None, d_maxes=(recipe.DEFAULT_D_MAX,)) -> dict:
    """27B shapes under the class's rule: fast == reference, every TP degree's root == the one-device root, and
    (when the Hopper-written bundle is present) every hash == the bundle's. ``d_maxes``: the declared d_max
    values of the row-parallel schedule (default: the default declaration, the first bundle;
    ``corpus.OTHER_D_MAXES``: the policy's configuration for every other declaration, the second bundle)."""
    d_maxes = tuple(d_maxes)
    t = _Tally(f"27B scenarios (gemm, d_max {list(d_maxes)})")
    got = corpus.run_scenarios(side, only=only, d_maxes=d_maxes)
    for cid, rec in got.items():
        if rec["kind"] == "row":
            for tp in corpus.tp_degrees(rec.get("d_max", recipe.DEFAULT_D_MAX)):
                t.eq(rec[f"tp{tp}_root_bf16"], rec["out_bf16"], f"{cid}:tp{tp}_root")
    # the reference on the smaller cases (the mma.sync reference is slow at lm_head size)
    for sid, kind, N, K, ms in corpus.SCENARIOS:
        if (only and only not in sid) or N > 40000:
            continue
        a_full, w = corpus.scenario_operands(N, K, max(ms))
        for M in ms:
            for d_max in (d_maxes if kind == "row" else (recipe.DEFAULT_D_MAX,)):
                default = d_max == recipe.DEFAULT_D_MAX
                cid = f"{sid}_m{M}" if default else f"{sid}_d{d_max}_m{M}"
                if cid not in got:
                    continue
                S = recipe.column_segments(K) if kind == "column" else recipe.row_segments(K, d_max)
                t.eq(side.reference(a_full[:M], w, torch.bfloat16, segments=S), got[cid]["out_bf16"], f"{cid}:reference")
    bundle = corpus.twin_bundle(d_maxes)
    compared = 0
    if bundle is not None:
        if bundle["recipe"] != recipe.record():
            raise Failures(f"the twin bundle was written under recipe {bundle['recipe']}, this tree is "
                           f"{recipe.record()}; rewrite it on Hopper (hetero_gemm/corpus.py --write)")
        for cid, rec in got.items():
            want = bundle["records"].get(cid)
            if want is None:
                t.bad.append(f"{cid}:missing_from_twin_bundle")
                continue
            for key, value in rec.items():
                compared += 1
                t.eq(str(value), str(want.get(key)), f"{cid}:{key}_vs_h100_bundle")
    return t.done(records=len(got), twin_bundle_hashes_compared=compared, twin_bundle_present=bundle is not None)


def coverage(side: Side, *, only=None) -> dict:
    """The 27B deployment's coverage set (``corpus.COVERAGE``, d_max 4, TP 1 / 2 / 4): every column TP degree's
    concatenated shards == the unsharded output, every row TP degree's combined root == the one-device root, the
    literal reference on the cases it can afford, and (when the Hopper-written ``h100_gemm_isoexec_cov27b.json`` is
    present) every hash == its hash. Records the bundle does not hold are counted as pending, never as passed."""
    t = _Tally("27B coverage (gemm, d_max 4)")
    got = corpus.run_coverage(side, only=only)
    for cid, rec in got.items():
        if rec["kind"] == "column":
            for tp in corpus.COVERAGE_TPS[1:]:
                t.eq(rec[f"tp{tp}_out_bf16"], rec["tp1_out_bf16"], f"{cid}:tp{tp}_shards")
        else:
            for tp in corpus.COVERAGE_TPS:
                t.eq(rec[f"tp{tp}_root_bf16"], rec["out_bf16"], f"{cid}:tp{tp}_root")
    for sid, kind, N, K, ms in corpus.COVERAGE:
        if (only and only not in sid) or N > 40000:
            continue
        a_full, w = corpus.scenario_operands(N, K, max(m for m in ms if m <= 512))
        for M in (m for m in ms if m <= 512):
            if kind == "column":
                cid, S, key = f"cov_{sid}_m{M}", recipe.column_segments(K), "tp1_out_bf16"
            else:
                cid, S, key = f"cov_{sid}_d{corpus.COVERAGE_D_MAX}_m{M}", recipe.row_segments(K, corpus.COVERAGE_D_MAX), "out_bf16"
            if cid in got:
                t.eq(side.reference(a_full[:M], w, torch.bfloat16, segments=S), got[cid][key], f"{cid}:reference")
    bundle = corpus.coverage_bundle()
    compared, pending = 0, []
    if bundle is not None and bundle["recipe"] != recipe.record():
        raise Failures(f"the coverage bundle was written under recipe {bundle['recipe']}, this tree is "
                       f"{recipe.record()}; rewrite it on Hopper (hetero_gemm/corpus.py --write-coverage)")
    for cid, rec in got.items():
        want = (bundle or {}).get("records", {}).get(cid)
        if want is None:
            pending.append(cid)
            continue
        for key, value in rec.items():
            compared += 1
            t.eq(str(value), str(want.get(key)), f"{cid}:{key}_vs_h100_bundle")
    return t.done(records=len(got), h100_hashes_compared=compared, pending_h100=len(pending),
                  coverage_bundle_present=bundle is not None)


__all__ = ["Failures", "coverage", "family", "invariance", "launch_plans", "oracle", "scenarios"]
