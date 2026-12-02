"""The heterogeneous GEMM's battery, written once and run by both sides' test files on their own device.

Each function takes a ``binding.Side`` and returns a dict of counts; every relation that fails is collected and
raised together at the end (``Failures``), so one run names every broken case.

``oracle``      every record of the committed Blackwell bundle, through the class's entry points
``invariance``  the bitwise relations the class claims on one device
``scenarios``   IsoExec's 27B shapes; compared with the Hopper-written twin bundle when it is present
"""

from __future__ import annotations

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
    recs = corpus.oracle()
    ops = corpus.Operands()
    t = _Tally("B200 oracle (gemm)")
    n = entry_mm = entry_row = tp_checks = 0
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
        if S == recipe.ROW_LEAVES and K % (recipe.K_STEP * S) == 0:
            entry_row += 1
            root = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
            t.eq(side.row_parallel_node(a, w, S, root), r["out_ref_bf16"], f"{cid}:entry_row_parallel")
            for tp in corpus.TP_DEGREES:
                tp_checks += 1
                root32 = corpus.combine(corpus.rank_nodes(side, a, w, tp))
                t.eq(root32, r["out_ref_fp32"], f"{cid}:tp{tp}_root_fp32")
                t.eq(root32.to(torch.bfloat16), r["out_ref_bf16"], f"{cid}:tp{tp}_root_bf16")
        if progress is not None and n % 50 == 0:
            progress(f"  gemm oracle: {n} records, {t.checks} checks, {len(t.bad)} failed")
    return t.done(records=n, records_in_bundle=len(recs), entry_mm_records=entry_mm, entry_row_records=entry_row,
                  tp_emulations=tp_checks)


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
            else:
                t.eq(side.mm(a, w.t()), big, f"{tag}:entry_mm")
                t.eq(side.mm(a, w.t().contiguous()), big, f"{tag}:entry_mm_materialized_transpose")
    return t.done()


# ----------------------------------------------------------------------------- IsoExec scenarios (27B shapes)


def scenarios(side: Side, *, only=None) -> dict:
    """27B shapes under the class's rule: fast == reference, every TP degree's root == the one-device root, and
    (when the Hopper-written bundle is present) every hash == the bundle's."""
    t = _Tally("27B scenarios (gemm)")
    got = corpus.run_scenarios(side, only=only)
    for cid, rec in got.items():
        if rec["kind"] == "row":
            for tp in corpus.TP_DEGREES:
                t.eq(rec[f"tp{tp}_root_bf16"], rec["out_bf16"], f"{cid}:tp{tp}_root")
    # the reference on the smaller cases (the mma.sync reference is slow at lm_head size)
    for sid, kind, N, K, ms in corpus.SCENARIOS:
        if (only and only not in sid) or N > 40000:
            continue
        a_full, w = corpus.scenario_operands(N, K, max(ms))
        for M in ms:
            S = recipe.column_segments(K) if kind == "column" else recipe.row_segments(K)
            t.eq(side.reference(a_full[:M], w, torch.bfloat16, segments=S), got[f"{sid}_m{M}"]["out_bf16"],
                 f"{sid}_m{M}:reference")
    bundle = corpus.twin_bundle()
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


__all__ = ["Failures", "invariance", "oracle", "scenarios"]
