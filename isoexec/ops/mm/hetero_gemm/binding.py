"""Torch-facing glue over the vendored GEMM kernels, shared by both sides of the heterogeneous class.

Everything here is ownership (which kernel serves a call, padding of an unaligned N, where the output lives):
the numerical program is the vendored sources' and ``ops/mm/hetero_recipe`` names the S each call runs.
The glue is upstream ``kernels/gemm/api.py`` restated against IsoExec's build cache and conventions; it adds
caller-owned outputs (pik stages a rank's node in transport memory) and refuses instead of asserting.

``Side("sm90")`` is ``mm_sm90_100``'s, ``Side("sm100")`` is ``mm_sm100_90``'s. Nothing builds on import.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from isoexec.ops import _hetero_build as hb
from isoexec.ops.mm import hetero_recipe as recipe
from isoexec.ops.mm.hetero_gemm import TREE, plans, plans_sm100

#: sm90 wgmma GEMM: the binding plus one translation unit per tile configuration (parallel build).
SM90_SOURCES = ("gemm/sm90/binding.cu", *(f"gemm/sm90/cfg_{i}.cu" for i in range(14)))
SM100_SOURCES = ("gemm/sm100/gemm_sm100.cu",)
DECODE_SOURCES = ("gemm/decode/decode_gemm.cu",)
REFERENCE_SOURCES = ("gemm/reference/ref_gemm.cu",)

#: IsoExec-owned launch plans of the Hopper side (``csrc/``): the vendored ``Gemm<>`` template with three parked
#: tree levels, so S <= 8 segments are one launch (upstream's binding splits K into an FP32 workspace + combine).
CSRC = TREE / "csrc"
SM90_PLAN_SOURCES = ("plan_sm90.cu", *(f"plan_cfg_{i}.cu" for i in (20, 21, 22, 23)))

#: The plain SM90 family's GEMM kernel, vendored at one commit (``csrc/mm_sm90/SOURCES.json``): a Hopper-side launch
#: plan for S = 1 (``plans.py`` kind ``m<cfg>``). Built from the copy, so the family's later changes cannot move
#: the class's bits; ``ops/mm/mm_sm90`` itself is never loaded here.
FAMILY = CSRC / "mm_sm90"
FAMILY_FLAGS = ("-DNDEBUG", "-Xptxas=-warn-spills", "-DCUTLASS_ENABLE_GDC_FOR_SM90")
#: IsoExec-owned FP32-node builds of family tiles the family's table has with a bf16 root only (``f<id>`` plans):
#: the vendored template unchanged, ElementD = float.
FAMILY_F32_SOURCE = "plan_family_f32.cu"

#: IsoExec-owned launch plans of the Blackwell side (``csrc/sm100``): the vendored tcgen05 kernel's program with
#: wave-fitting tile widths, short-A stages for a short M, a register-resident epilogue, more (tile, pairing, stage)
#: instantiations and programmatic dependent launch. Outside kernels/ like the Hopper side's plans: ownership, not
#: recipe (``plans_sm100.py``).
SM100_PLAN_DIR = CSRC / "sm100"
SM100_PLAN_SOURCES = ("plan_sm100.cu", "plan_sm100_c1.cu", "plan_sm100_c1k.cu", "plan_sm100_c2.cu", "plan_sm100_c1s.cu")


#: The decode kernel with programmatic dependent launch, the Blackwell side's own launch of it (``plans_sm100`` kind
#: ``dec``): ``csrc/sm100/decode_sm100.cu`` is ``derive_decode_sm100`` of the vendored ``kernels/gemm/decode`` source --
#: the same program; the kernel waits on ``griddepcontrol`` before its first global access and is launched with
#: programmatic stream serialization, so its prologue overlaps the previous kernel's tail. The test suite checks the
#: copy is exactly the derivation of the vendored file.
DECODE_SM100_SOURCE = "decode_sm100.cu"
#: The owned segment-fused decode GEMM (one CTA runs all S segment chains of its tile, tree in shared memory).
SEGDEC_SM100_SOURCE = "segdec_sm100.cu"
LITE_SM100_SOURCE = "lite_sm100.cu"
DECODE_SM100_HUNKS = (
    ("// hetero_gemm_chain_v1 (kernels/RECIPE.md §1) decode path",
     "// IsoExec-owned sm_100a launch of the vendored decode kernel (kernels/gemm/decode/decode_gemm.cu): this file is\n"
     "// binding.derive_decode_sm100 of that source and differs from it only by programmatic dependent launch (the\n"
     "// griddepcontrol pair below and cudaLaunchKernelEx with programmatic stream serialization). Ownership only.\n"
     "//\n"
     "// hetero_gemm_chain_v1 (kernels/RECIPE.md §1) decode path"),
    ('#include "../segtree.cuh"', '#include "segtree.cuh"'),
    ("    cutlass::arch::fence_barrier_init();\n  }\n  __syncthreads();\n",
     "    cutlass::arch::fence_barrier_init();\n  }\n  __syncthreads();\n"
     "  // PDL: everything above touched shared memory only; the previous grid's writes are visible from here on\n"
     "  asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n"
     "  asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\");\n"),
    ("    kernel<<<grid, 32 * (WARPS + 1), smem, st>>>(p, out.data_ptr(), am, bm);",
     "    cudaLaunchConfig_t cfg{};\n"
     "    cfg.gridDim = grid;\n"
     "    cfg.blockDim = dim3(32 * (WARPS + 1));\n"
     "    cfg.dynamicSmemBytes = smem;\n"
     "    cfg.stream = st;\n"
     "    cudaLaunchAttribute attr[1];\n"
     "    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n"
     "    attr[0].val.programmaticStreamSerializationAllowed = 1;\n"
     "    cfg.attrs = attr;\n"
     "    cfg.numAttrs = 1;\n"
     "    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p, out.data_ptr(), am, bm));"),
)


def derive_decode_sm100(vendored: str) -> str:
    """``csrc/sm100/decode_sm100.cu`` from the vendored decode source: each hunk replaces exactly one passage."""
    for old, new in DECODE_SM100_HUNKS:
        if vendored.count(old) != 1:
            raise ValueError(f"decode_sm100 hunk does not match the vendored source once: {old[:60]!r}")
        vendored = vendored.replace(old, new)
    return vendored


def sm100_plan_digest() -> str:
    """Digest of every file under ``csrc/sm100`` (headers included): the build key of ``Side.sm100_plan_ext``."""
    import hashlib

    h = hashlib.sha256()
    for p in sorted(SM100_PLAN_DIR.iterdir()):
        if p.is_file():
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


@lru_cache(None)
def family_manifest() -> dict:
    import json

    return json.loads((FAMILY / "SOURCES.json").read_text())


def verify_family() -> list[str]:
    """Vendored family files whose bytes differ from the manifest, plus unlisted files (as ``hb.verify_tree``)."""
    import hashlib

    listed = {rec["file"]: rec["sha256"] for rec in family_manifest()["files"]}
    bad = [f for f, want in sorted(listed.items())
           if not (FAMILY / f).is_file() or hashlib.sha256((FAMILY / f).read_bytes()).hexdigest() != want]
    on_disk = {p.name for p in FAMILY.iterdir() if p.is_file() and p.name != "SOURCES.json"}
    return bad + sorted(f"unlisted:{f}" for f in on_disk - set(listed))


def family_digest() -> str:
    """Digest of the vendored family sources (headers included): the build key of ``Side.family_ext``."""
    import hashlib

    h = hashlib.sha256()
    for rec in sorted(family_manifest()["files"], key=lambda r: r["file"]):
        h.update(f"{rec['file']}:{rec['sha256']}\n".encode())
    return h.hexdigest()[:12]


#: Largest M the shared mma.sync decode kernel serves under ``path="auto"`` (upstream ``DECODE_MAX_M``, both
#: arches). Ownership only: both kernels compute the same chains and the same tree.
DECODE_MAX_M = 32


class UnsupportedGemm(ValueError):
    """The recipe does not express this GEMM (dtype, rank, K alignment, strides)."""


@lru_cache(None)
def _column_segments(K: int) -> int:
    """``recipe.column_segments`` (the schedule policy at d_max = 1), once per K: not on the per-call path."""
    return recipe.column_segments(K)


class Side:
    """The kernels of one device arch (``"sm90"`` or ``"sm100"``)."""

    def __init__(self, arch: str):
        if arch not in hb.ARCHS:
            raise ValueError(f"hetero GEMM has kernels for {sorted(hb.ARCHS)}, not {arch!r}")
        self.arch = arch

    # ------------------------------------------------------------------ extensions (lazy, cached)
    @lru_cache(None)
    def arch_ext(self):
        """wgmma (sm90) / tcgen05 (sm100) GEMM."""
        if self.arch == "sm90":
            return hb.build("gemm_wgmma", "sm90", TREE, SM90_SOURCES, include_dirs=("gemm/sm90",),
                            extra_cuda_flags=("-DNDEBUG", "-Xptxas=-warn-spills"))
        return hb.build("gemm_tcgen05", "sm100", TREE, SM100_SOURCES, extra_cuda_flags=("-Xptxas=-warn-spills",))

    @lru_cache(None)
    def plan_ext(self):
        """Owned one-launch plans for S in (2, 4, 8) (sm90 only; ownership, not recipe)."""
        if self.arch != "sm90":
            raise ValueError("owned launch plans exist for the sm90 side only")
        return hb.build("gemm_plans", "sm90", TREE, (), include_dirs=("gemm/sm90",),
                        extra_cuda_flags=("-DNDEBUG", "-Xptxas=-warn-spills"),
                        owned=tuple(CSRC / f for f in SM90_PLAN_SOURCES))

    @lru_cache(None)
    def family_ext(self):
        """The vendored plain-SM90-family kernel (sm90 only; a launch plan for S = 1, not recipe)."""
        if self.arch != "sm90":
            raise ValueError("the vendored SM90 family kernel is a launch plan of the sm90 side only")
        bad = verify_family()
        if bad:
            raise RuntimeError(f"{FAMILY}: vendored family kernel files differ from SOURCES.json: {bad[:8]} "
                               f"(re-vendor at a commit instead of editing)")
        return hb.build(f"gemm_family_{family_digest()}", "sm90", TREE, (), extra_cuda_flags=FAMILY_FLAGS,
                        owned=tuple(FAMILY / f for f in family_manifest()["build"]["sources"]))

    @lru_cache(None)
    def family_f32_ext(self):
        """IsoExec-owned FP32-node builds of vendored-family tiles (``csrc/plan_family_f32.cu``; sm90 only)."""
        if self.arch != "sm90":
            raise ValueError("the vendored SM90 family kernel is a launch plan of the sm90 side only")
        bad = verify_family()
        if bad:
            raise RuntimeError(f"{FAMILY}: vendored family kernel files differ from SOURCES.json: {bad[:8]}")
        return hb.build(f"gemm_family_f32_{family_digest()}", "sm90", TREE, (), extra_cuda_flags=FAMILY_FLAGS,
                        owned=(CSRC / FAMILY_F32_SOURCE,))

    @lru_cache(None)
    def sm100_plan_ext(self):
        """IsoExec-owned launch plans of the Blackwell side (``csrc/sm100``; sm100 only; ownership, not recipe)."""
        if self.arch != "sm100":
            raise ValueError("the owned tcgen05 launch plans are the sm100 side's")
        return hb.build(f"gemm_plans_sm100_{sm100_plan_digest()}", "sm100", TREE, (), include_dirs=("gemm",),
                        extra_cuda_flags=("-Xptxas=-warn-spills",),
                        owned=tuple(SM100_PLAN_DIR / f for f in SM100_PLAN_SOURCES))

    @lru_cache(None)
    def decode_sm100_ext(self):
        """The decode kernel with programmatic dependent launch (``csrc/sm100/decode_sm100.cu``; sm100 only)."""
        if self.arch != "sm100":
            raise ValueError("the PDL decode launch is the sm100 side's")
        return hb.build(f"gemm_decode_sm100_{sm100_plan_digest()}", "sm100", TREE, (), include_dirs=("gemm",),
                        extra_cuda_flags=("-Xptxas=-warn-spills",), owned=(SM100_PLAN_DIR / DECODE_SM100_SOURCE,))

    @lru_cache(None)
    def segdec_sm100_ext(self):
        """The segment-fused mma.sync decode GEMM (``csrc/sm100/segdec_sm100.cu``; sm100 only): explicit tiles, and
        for S in {2, 4} one CTA per output tile running every segment chain, the tree evaluated in shared memory."""
        if self.arch != "sm100":
            raise ValueError("the segment-fused decode launch is the sm100 side's")
        return hb.build(f"gemm_segdec_sm100_{sm100_plan_digest()}", "sm100", TREE, (), include_dirs=("gemm",),
                        extra_cuda_flags=("-Xptxas=-warn-spills",), owned=(SM100_PLAN_DIR / SEGDEC_SM100_SOURCE,))

    @lru_cache(None)
    def lite_sm100_ext(self):
        """The light tcgen05 launch (``csrc/sm100/lite_sm100.cuh``; sm100 only): 6 warps, <= 128 registers, one
        output tile per CTA, the segments of a tile optionally spread over a cluster (tree through DSMEM)."""
        if self.arch != "sm100":
            raise ValueError("the light tcgen05 launch is the sm100 side's")
        return hb.build(f"gemm_lite_sm100_{sm100_plan_digest()}", "sm100", TREE, (), include_dirs=("gemm",),
                        extra_cuda_flags=("-Xptxas=-warn-spills",), owned=(SM100_PLAN_DIR / LITE_SM100_SOURCE,))

    @lru_cache(None)
    def decode_ext(self):
        """mma.sync decode GEMM: one source, built for this side's arch."""
        return hb.build("gemm_decode", self.arch, TREE, DECODE_SOURCES, extra_cuda_flags=("-Xptxas=-warn-spills",))

    @lru_cache(None)
    def reference_ext(self):
        """mma.sync K16-chain reference (the oracle): one source, built for this side's arch."""
        return hb.build("gemm_reference", self.arch, TREE, REFERENCE_SOURCES)

    def build_all(self) -> dict[str, str]:
        """Compile and load every extension of this side; ``{name: shared object path}``. Needs no GPU."""
        return {"arch": hb.built_from(self.arch_ext()), "decode": hb.built_from(self.decode_ext()),
                "reference": hb.built_from(self.reference_ext())}

    def build_plans(self) -> str:
        """Compile and load the IsoExec-owned launch plans of this side (sm90); the shared object path."""
        return hb.built_from(self.plan_ext())

    def build_family(self) -> str:
        """Compile and load the vendored SM90 family kernel of this side (sm90); the shared object path."""
        return hb.built_from(self.family_ext())

    def build_family_f32(self) -> str:
        """Compile and load the owned FP32-node tiles over the vendored family template; the shared object path."""
        return hb.built_from(self.family_f32_ext())

    def require_device(self, device=None) -> None:
        from isoexec.core.arch import _arch_tag

        got = _arch_tag(*torch.cuda.get_device_capability(device))
        if got != self.arch:
            raise RuntimeError(f"the {self.arch} side of the heterogeneous GEMM cannot run on a {got} device")

    # ------------------------------------------------------------------ calls
    def reference(self, a: torch.Tensor, w: torch.Tensor, out_dtype=torch.bfloat16, *, segments: int) -> torch.Tensor:
        """The oracle: S independent mma.sync K16 chains and the level-order tree."""
        check_operands(a, w, segments)
        a, w = a.contiguous(), w.contiguous()
        out = torch.empty((a.shape[0], w.shape[0]), dtype=out_dtype, device=a.device)
        self.reference_ext().gemm(a, w, out, int(segments))
        return out

    def gemm(self, a: torch.Tensor, w: torch.Tensor, out_dtype=torch.bfloat16, *, segments: int, path: str = "auto",
             out: torch.Tensor | None = None, **knobs) -> torch.Tensor:
        """``a[M, K] @ w[N, K]^T`` with S = ``segments`` (bf16: one RNE at the root; fp32: the raw root).

        ``path``: ``auto`` (the side's plan table, then the decode kernel for M <= DECODE_MAX_M, else the arch
        kernel), ``decode``, ``arch`` or ``plan`` (``plan=<plan string>`` of the side's table).
        ``knobs`` are upstream's tile overrides (ownership only; tests). ``out``: a caller-owned contiguous
        ``[M, N]`` buffer of ``out_dtype`` (written in place).
        """
        check_operands(a, w, segments)
        a, w = _aligned(a), _aligned(w)
        M, K = a.shape
        N = w.shape[0]
        S = int(segments)
        if out is not None and (out.dtype != out_dtype or tuple(out.shape) != (M, N) or not out.is_contiguous()):
            raise UnsupportedGemm(f"hetero GEMM writes a contiguous [{M}, {N}] {out_dtype} buffer")
        if M == 0 or N == 0:
            return out if out is not None else torch.empty((M, N), dtype=out_dtype, device=a.device)
        if path not in ("auto", "decode", "arch", "plan"):
            raise ValueError(f"path must be auto, decode, arch or plan (got {path!r})")
        if self.arch == "sm90" and (path == "plan" or (path == "auto" and not knobs and M > DECODE_MAX_M)):
            # Hopper ownership table (plans.py): which kernel variant and launch geometry serve this shape.
            plan = knobs.get("plan") if path == "plan" else plans.pick(M, N, K, S, out_dtype == torch.float32)
            if plan is not None:
                if out is None:
                    out = torch.empty((M, N), dtype=out_dtype, device=a.device)
                if plans.run(self, plan, a, w, out, S):
                    return out
        if self.arch == "sm100" and (path == "plan" or (path == "auto" and not knobs)):
            # Blackwell ownership table (plans_sm100.py): the owned tcgen05 launches and the PDL decode launch.
            plan = knobs.get("plan") if path == "plan" else plans_sm100.pick(M, N, K, S, out_dtype == torch.float32)
            if plan is not None:
                if out is None:
                    out = torch.empty((M, N), dtype=out_dtype, device=a.device)
                if plans_sm100.run(self, plan, a, w, out, S):
                    return out
        if path == "decode" or (path == "auto" and M <= DECODE_MAX_M):
            if out is None:
                out = torch.empty((M, N), dtype=out_dtype, device=a.device)
            self.decode_ext().gemm(a, w, out, knobs.get("mt", 0), knobs.get("bn", 0), knobs.get("j", 0), S)
            return out
        if self.arch == "sm100":
            if out is None:
                out = torch.empty((M, N), dtype=out_dtype, device=a.device)
            self.arch_ext().gemm(a, w, out, knobs.get("tile", 0), knobs.get("cl", 0), knobs.get("grid", 0),
                                 knobs.get("group", 0), knobs.get("ka", 0), S, knobs.get("splits", 0))
            return out
        # sm90: CUTLASS's TMA epilogue needs a 16-byte output row pitch and refuses an unaligned N. Output column
        # j reads only W row j, so an unaligned N is two launches into one aligned buffer: the aligned prefix of
        # W as it is (a view), and the last N % align columns against a zero-padded 8-row tail of W. (Upstream's
        # api.gemm pads the WHOLE of W per call -- a 21 MB copy for the 27B GDN in-proj at column TP 8,
        # N = 2060: 72 us against 13 us for the aligned neighbour at M = 64.) Rare shapes only; same chains.
        align = 8 if out_dtype == torch.bfloat16 else 4
        n_pad = -(-N // align) * align
        args = (knobs.get("cfg", -1), knobs.get("swizzle", 0), knobs.get("raster", 0), S, knobs.get("splits", 0))
        if n_pad != N:
            n0 = N - N % align
            buf = torch.empty((M, n_pad), dtype=out_dtype, device=a.device)
            if n0:
                self.arch_ext().gemm(a, w[:n0], buf, n0, *args)
            w_tail = torch.zeros((align, K), dtype=w.dtype, device=w.device)
            w_tail[:N - n0] = w[n0:]
            tail = torch.empty((M, align), dtype=out_dtype, device=a.device)
            self.arch_ext().gemm(a, w_tail, tail, align, -1, 0, 0, S, 0)
            buf[:, n0:] = tail
            if out is None:
                return buf[:, :N].contiguous()
            out.copy_(buf[:, :N])
            return out
        if out is None:
            out = torch.empty((M, N), dtype=out_dtype, device=a.device)
        self.arch_ext().gemm(a, w, out, N, *args)
        return out

    # ------------------------------------------------------------------ recipe entry points
    @lru_cache(maxsize=8192)
    def _fast(self, M: int, N: int, K: int, S: int, f32: bool):
        """The launch ``gemm(path="auto")`` makes for this shape, as one prevalidated callable ``fn(a, w, out)``
        (None: take ``gemm``, which pads, refuses and explains). Host cost only: a decode-batch rank node is a
        ~5 us kernel, and ``gemm``'s per-call checks, plan lookup and argument plumbing were as much again."""
        if self.arch not in ("sm90", "sm100") or M <= 0 or N <= 0 or N % (4 if f32 else 8) or K <= 0 \
                or K % recipe.K_ALIGN:
            return None
        if S < 1 or S & (S - 1) or S > recipe.MAX_SEGMENTS or (S > 1 and K % (recipe.K_STEP * S)):
            return None
        if self.arch == "sm100":
            plan = plans_sm100.pick(M, N, K, S, f32)
            fn = plans_sm100.launcher(self, plan, M, S) if plan is not None else None
            if fn is not None:
                return fn
            if M <= DECODE_MAX_M:  # the vendored path, as gemm(path="auto") takes it
                dec = self.decode_ext().gemm
                return lambda a, w, out: dec(a, w, out, 0, 0, 0, S)
            arch = self.arch_ext().gemm
            return lambda a, w, out: arch(a, w, out, 0, 0, 0, 0, 0, S, 0)
        if M <= DECODE_MAX_M:
            dec = self.decode_ext().gemm
            return lambda a, w, out: dec(a, w, out, 0, 0, 0, S)
        ext = self.arch_ext()
        plan = plans.pick(M, N, K, S, f32)
        kind, *args = plans.parse(plan) if plan is not None else ("auto",)
        if kind == "owned" and plans.owned_ok(K, S):
            run, (pid, swizzle, raster) = self.plan_ext().run, args
            return lambda a, w, out: run(a, w, out, pid, S, swizzle, raster)
        if kind == "dec":
            dec = self.decode_ext().gemm
            return lambda a, w, out: dec(a, w, out, 0, 0, 0, S)
        if kind == "family" and plans.family_ok(N, K, S, f32):
            run, (cid, swizzle, raster), MN, auto = self.family_ext().run, args, M * N, ext.gemm

            def family(a, w, out):
                try:
                    run(cid, a, w, out, M, N, K, 1, N, K, K, MN, 0, False, 0, swizzle, raster)
                except RuntimeError as exc:  # a tile that does not take this M (the table interpolates over M)
                    if plans.FAMILY_REFUSAL not in str(exc):
                        raise
                    auto(a, w, out, N, -1, 0, 0, S, 0)

            return family
        if kind == "family_f32" and f32 and plans.family_ok(N, K, S, True):
            run, (tid, swizzle, raster), auto = self.family_f32_ext().run, args, ext.gemm

            def family_f32(a, w, out):
                try:
                    run(tid, a, w, out, M, N, K, swizzle, raster)
                except RuntimeError as exc:
                    if plans.FAMILY_REFUSAL not in str(exc):
                        raise
                    auto(a, w, out, N, -1, 0, 0, S, 0)

            return family_f32
        cfg, splits, swizzle, raster = args if kind == "vendored" else (-1, 0, 0, 0)
        if kind == "vendored" and splits and ext.config_cannot(cfg, K, S, splits):
            cfg, splits, swizzle, raster = -1, 0, 0, 0
        gemm = ext.gemm
        return lambda a, w, out: gemm(a, w, out, N, cfg, swizzle, raster, S, splits)

    def mm(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """``matmul_persistent`` convention: ``a[M, K] @ b[K, N]`` with ``b = W.t()``; an unsharded K axis."""
        w = b.t()
        if (a.dtype is torch.bfloat16 and w.dtype is torch.bfloat16 and a.dim() == 2 and w.dim() == 2 and a.is_cuda
                and w.is_cuda and a.is_contiguous() and w.is_contiguous() and a.shape[1] == w.shape[1]):
            M, K = a.shape
            N = w.shape[0]
            fn = self._fast(M, N, K, _column_segments(K), False)
            if fn is not None:
                out = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
                fn(a, w, out)
                return out
        return self.gemm(a, w, torch.bfloat16, segments=_column_segments(a.shape[1]))

    def row_parallel_node(self, x: torch.Tensor, w: torch.Tensor, m: int, out: torch.Tensor, *,
                          leaves: int | None = None) -> torch.Tensor:
        """One rank's part of a row-parallel GEMM: the subtree over its ``m`` adjacent segments of ``x[M, K_local]
        @ w[N, K_local]^T``, written to ``out``.

        ``leaves``: the segments of the whole tree, ``recipe.row_segments(K_global, d_max)`` for the deployment's
        declared d_max (default: the default declaration's, ``recipe.ROW_LEAVES``).
        ``out`` fp32: the raw FP32 subtree root (the node a cross-rank tree consumes; at m == 1 the segment's
        accumulator). ``out`` bf16: the root rounded once -- legal only when this rank holds the whole tree
        (m == leaves, i.e. TP 1).
        """
        K_local = x.shape[1]
        leaves = recipe.ROW_LEAVES if leaves is None else int(leaves)
        if m < 1 or m & (m - 1) or (m > 1 and K_local % (recipe.K_STEP * m)) or (m == 1 and leaves > 1 and K_local % recipe.K_STEP):
            raise UnsupportedGemm(f"hetero GEMM: {m} segments do not cut K_local = {K_local} into whole K{recipe.K_STEP} steps")
        if out.dtype == torch.bfloat16 and m != leaves:
            raise UnsupportedGemm(
                f"hetero GEMM: a rank holding {m} of {leaves} row-parallel segments emits an FP32 node; "
                f"rounding below the root would make the bits depend on the TP degree")
        if (x.dtype is torch.bfloat16 and w.dtype is torch.bfloat16 and w.dim() == 2 and x.is_cuda and w.is_cuda
                and x.is_contiguous() and w.is_contiguous() and out.is_contiguous() and w.shape[1] == K_local
                and (out.dtype is torch.float32 or out.dtype is torch.bfloat16)
                and out.shape == (x.shape[0], w.shape[0])):
            fn = self._fast(x.shape[0], w.shape[0], K_local, m, out.dtype is torch.float32)
            if fn is not None:
                fn(x, w, out)
                return out
        return self.gemm(x, w, out.dtype, segments=m, out=out)


def check_operands(a: torch.Tensor, w: torch.Tensor, segments: int) -> None:
    why = unsupported_reason(a, w, segments)
    if why is not None:
        raise UnsupportedGemm(f"hetero GEMM: {why}")


def unsupported_reason(a: torch.Tensor, w: torch.Tensor, segments: int = 1) -> str | None:
    """Why the recipe does not express ``a[M, K] @ w[N, K]^T`` at S = ``segments``; None if it does."""
    if a.dtype is not torch.bfloat16 or w.dtype is not torch.bfloat16:
        return f"bf16 operands required (got {a.dtype}, {w.dtype})"
    if a.dim() != 2 or w.dim() != 2 or a.shape[1] != w.shape[1]:
        return f"a [M, K] and w [N, K] required (got {tuple(a.shape)}, {tuple(w.shape)})"
    if not (a.is_cuda and w.is_cuda):
        return "CUDA operands required"
    K = a.shape[1]
    if K <= 0 or K % recipe.K_ALIGN:
        return f"K % {recipe.K_ALIGN} == 0 required (K = {K})"
    S = int(segments)
    if S < 1 or S & (S - 1) or S > recipe.MAX_SEGMENTS:
        return f"S must be a power of two <= {recipe.MAX_SEGMENTS} (got {S})"
    if S > 1 and K % (recipe.K_STEP * S):
        return f"S = {S} needs K % ({recipe.K_STEP} S) == 0 (K = {K})"
    return None


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """``t`` as upstream's ``api.gemm`` hands it to the kernels: contiguous (a no-op for the weights and
    activations of a model; a row-parallel K shard sliced out of a full weight is copied)."""
    return t.contiguous()


@lru_cache(None)
def side(arch: str) -> Side:
    return Side(arch)


__all__ = ["DECODE_MAX_M", "Side", "UnsupportedGemm", "check_operands", "side", "unsupported_reason"]
