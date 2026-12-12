"""Shape record and row sweep for the vendored DeepGEMM JIT, so a prebuilt cache holds EVERY kernel a run can need.

The vendored kernels are JIT-compiled per (shape, launch configuration), and the configuration is chosen per call
from the row count M (tile sizes, swap-AB, cluster): which kernels a run compiles depends on which M its scheduler
happens to produce, so a cache filled by one run can miss a kernel another run of the same model needs (e.g.
``bhr_hdr_bhd`` at a decode row count the recording run never formed). The weight shapes are fixed by the model and
layout; only M varies. Hence:

- ``note(kind, ...)``: every IsoExec entry point to a DeepGEMM GEMM records its static signature (weight shape,
  segment / leaf count, grad or inference mode) ONCE per process into ``$ISOEXEC_PREBUILT_DIR/dg-shapes.jsonl``
  while a prebuilt cache is being recorded (``ISOEXEC_PREBUILT_DIR`` set, neither ``ISOEXEC_PREBUILT_ONLY`` nor
  ``ISOEXEC_DG_JIT_SEAL``). Otherwise it is one boolean test.
- ``sweep(root, max_m)``: on a GPU, calls the same entry point for every recorded signature at every M in
  ``1..max_m`` on zero operands, so every configuration the heuristics can pick is compiled into the cache.

Values never matter (zeros); the entry points are the production ones, so their launch policy (shape table, swap-AB
policy, early launch under inference mode) is exactly what a run uses. MegaMoE compiles its own geometries at
placement (``moe/deepseek_v41_sm100/mega.warm``) and is not swept here.
"""
from __future__ import annotations

import json
import os

_STATE = {"on": None, "seen": set()}


def _recording() -> bool:
    if _STATE["on"] is None:
        _STATE["on"] = (bool(os.environ.get("ISOEXEC_PREBUILT_DIR")) and os.environ.get("ISOEXEC_PREBUILT_ONLY") != "1"
                        and not os.environ.get("ISOEXEC_DG_JIT_SEAL"))
    return _STATE["on"]


def note(kind: str, **dims) -> None:
    """Record one DeepGEMM call signature (no tensors: shapes, dtypes and switches only)."""
    if not _recording():
        return
    import torch

    dims["inference"] = bool(torch.is_inference_mode_enabled())
    key = (kind, tuple(sorted(dims.items())))
    if key in _STATE["seen"]:
        return
    _STATE["seen"].add(key)
    path = os.path.join(os.environ["ISOEXEC_PREBUILT_DIR"], "dg-shapes.jsonl")
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as f:                     # one short line per write: O_APPEND keeps lines whole
            f.write(json.dumps({"kind": kind, **dims}, sort_keys=True) + "\n")
    except OSError:
        pass


def shapes(root) -> list[dict]:
    path = os.path.join(str(root), "dg-shapes.jsonl")
    if not os.path.exists(path):
        return []
    rows = {json.dumps(json.loads(line), sort_keys=True) for line in open(path) if line.strip()}
    return [json.loads(r) for r in sorted(rows)]


def _call(row: dict, m: int, pool: dict, device):
    import torch

    def zeros(*shape, dtype=torch.bfloat16):
        key = (shape[1:], dtype)
        need = shape[0]
        buf = pool.get(key)
        if buf is None or buf.shape[0] < need:
            buf = pool[key] = torch.zeros((need, *shape[1:]), dtype=dtype, device=device)
        return buf[:need]

    kind = row["kind"]
    if kind == "gemm":
        from .bf16 import _gemm
        _gemm(zeros(m, row["k"]), zeros(row["n"], row["k"]))
    elif kind == "bhr":
        from .ops import bf16_grouped_bhr_hdr_bhd
        g, r, d = row["g"], row["r"], row["d"]
        og = zeros(g * m, d).view(g, m, d)
        out = torch.empty((m, g, r), dtype=torch.bfloat16, device=device)
        bf16_grouped_bhr_hdr_bhd(og.permute(1, 0, 2), zeros(g * r, d).view(g, r, d), out)
    elif kind in ("seg_partials", "seg_linear", "seg_leaf"):
        from . import segtree
        x, w = zeros(m, row["k"]), zeros(row["n"], row["k"])
        if kind == "seg_partials":
            segtree.partials(x, w, row["segments"], noswap=row["noswap"],
                             single_n_tile=row.get("single_n_tile", False),
                             stable_weight=row.get("stable_weight", True))
        elif kind == "seg_linear":
            segtree.linear(x, w, row["segments"], out_dtype=getattr(torch, row["out_dtype"]), noswap=row["noswap"])
        else:
            segtree.leaf_linear(x, w, row["leaves"], out_dtype=getattr(torch, row["out_dtype"]),
                                mutable_weight=row.get("mutable_weight", False))
    elif kind == "gate":
        from isoexec.ops.moe.router_sm100.ops import route_mega
        e, h = row["e"], row["h"]
        kw = {k: row[k] for k in ("routing", "top_k", "n_group", "topk_group", "routed_scale", "num_shared",
                                  "num_split_k", "num_mma_ctas")}
        if row.get("renorm"):
            kw["renorm"] = row["renorm"]
        bias = torch.zeros(e, dtype=getattr(torch, row["bias"]), device=device) if row.get("bias") else None
        route_mega(zeros(m, h), zeros(e, h), expert_bias=bias, **kw)
    elif kind == "glm_fp8_proj":
        # GLM FP8 projection (mm/glm_fp8_sm100/ue8m0.py): the configuration depends on M
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0
        n, k = row["n"], row["k"]
        weight = pool.get("weight")
        if weight is None:
            exps = torch.zeros((n // 128, k // 128), dtype=torch.uint8, device=device)
            weight = pool["weight"] = ue8m0.Ue8m0Weight(torch.zeros((n, k), dtype=torch.float8_e4m3fn, device=device),
                                                        exps, ue8m0.pack_weight_scales(exps))
        a, sa = ue8m0.quantize(zeros(m, k))
        out = torch.empty((m, n), dtype=getattr(torch, row["dtype"]), device=device)
        ue8m0._dg().fp8_ue8m0_gemm_nt(a, sa, weight.codes, weight.scales, out, num_segments=row["segments"])
    elif kind == "glm_fp8_moe":
        # GLM FP8 expert program (moe/glm_checkpoint_sm100/ue8m0.py): M-independent; every token tile, once
        if m > 1:
            return
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0
        g, h, i = row["groups"], row["hidden"], row["inter"]
        gu_e = torch.zeros((g, 2 * i // 128, h // 128), dtype=torch.uint8, device=device)
        dn_e = torch.zeros((g, h // 128, i // 128), dtype=torch.uint8, device=device)
        gu = torch.zeros((g, 2 * i, h), dtype=torch.float8_e4m3fn, device=device)
        dn = torch.zeros((g, h, i), dtype=torch.float8_e4m3fn, device=device)
        if "gate_launch" in row:
            ends = torch.full((g,), 16, dtype=torch.int32, device=device)
            for name, weight, exps, seg in (("gate", gu, gu_e, row["gate_segments"]),
                                            ("down", dn, dn_e, row["down_segments"])):
                ctas, stages, indexed = row[name + "_launch"]
                _, n, k = weight.shape
                a, sa = ue8m0.quantize(zeros(16, k))
                out = torch.empty((16, n), dtype=torch.float32, device=device)
                ue8m0._dg().fp8_ue8m0_gemm_nt(a, sa, weight, ue8m0.pack_weight_scales(exps), out,
                                              num_segments=seg, grouped_layout=ends, m_alignment=16,
                                              ensure_zero_padding=False, cluster_ctas=ctas,
                                              pipeline_stages=stages, indexed_groups=indexed)
            return
        lids = (torch.arange(5, device=device) % g).long()
        for alignment in (16, 32, 64, 128):
            ue8m0._dg().glm_fp8_expert_rows(zeros(5, h), None, lids, gu, ue8m0.pack_weight_scales(gu_e), dn,
                                            ue8m0.pack_weight_scales(dn_e), alignment, row["gate_segments"],
                                            row["down_segments"], row["zero_padding"])
    elif kind == "glm_fp8_moe_bwd":
        # backward of the GLM FP8 expert program: the forward's grouped kernel at the backward tile, the m-grouped BF16
        # dgrad (row-count independent) and the k-grouped BF16 wgrad, whose launch configuration is a function of a
        # BUCKET on a fixed ladder (glm_bf16_wgrad_bucket): every ladder value is called here, for both gradient
        # dtypes and both weight shapes, so the set built is exactly the set any row count can reach.
        if m > 1:
            return
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0
        from isoexec.ops.moe.glm_checkpoint_sm100 import ue8m0 as moe
        g, h, i = row["groups"], row["hidden"], row["inter"]

        def weight(n, k):
            exps = torch.zeros((g, n // 128, k // 128), dtype=torch.uint8, device=device)
            return ue8m0.Ue8m0Weight(torch.zeros((g, n, k), dtype=torch.float8_e4m3fn, device=device), exps,
                                     ue8m0.pack_weight_scales(exps))
        packed = moe.PackedExperts(tuple(range(g)), weight(2 * i, h), weight(h, i))
        lids = (torch.arange(9, device=device) % g).long()
        dg = ue8m0._dg()
        layout = torch.full((g,), 128, dtype=torch.int32, device=device)
        layout[0] = 5                                              # psum ends: five rows in group 0, the rest empty
        for grad_dtype in (torch.float32, torch.bfloat16):         # FP32 masters / BF16 masters
            moe.expert_rows_backward(zeros(9, h), lids, torch.zeros((9, h), dtype=torch.float32, device=device), packed,
                                     grad_dtype=grad_dtype)
            for rows_m, rows_n in ((2 * i, h), (h, i)):            # d_gate_up [G, 2I, H], d_down [G, H, I]
                out = torch.empty((g, rows_m, rows_n), dtype=grad_dtype, device=device)
                for bucket in dg.glm_bf16_wgrad_buckets():
                    dg.glm_bf16_grouped_wgrad(zeros(128, rows_m), zeros(128, rows_n), out, layout, bucket)
                del out
    elif kind == "glm_fp8_combine":
        if m > 1:
            return
        from isoexec.ops.mm.glm_fp8_sm100 import ue8m0
        rows = torch.zeros((1, row["slots"]), dtype=torch.int32, device=device)
        # The kernel takes FP32 roots and route weights; an engine builds under vLLM's BF16 default dtype.
        ue8m0._dg().glm_fp8_combine(torch.zeros((1, row["width"]), dtype=torch.float32, device=device), rows,
                                    torch.zeros((1, row["top_k"]), dtype=torch.float32, device=device))
    else:
        raise ValueError(f"unknown DeepGEMM signature kind {kind!r}")


def sweep(root, max_m: int, *, max_m_grad: int | None = None, device=None, log=print) -> dict:
    """Call every recorded signature at M = 1..max_m (grad-mode signatures up to ``max_m_grad``, default max_m)."""
    import contextlib

    import torch

    device = device or torch.device("cuda", torch.cuda.current_device())
    rows = shapes(root)
    done = {}
    for row in rows:
        limit = max_m if row.get("inference") else (max_m_grad or max_m)
        mode = torch.inference_mode() if row.get("inference") else contextlib.nullcontext()
        pool: dict = {}
        with mode, torch.no_grad():
            for m in range(1, limit + 1):
                _call(row, m, pool, device)
        torch.cuda.synchronize(device)
        pool.clear()
        torch.cuda.empty_cache()           # outputs of every M otherwise pile up in the caching allocator
        done[json.dumps(row, sort_keys=True)] = limit
        log(f"[dg-sweep] {row} M=1..{limit}")
    return done


__all__ = ["note", "shapes", "sweep"]
