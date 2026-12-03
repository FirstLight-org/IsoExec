"""Portable inputs and hashes for the heterogeneous GEMM's batteries (both sides run the same module).

Two bundles live in ``oracle/``:

``b200_gemm_bitwise.json``  upstream's committed Blackwell run of its bitwise suite (reference and tcgen05 output
                            hashes per case). ``operands`` regenerates a case's inputs with upstream's generator
                            (the vendored ``common/corpus.py``) and checks them against the record's ``in_sha256``.
``h100_gemm_isoexec.json``  IsoExec's own scenarios -- the 27B model's GEMM shapes under the class's segment rule,
                            row-parallel TP shards included -- hashed on Hopper through ``mm_sm90_100``
                            (``python -m isoexec.ops.mm.hetero_gemm.corpus --write`` on an sm90 device). The
                            Blackwell side's battery compares its own results with it.
``h100_gemm_isoexec_cov27b.json``
                            the 27B deployment's coverage set (``COVERAGE``: column shards at TP 1 / 2 / 4, the
                            decode Ms of both decode tile heights, prefill Ms to 8192, row-parallel nodes at the
                            declared d_max 4), hashed on Hopper (``--write-coverage``). Until the Hopper side writes it
                            the Blackwell battery checks the set's own invariants and reports its records pending.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from functools import lru_cache

import numpy as np
import torch

from isoexec.ops import _hetero_build as hb
from isoexec.ops.mm import hetero_recipe as recipe
from isoexec.ops.mm.hetero_gemm import ORACLE, TREE

TWIN_BUNDLE = ORACLE.with_name("h100_gemm_isoexec.json")
DMAX_BUNDLE = ORACLE.with_name("h100_gemm_isoexec_dmax.json")
COVERAGE_BUNDLE = ORACLE.with_name("h100_gemm_isoexec_cov27b.json")


def vendored():
    """Upstream's ``common/corpus.py`` (PCG64 inputs with explicit bf16 rounding; SHA-256 of tensor bytes)."""
    return hb.vendored_module(TREE, "common/corpus.py")


def sha(t: torch.Tensor) -> str:
    return vendored().tensor_sha256(t)


@lru_cache(None)
def oracle() -> dict:
    return json.loads(ORACLE.read_text())["records"]


def seed_of(tag: str) -> int:
    return zlib.crc32(tag.encode())


class Operands:
    """Upstream ``gemm/suite.py::Operands``: A of a case = the first M rows of one ``(a_mmax, K)`` matrix per
    (K, kind); W per (N, K, kind) with scale 1/sqrt(K) (1 for ``wide``). Keeps one A and a few W alive."""

    def __init__(self, device="cuda"):
        self.device, self.a, self.w = device, (None, None, None), {}

    def get(self, M: int, N: int, K: int, kind: str, a_mmax: int):
        c = vendored()
        if self.a[0] != (K, kind, a_mmax):
            bits = c.bf16_bits((a_mmax, K), seed=seed_of(f"A|{K}|{kind}"), kind=kind)
            self.a = ((K, kind, a_mmax), c.to_torch_bf16(bits, self.device), bits)
            self.w.clear()
        if (N, K, kind) not in self.w:
            if len(self.w) >= 2:
                self.w.clear()
            bits = c.bf16_bits((N, K), seed=seed_of(f"B|{N}|{K}|{kind}"), kind=kind,
                               scale=1.0 / np.sqrt(K) if kind != "wide" else 1.0)
            self.w[(N, K, kind)] = (c.to_torch_bf16(bits, self.device), bits)
        w, w_bits = self.w[(N, K, kind)]
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.a[2][:M]).tobytes())
        h.update(np.ascontiguousarray(w_bits).tobytes())
        return self.a[1][:M], w, h.hexdigest()


def oracle_order() -> list[str]:
    """Record ids grouped so consecutive cases share A (and W)."""
    recs = oracle()
    return sorted(recs, key=lambda cid: (recs[cid]["K"], recs[cid]["kind"], recs[cid]["a_mmax"], recs[cid]["N"],
                                         -recs[cid]["M"], cid))


# ----------------------------------------------------------------------------- the cross-rank tree (reference)


def combine(nodes: list[torch.Tensor]) -> torch.Tensor:
    """The recipe's upper tree levels over per-rank FP32 nodes, in rank order: balanced, lower index left
    (``collectives/pik/plan.combine_order``), plain FP32 adds. Returns the FP32 root."""
    vals = [n.clone() for n in nodes]
    stride = 1
    while stride < len(vals):
        for i in range(0, len(vals), 2 * stride):
            vals[i] = vals[i] + vals[i + stride]
        stride *= 2
    return vals[0]


def rank_nodes(side, x: torch.Tensor, w: torch.Tensor, tp: int, d_max: int = recipe.DEFAULT_D_MAX) -> list[torch.Tensor]:
    """What each of ``tp`` ranks emits for a row-parallel weight: the FP32 subtree root over its K shard, under
    the schedule of a deployment that declares ``d_max``."""
    K = x.shape[1]
    m, _ = recipe.rank_segments(K, tp, d_max)
    shard = K // tp
    out = []
    for r in range(tp):
        node = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device)
        side.row_parallel_node(x[:, r * shard:(r + 1) * shard].contiguous(), w[:, r * shard:(r + 1) * shard].contiguous(),
                               m, node, leaves=recipe.row_segments(K, d_max))
        out.append(node)
    return out


# ----------------------------------------------------------------------------- IsoExec scenarios (27B shapes)

#: (id, kind, N, K, M list). ``column``: an unsharded K (S = 1). ``row``: a row-parallel weight (S = 8 over K).
SCENARIOS = (
    ("attn_qkvg_packed", "column", 14336, 5120, (1, 64, 256, 1024)),
    ("gdn_in_proj_packed", "column", 16480, 5120, (1, 64, 256, 1024)),
    ("mlp_gate", "column", 17408, 5120, (1, 64, 256, 1024)),
    ("mlp_gate_up_packed", "column", 34816, 5120, (1, 64, 256, 1024)),
    ("lm_head", "column", 248320, 5120, (1, 64)),
    ("attn_o", "row", 5120, 6144, (1, 64, 256, 1024)),
    ("mlp_down", "row", 5120, 17408, (1, 64, 256, 1024)),
)
TP_DEGREES = (1, 2, 4, 8)
#: Declared d_max values of the row-parallel schedule (``recipe.schedule(K, d_max)``). 8 is the default
#: declaration and keeps the record ids of the first bundle; the others are ``<scenario>_d<d_max>_m<M>``.
D_MAXES = (1, 2, 4, 8, 16)


def tp_degrees(d_max: int) -> tuple[int, ...]:
    return tuple(tp for tp in (*TP_DEGREES, 16) if tp <= d_max)


def scenario_operands(N: int, K: int, m_max: int, device="cuda"):
    c = vendored()
    a = c.to_torch_bf16(c.bf16_bits((m_max, K), seed=seed_of(f"iso-A|{K}"), kind="normal"), device)
    w = c.to_torch_bf16(c.bf16_bits((N, K), seed=seed_of(f"iso-B|{N}|{K}"), kind="normal", scale=1.0 / np.sqrt(K)), device)
    return a, w


def run_scenarios(side, only=None, d_maxes=(recipe.DEFAULT_D_MAX,)) -> dict:
    """``{case id: hashes}`` of every scenario on ``side`` (an ``hetero_gemm.binding.Side``).

    ``d_maxes``: the declared d_max values of the row-parallel schedule to run. The default declaration gives
    the first bundle's records (column scenarios included); another d_max gives ``<scenario>_d<d_max>_m<M>``."""
    out = {}
    for sid, kind, N, K, ms in SCENARIOS:
        if only and only not in sid:
            continue
        a_full, w = scenario_operands(N, K, max(ms))
        for M in ms:
            a = a_full[:M]
            rec = {"kind": kind, "M": M, "N": N, "K": K}
            if kind == "column":
                if recipe.DEFAULT_D_MAX not in d_maxes:
                    continue
                rec["S"] = recipe.column_segments(K)
                rec["out_bf16"] = sha(side.mm(a, w.t()))
            else:
                for d_max in d_maxes:
                    drec = dict(rec, S=recipe.row_segments(K, d_max), d_max=d_max)
                    root = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
                    side.row_parallel_node(a, w, drec["S"], root, leaves=drec["S"])
                    drec["out_bf16"] = sha(root)
                    for tp in tp_degrees(d_max):
                        nodes = rank_nodes(side, a, w, tp, d_max)
                        drec[f"tp{tp}_nodes_fp32"] = sha(torch.stack(nodes))
                        drec[f"tp{tp}_root_bf16"] = sha(combine(nodes).to(torch.bfloat16))
                    if d_max == recipe.DEFAULT_D_MAX:
                        del drec["d_max"]  # the first bundle's records, byte for byte
                        out[f"{sid}_m{M}"] = drec
                    else:
                        out[f"{sid}_d{d_max}_m{M}"] = drec
                continue
            out[f"{sid}_m{M}"] = rec
        del a_full, w
        torch.cuda.empty_cache()
    return out


OTHER_D_MAXES = tuple(d for d in D_MAXES if d != recipe.DEFAULT_D_MAX)


# ----------------------------------------------------------------------------- 27B deployment coverage (d_max 4)

#: The 27B deployment's declaration (engine TP 2, trainer TP 4) and its TP degrees.
COVERAGE_D_MAX = 4
COVERAGE_TPS = (1, 2, 4)
#: Ms the first bundles do not hold: decode (M <= 16 one m16 block, 17..32 two), and prefill to 8192.
COVERAGE_MS = (2, 8, 17, 32, 128, 512, 2048, 4096, 8192)
#: (id, kind, N, K, Ms): the scenarios' weights; column weights are also hashed as their TP shards (N / tp rows each,
#: in rank order), row weights as each rank's FP32 node at the declared d_max.
COVERAGE = (
    ("attn_qkvg_packed", "column", 14336, 5120, COVERAGE_MS),
    ("attn_q", "column", 6144, 5120, COVERAGE_MS),
    ("gdn_in_proj_packed", "column", 16480, 5120, COVERAGE_MS),
    ("mlp_gate", "column", 17408, 5120, COVERAGE_MS),
    ("mlp_gate_up_packed", "column", 34816, 5120, COVERAGE_MS),
    ("lm_head", "column", 248320, 5120, (2, 8, 17, 32)),
    ("attn_o", "row", 5120, 6144, COVERAGE_MS),
    ("mlp_down", "row", 5120, 17408, COVERAGE_MS),
)


def run_coverage(side, only=None) -> dict:
    """``{case id: hashes}`` of the 27B deployment's coverage set on ``side``. Column ``cov_<id>_m<M>``:
    ``tp<t>_out_bf16`` = the TP-t shards' outputs (``Side.mm`` on N / t weight rows each) concatenated in rank
    order. Row ``cov_<id>_d4_m<M>``: the one-device root and every TP degree's rank nodes and combined root."""
    out = {}
    for sid, kind, N, K, ms in COVERAGE:
        if only and only not in sid:
            continue
        a_full, w = scenario_operands(N, K, max(ms))
        for M in ms:
            a = a_full[:M]
            rec = {"kind": kind, "M": M, "N": N, "K": K}
            if kind == "column":
                rec["S"] = recipe.column_segments(K)
                for tp in COVERAGE_TPS:
                    n = N // tp
                    shards = [side.mm(a, w[r * n:(r + 1) * n].t()) for r in range(tp)]
                    rec[f"tp{tp}_out_bf16"] = sha(torch.cat(shards, dim=1))
                    del shards
                out[f"cov_{sid}_m{M}"] = rec
                continue
            d_max = COVERAGE_D_MAX
            rec.update(S=recipe.row_segments(K, d_max), d_max=d_max)
            root = torch.empty((M, N), dtype=torch.bfloat16, device=a.device)
            side.row_parallel_node(a, w, rec["S"], root, leaves=rec["S"])
            rec["out_bf16"] = sha(root)
            for tp in COVERAGE_TPS:
                nodes = rank_nodes(side, a, w, tp, d_max)
                rec[f"tp{tp}_nodes_fp32"] = sha(torch.stack(nodes))
                rec[f"tp{tp}_root_bf16"] = sha(combine(nodes).to(torch.bfloat16))
            out[f"cov_{sid}_d{d_max}_m{M}"] = rec
        del a_full, w
        torch.cuda.empty_cache()
    return out


def write_coverage_bundle() -> dict:
    """Hash the coverage set on this Hopper device and write ``COVERAGE_BUNDLE``."""
    from isoexec.ops.mm.hetero_gemm import binding

    side = binding.side("sm90")
    side.require_device()
    props = torch.cuda.get_device_properties(0)
    bundle = {
        "suite": "isoexec_hetero_gemm_coverage_27b",
        "written_by": "mm_sm90_100 (python -m isoexec.ops.mm.hetero_gemm.corpus --write-coverage)",
        "env": {"gpu": props.name, "sm": f"{props.major}{props.minor}", "torch": torch.__version__,
                "torch_cuda": torch.version.cuda},
        "recipe": recipe.record(),
        "records": run_coverage(side),
    }
    COVERAGE_BUNDLE.write_text(json.dumps(bundle, indent=0, sort_keys=True) + "\n")
    return bundle


def coverage_bundle() -> dict | None:
    return json.loads(COVERAGE_BUNDLE.read_text()) if COVERAGE_BUNDLE.is_file() else None


def write_twin_bundle() -> dict:
    """Hash the scenarios on this Hopper device and write ``TWIN_BUNDLE`` (the default declaration, d_max = 8)
    and ``DMAX_BUNDLE`` (the schedule policy's configuration for every other declared d_max)."""
    from isoexec.ops.mm.hetero_gemm import binding

    side = binding.side("sm90")
    side.require_device()
    props = torch.cuda.get_device_properties(0)
    head = {
        "suite": "isoexec_hetero_gemm_scenarios",
        "written_by": "mm_sm90_100 (python -m isoexec.ops.mm.hetero_gemm.corpus --write)",
        "env": {"gpu": props.name, "sm": f"{props.major}{props.minor}", "torch": torch.__version__,
                "torch_cuda": torch.version.cuda},
        "recipe": recipe.record(),
    }
    bundle = dict(head, records=run_scenarios(side))
    TWIN_BUNDLE.write_text(json.dumps(bundle, indent=0, sort_keys=True) + "\n")
    other = dict(head, suite="isoexec_hetero_gemm_scenarios_other_d_max", d_maxes=list(OTHER_D_MAXES),
                 records=run_scenarios(side, d_maxes=OTHER_D_MAXES))
    DMAX_BUNDLE.write_text(json.dumps(other, indent=0, sort_keys=True) + "\n")
    return {"recipe": bundle["recipe"], "records": {**bundle["records"], **other["records"]}}


def twin_bundle(d_maxes=(recipe.DEFAULT_D_MAX,)) -> dict | None:
    path = TWIN_BUNDLE if tuple(d_maxes) == (recipe.DEFAULT_D_MAX,) else DMAX_BUNDLE
    return json.loads(path.read_text()) if path.is_file() else None


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--write-coverage"]:
        written = write_coverage_bundle()
        print(f"wrote {COVERAGE_BUNDLE} ({len(written['records'])} records, recipe digest "
              f"{written['recipe']['recipe_digest']})")
        raise SystemExit(0)
    if sys.argv[1:] != ["--write"]:
        raise SystemExit("usage: python -m isoexec.ops.mm.hetero_gemm.corpus --write | --write-coverage   "
                         "(on an sm90 device)")
    written = write_twin_bundle()
    print(f"wrote {TWIN_BUNDLE} and {DMAX_BUNDLE} ({len(written['records'])} records, recipe digest {written['recipe']['recipe_digest']})")
