"""The sm90 row-parallel leaf tree on the RL shapes: the contract of ``collectives.row_parallel:policy_segtree``.

Region contract (FP32 partial sums over the policy's K segments, the adjacent-pair FP32 tree, one bf16 rounding at
the root), checked at the RL row-parallel sites of Qwen3.5-35B-A3B and Qwen3.8-27B plus the legacy down projection:

* bound schedule == ``schedule_policy`` output (d_max 8 -> 8 leaves of K / 8, tree merge);
* divisible(k): the TP1 root == the tree over the per-rank FP32 nodes at TP 2, 4 and 8, bit for bit;
* the reference oracle (``mm_sm90.reference.segtree`` over independent ``tl.dot`` leaf chains) == the root;
* independent(m): a row computed alone or inside batches of other sizes has the same bits;
* repeat-run bitwise;
* (optional) every output == the BASE implementation's, from digests written by running this file as a script
  against the base checkout:

      PYTHONPATH=<base checkout> python test_pik_rp_prefill_bitwise_gpu.py <digests.json>

  and pointed to by ``ISOEXEC_RP_BASE_DIGESTS`` (skipped when it is unset or the file is absent).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest
import torch

SEED = 51
#: (N, K_full) of the RL row-parallel sites: 35B attention o_proj == GDN out_proj (2048, 16*256 == 32*128),
#: 35B shared-expert fc2 (2048, 512), 27B o_proj == GDN out_proj (5120, 24*256 == 48*128), 27B MLP down (5120, 17408),
#: legacy down (4096, 14336).
SITES = {"35b.o": (2048, 4096), "35b.shared_fc2": (2048, 512), "27b.o": (5120, 6144), "27b.down": (5120, 17408),
         "legacy.down": (4096, 14336)}
MS = (1, 7, 128, 512, 1700, 2048, 8192, 10240, 20480)
TPS = (2, 4, 8)
D_MAX = 8
ENV_DIGESTS = "ISOEXEC_RP_BASE_DIGESTS"


def _sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


pytestmark = pytest.mark.skipif(not _sm90(), reason="the sm90 row-parallel producer needs an H100")


def _digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def _operands(site: str, M: int):
    N, K = SITES[site]
    g = torch.Generator(device="cuda").manual_seed(SEED)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16, generator=g)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, generator=g)
    return x, w


class _TP1:
    def size(self):
        return 1

    def rank(self):
        return 0


def _plan(K: int, N: int):
    from isoexec.ops.collectives import tp_tree
    from isoexec.ops.collectives.pik_bootstrap import ensure_pik

    pik = ensure_pik()
    return tp_tree.site_plan(pik.ReductionPlan(num_leaves=D_MAX, leaf_dtype=torch.float32), K, N)


def _root(x, w):
    """The TP1 site: tp_tree.bind_row_parallel with a size-1 group (bf16 root)."""
    from isoexec.ops.collectives import tp_tree

    return tp_tree.bind_row_parallel(tp_group=_TP1(), site="test.rp_prefill").fn(x, w)


def _node(x, w, tp: int, rank: int):
    """One rank's producer: its FP32 node over its K shard (pik.owner._produce's ti_gemm call)."""
    from pik import gemm as pikgemm  # type: ignore

    N, K = w.shape
    ks = K // tp
    xs = x[:, rank * ks:(rank + 1) * ks].contiguous()
    ws = w[:, rank * ks:(rank + 1) * ks].contiguous()
    out = torch.empty((x.shape[0], N), device=x.device, dtype=torch.float32)
    return pikgemm.ti_gemm(xs, ws, plan=_plan(K, N), tp_size=tp, tp_rank=rank, k_full=K, out=out)


def _tree_root(nodes):
    """The cross-rank levels of the same tree (pik.allreduce), then the one bf16 rounding."""
    from isoexec.ops.mm.mm_sm90 import reference

    return reference.tree(nodes).to(torch.bfloat16)


def compute_digests(sites=SITES, ms=MS, tps=TPS) -> dict:
    out = {}
    for site in sites:
        for M in ms:
            x, w = _operands(site, M)
            out[f"{site}/tp1/M{M}"] = _digest(_root(x, w))
            for tp in tps:
                for r in range(tp):
                    out[f"{site}/tp{tp}/r{r}/M{M}"] = _digest(_node(x, w, tp, r))
            del x
            torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------------------------------------ tests
def test_bound_schedule_is_the_policy():
    from isoexec.ops.mm.mm_sm90 import segments as seg

    for N, K in SITES.values():
        pol = seg.schedule(K, D_MAX, N)
        plan = _plan(K, N)
        assert pol.G * D_MAX == plan.num_leaves == 8
        assert pol.S == plan.leaf_k(K) == K // 8
        assert pol.merge == "tree"
        assert plan.leaf_dtype == torch.float32


@pytest.mark.parametrize("site", list(SITES))
@pytest.mark.parametrize("M", MS)
def test_tp_degrees_and_oracle(site, M):
    from isoexec.ops.mm.mm_sm90 import reference

    if site == "legacy.down" and M > 8192:
        pytest.skip("legacy shape: regression rows up to 8192")
    x, w = _operands(site, M)
    root = _root(x, w)
    again = _root(x, w)
    assert torch.equal(root.view(torch.int16), again.view(torch.int16)), "TP1 root differs run to run"
    for tp in TPS:
        nodes = [_node(x, w, tp, r) for r in range(tp)]
        assert torch.equal(_node(x, w, tp, 0).view(torch.int32), nodes[0].view(torch.int32)), \
            f"TP{tp} rank 0 node differs run to run"
        assert reference.same_bits_mod_nan(_tree_root(nodes), root), f"TP{tp} tree root != TP1 root"
    oracle = reference.segtree(x, w, 8, leaf=reference.chain_leaf_triton)
    assert reference.same_bits_mod_nan(oracle, root), "TP1 root != the reference oracle"


@pytest.mark.parametrize("site", list(SITES))
def test_rows_are_batch_invariant(site):
    """A row's bits do not depend on the batch around it (small and large M plans alike)."""
    x, w = _operands(site, 10240 if site != "legacy.down" else 8192)
    M = x.shape[0]
    full_root = _root(x, w)
    full_nodes = {tp: _node(x, w, tp, tp - 1) for tp in TPS}
    for lo, hi in ((0, 1), (127, 135), (M - 7, M), (1000, 3048), (5, 2053)):
        sub = x[lo:hi].contiguous()
        assert torch.equal(_root(sub, w).view(torch.int16), full_root[lo:hi].view(torch.int16)), (site, lo, hi)
        for tp, node in full_nodes.items():
            assert torch.equal(_node(sub, w, tp, tp - 1).view(torch.int32), node[lo:hi].view(torch.int32)), \
                (site, tp, lo, hi)


def test_equals_base_digests():
    path = os.environ.get(ENV_DIGESTS)
    if not path:
        pytest.skip(f"{ENV_DIGESTS} is not set: no base digests to compare against")
    if not os.path.isfile(path):
        pytest.skip(f"no base digests at {path}")
    want = {k: v for k, v in json.load(open(path)).items() if not k.startswith("_")}
    got = compute_digests()
    missing = sorted(set(want) - set(got))
    assert not missing, missing[:5]
    diff = sorted(k for k in want if want[k] != got[k])
    assert not diff, f"{len(diff)} outputs differ from the base implementation: {diff[:10]}"


if __name__ == "__main__":
    import isoexec

    if len(sys.argv) != 2:
        sys.exit(f"usage: python {os.path.basename(__file__)} <digests.json>")
    dest = sys.argv[1]
    d = compute_digests()
    d["_meta"] = {"isoexec": isoexec.__file__, "seed": SEED, "ms": MS, "tps": TPS, "sites": SITES}
    with open(dest, "w") as f:
        json.dump(d, f, indent=1, sort_keys=True)
    print(f"wrote {len(d) - 1} digests from {isoexec.__file__} to {dest}")
