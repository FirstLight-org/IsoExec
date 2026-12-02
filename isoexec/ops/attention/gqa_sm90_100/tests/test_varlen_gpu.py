"""``gqa_sm90_100``: per-sequence lengths, paged K/V and CUDA-graph capture INSIDE the kernels (the v2 tree).

The numerical program is unchanged, so the comparator is the vendored upstream reference on every sequence alone
as one dense rectangle (``battery.dense_reference``); the committed B200 hashes through the same entry points
are in ``test_b200_oracle_gpu.py``.

GPU-only (skips without an sm90 device). ``-s`` prints the counts.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="gqa_sm90_100 runs on sm90 (Hopper) devices only",
)

D = 128


def _side():
    from isoexec.ops.attention.hetero_attn import binding

    side = binding.side("sm90")
    side.require_device()
    return side


def test_the_v2_extensions_were_built_from_this_tree():
    from isoexec.ops import _hetero_build as hb
    from isoexec.ops.attention import hetero_attn

    assert hb.verify_tree(hetero_attn.TREE_V2) == []
    key = hb.tree_digest(str(hetero_attn.TREE_V2))[:16]
    built = _side().build_all_v2()
    assert set(built) == {"arch", "decode", "reference"}
    for name, path in built.items():
        assert key in path and "sm90" in path, (name, path)
    print(f"\n[gqa_sm90_100] v2 tree {key}; extensions: {built}")


def test_variable_lengths_inside_the_kernels_equal_the_vendored_reference():
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.in_kernel(_side(), progress=print)
    print(f"\n[gqa_sm90_100] IN-KERNEL: {out}")
    assert out["checks"] > 1500 and out["kernel_calls"] > 750


def test_cores_are_captured_in_cuda_graphs_and_replayed_over_other_lengths():
    from isoexec.ops.attention.hetero_attn import battery

    out = battery.capture(_side())
    print(f"\n[gqa_sm90_100] CAPTURE: {out}")
    assert out["replays"] >= 15


def test_a_page_that_is_not_a_tile_multiple_runs_but_cannot_be_captured():
    """Such a cache is gathered onto dense rectangles on the host (the original binding): same bits, no capture."""
    from isoexec.ops.attention.hetero_attn import battery, cores, corpus

    side = _side()
    lens = [64, 200]
    q, k, v, cu = corpus.packed(lens, 8, 2, seed=8)
    want = battery.dense_reference(side, q, k, v, lens, lens, D ** -0.5)[0]
    used = torch.tensor(lens, dtype=torch.int32, device="cuda")
    for page, in_kernel in ((16, False), (128, True), (200, False)):
        kc, vc, table = corpus.paged(k, v, lens, page, seed=3)
        assert cores.paged_in_kernel(kc, vc) is in_kernel
        out = torch.empty_like(q)
        cores.paged_fwd(side, q, kc, vc, cu, used, table, D ** -0.5, out=out)
        assert torch.equal(out.view(torch.int16), want.view(torch.int16)), page
        if not in_kernel:
            graph = torch.cuda.CUDAGraph()
            with pytest.raises(RuntimeError, match="cannot be recorded in a CUDA graph"):
                with torch.cuda.graph(graph):
                    cores.paged_fwd(side, q, kc, vc, cu, used, table, D ** -0.5, out=out)


def test_the_engine_contract_asks_for_whole_tile_token_major_pages():
    from isoexec.ops.attention import hetero_recipe as recipe
    from isoexec.ops.attention.gqa_sm90_100 import integration

    assert integration.PAGE_MULTIPLE == recipe.PAGE_MULTIPLE and recipe.PAGE_MULTIPLE % recipe.KEY_TILE == 0
    assert integration.KV_CACHE_LAYOUTS == ("LBNHC",)
