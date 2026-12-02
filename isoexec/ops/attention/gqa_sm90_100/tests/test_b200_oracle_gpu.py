"""Cross-device evidence for ``gqa_sm90_100``: the vendored Hopper attention kernels, built by IsoExec's build
helper, reproduce every hash of the committed Blackwell (B200) bundle -- directly and, for the records that are
the recipe's own configuration, through the paged (engine) and packed (trainer) cores.

GPU-only (skips without an sm90 device). ``-s`` prints the counts.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="gqa_sm90_100 runs on sm90 (Hopper) devices only",
)


def test_the_extensions_were_built_from_this_tree():
    from isoexec.ops import _hetero_build as hb
    from isoexec.ops.attention import hetero_attn
    from isoexec.ops.attention.gqa_sm90_100 import ops

    assert hb.verify_tree(hetero_attn.TREE) == []
    key = hb.tree_digest(str(hetero_attn.TREE))[:16]
    built = ops.build_all()
    assert set(built) == {"arch", "decode", "reference"}
    for name, path in built.items():
        assert key in path and "sm90" in path, (name, path)
    print(f"\n[gqa_sm90_100] vendored tree {key}; extensions: {built}")


def test_reproduces_the_committed_b200_hashes():
    from isoexec.ops.attention.hetero_attn import battery, binding

    from isoexec.ops.attention import hetero_recipe as recipe

    # recipe v2 = upstream's v1 at head dim 128, bit for bit: this bundle is upstream's v1 run on a B200
    assert (recipe.TRAINER_IMPL, recipe.PAGED_IMPL) == ("hetero_attn_segtree_v2_varlen", "hetero_attn_segtree_v2_paged")
    assert recipe.UPSTREAM_RECIPE_ID == "hetero_attn_segtree_v1" and recipe.KEY_TILES[128] == 128
    side = binding.side("sm90")
    side.require_device()
    out = battery.oracle(side, progress=print)
    print(f"\n[gqa_sm90_100] B200 ORACLE: {out}")
    assert out["records"] == out["records_in_bundle"] == 152
    assert out["records_through_paged_core"] >= 20 and out["records_through_packed_core"] >= 8
