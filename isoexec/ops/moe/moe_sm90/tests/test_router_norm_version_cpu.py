"""The top-k renormaliser's arithmetic is the id-ordered chain, and the recipe version says so.

``registry.ImplSpec``: bump the version whenever the arithmetic or rounding schedule changes. The SM90 sorted-topk
twins (``deterministic_sorted_topk`` trainer, ``fused_o2`` engine) moved from a selection-order normaliser (v1) to
``ROUTER_NORM_REDUCER``'s FP32 chain in ascending expert ID (v2); an old record or hash must not match the new bits.
"""

import torch


def test_renorm_is_the_id_ordered_chain_not_the_selection_order_sum():
    from isoexec.ops.moe.eager import renorm_selected

    # Selection order (descending score) differs from id order, and the two FP32 sums round differently.
    vals = torch.tensor([[5.064304351806641, 2.5534958839416504, -1.0505491495132446, -6.472352027893066]],
                        dtype=torch.float32)
    idx = torch.tensor([[1, 4, 0, 6]])
    ex = torch.exp(vals - vals.amax(-1, keepdim=True))
    by_id = ex[0, torch.argsort(idx[0])]
    chain = by_id[0]
    for t in by_id[1:]:
        chain = chain + t
    selection = ex[0, 0]
    for t in ex[0, 1:]:
        selection = selection + t
    assert chain.item() != selection.item(), "the example no longer separates the two orders"
    got = renorm_selected(vals, idx)
    assert torch.equal(got, ex / chain)
    assert not torch.equal(got, ex / selection)


def test_sorted_topk_recipes_carry_the_id_order_version():
    from isoexec.ops.moe.moe_sm90.spec import IMPLS, ROUTER_NORM_REDUCER

    assert ROUTER_NORM_REDUCER == {"rule": 2, "order": "ascending_expert", "accumulator": "fp32"}
    versions = {s.impl_id: s.version for s in IMPLS if s.op == "moe.route_mechanics"}
    assert versions["deterministic_sorted_topk"] == 2
    assert versions["fused_o2"] == 2
    assert versions["deterministic_softmax_topk"] == 1  # full-softmax mass: unchanged arithmetic
