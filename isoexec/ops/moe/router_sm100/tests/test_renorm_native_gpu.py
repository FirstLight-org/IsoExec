"""Bitwise gate of DeepSeek-V4.1's native weight rule (``renorm="native"``: ``w = s * div_full(scale, sum)``, the
``div.full.f32`` of native vLLM's Triton ``dsv4_topk``): every router entry point equals ``route_reference`` run on
CUDA (whose divide is that Triton expression), the default rule is unchanged, and the backward equals its reference."""
import pytest
import torch

from isoexec.core.arch import live_device_arch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or live_device_arch() != "sm100",
                                reason="needs a leased SM100 GPU")

from isoexec.ops.mm.deepgemm_sm100 import segtree  # noqa: E402
from isoexec.ops.moe.router_sm100 import ops, reference as R  # noqa: E402

E, H, K, S, SCALE = 384, 5120, 6, 1, 1.5


def _bits_equal(got, want, what):
    gi, gw = got
    wi, ww = want
    bad = (gi != wi).any(1) | (gw.view(torch.int32) != ww.view(torch.int32)).any(1)
    assert not bool(bad.any()), f"{what}: {int(bad.sum())} rows differ"


def _case(seed, T):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(E, H, generator=g, device="cuda") * 0.03).to(torch.bfloat16)
    bias = torch.randn(E, generator=g, device="cuda") * 0.01
    x = torch.randn(T, H, generator=g, device="cuda").to(torch.bfloat16)
    return x, w, dict(routing=ops.SQRTSOFTPLUS, top_k=K, expert_bias=bias, routed_scale=SCALE, num_shared=S)


def test_native_rule_selection_equals_the_reference():
    g = torch.Generator(device="cuda").manual_seed(0)
    T = 1 << 16
    logits = torch.randn(T, E, generator=g, device="cuda") * torch.logspace(-2, 1.3, T, device="cuda")[:, None]
    logits[0] = -200.0                                   # every score exp-underflows to 0: sum 0 -> divisor 1, w = 0
    logits[1, :3] = 30.0                                 # the x > 20 branch
    logits[2] = logits[3]
    bias = torch.randn(E, generator=g, device="cuda") * 0.01
    kw = dict(routing=ops.SQRTSOFTPLUS, top_k=K, expert_bias=bias, routed_scale=SCALE, num_shared=S)
    got = ops.route_select_only(logits, renorm="native", **kw)
    _bits_equal(got, R.route_reference(logits, renorm="native", **kw), "native")
    _bits_equal(ops.route_select_only(logits, **kw), R.route_reference(logits, **kw), "eps (default)")
    assert torch.equal(got[1][0], torch.tensor([0.0] * K + [1.0], device="cuda"))
    eps = ops.route_select_only(logits, **kw)
    assert torch.equal(got[0], eps[0])                   # the rule moves weights only, never the selection
    differ = (got[1].view(torch.int32) != eps[1].view(torch.int32)).any(1).float().mean().item()
    assert differ > 0.01                                 # the two rules are distinct programs (~25% of rows here)


@pytest.mark.parametrize("T", [1, 7, 64, 512, 4096])
def test_native_rule_is_the_same_on_every_router_path(T):
    x, w, kw = _case(T, T)
    want = ops.route_fused(x, w, renorm="native", **kw)
    _bits_equal(ops.route_select_tree(segtree.partials(x, w, 4), renorm="native", **kw), want, f"tree T={T}")
    _bits_equal(ops.route_mega(x, w, renorm="native", **kw), want, f"mega T={T}")
    _, _, lg = ops.route_fused(x, w, renorm="native", return_logits=True, **kw)
    _bits_equal(want, R.route_reference(lg, renorm="native", **kw), f"fused vs reference T={T}")


def test_native_rule_backward_equals_its_reference():
    x, w, kw = _case(5, 256)
    kw.pop("num_shared")
    _, _, logits = ops.route_fused(x, w, return_logits=True, renorm="native", **kw)
    dp = torch.randn(256, K, device="cuda")
    got = ops.route_backward(dp, x, w, logits, renorm="native", **kw)
    want = R.route_backward_reference(dp, x, w, logits, renorm="native", **kw)
    for a, b, name in zip(got, want, ("dx", "dw", "dl", "idx")):
        assert torch.equal(a, b), name


def test_native_rule_is_refused_for_grouped_sigmoid():
    with pytest.raises(ValueError):
        ops.route_select_only(torch.zeros(1, 256, device="cuda"), routing=ops.GROUPED, top_k=8, n_group=8,
                              topk_group=4, renorm="native")
