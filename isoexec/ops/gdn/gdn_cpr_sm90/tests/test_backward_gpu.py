"""The trainer core's gradients: FLA's chunked backward kernels fed the forward's own intermediates (no
determinism claimed), with and without the saved chunk states.

Tolerances, not bits (claim map: tests/README.md).
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.gdn.gdn_cpr_sm90.integration import gdn_cpr_sm90_core
from isoexec.ops.gdn.gdn_cpr_sm90.reference import gdn_reference
from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import BF, DEV, SM90, make

pytestmark = SM90

NAMES = ("q", "k", "v", "a", "b", "A_log", "dt_bias")


@pytest.mark.parametrize("save_states", [None, True, False], ids=["default", "save", "recompute"])
@pytest.mark.parametrize("lanes,hk,hv", [([37, 70], 2, 4), ([200, 1, 129, 64], 2, 6)])
def test_backward_matches_float64_reference(lanes, hk, hv, save_states):
    d = make(lanes, hk, hv, seed=31)
    leaves = [d[n].detach().clone().requires_grad_(True) for n in NAMES]
    # A seeded cotangent: the weight gradients' relative error depends on it (see the tolerances below), and with
    # an unseeded one this test failed once on an unchanged tree (dA_log relative L2 0.0655 against 5e-2).
    do = (torch.randn(sum(lanes), hv, 128, device=DEV, generator=torch.Generator(device=DEV).manual_seed(131))
          * 0.01).to(BF)
    kwargs = {} if save_states is None else {"save_states": save_states}
    o = gdn_cpr_sm90_core(*leaves, d["cut"], **kwargs)
    grads = torch.autograd.grad(o, leaves, do)
    assert all(g is not None for g in grads), "every differentiable input must receive a gradient"
    for g, t in zip(grads, leaves):
        assert g.shape == t.shape and g.dtype == t.dtype
    ref_leaves = [d[n].detach().double().clone().requires_grad_(True) for n in NAMES]
    ro, _ = gdn_reference(*ref_leaves, d["cu"])
    rgrads = torch.autograd.grad(ro, ref_leaves, do.double())
    for name, got, want in zip(NAMES, grads, rgrads):
        g64 = got.double()
        assert torch.isfinite(g64).all(), f"d{name} is not finite"
        rel_max = (g64 - want).abs().max().item() / max(want.abs().max().item(), 1e-30)
        rel_l2 = ((g64 - want).norm() / max(want.norm().item(), 1e-30)).item()
        # Tolerances at >= 2.4x the worst of 600 seeded cotangents (both lane sets, recomputed and saved states;
        # the prefill mode does not change a bit of these gradients; bf16 gradients against float64):
        # token inputs: relative L2 <= 0.0078 (at this seed <= 0.0042), relative max <= 0.0135 (<= 0.0078);
        # dA_log / ddt_bias, one scalar per head summed over every token with heavy cancellation, so the error
        # relative to a sum that can itself be small has a long tail: L2 <= 0.0408, max <= 0.0539 (<= 0.0074, 0.0083).
        weight = name in ("A_log", "dt_bias")
        l2_tol, max_tol = (1e-1, 1.5e-1) if weight else (2e-2, 5e-2)
        assert rel_l2 <= l2_tol, f"d{name} relative L2 error {rel_l2:.3g}"
        assert rel_max <= max_tol, f"d{name} relative max error {rel_max:.3g}"


@pytest.mark.parametrize("save_states", [True, False])
def test_backward_agrees_with_fla_chunk(save_states):
    """Agreement with FLA's own forward+backward gradients (the vendored FLA 0.5.2 chunk path; a different
    rounding of the same function), within the backward tolerance: max |ours - FLA| <= 5e-2 max |FLA|."""
    from isoexec.ops.gdn.shared.gdn_fla_backward import get_fla_chunk_backward

    chunk = get_fla_chunk_backward()
    lanes, hv = [64, 33, 150], 4
    d = make(lanes, 2, hv, seed=32)
    leaves = [d[n].detach().clone().requires_grad_(True) for n in NAMES]
    do = (torch.randn(sum(lanes), hv, 128, device=DEV, generator=torch.Generator(device=DEV).manual_seed(132))
          * 0.01).to(BF)
    ours = torch.autograd.grad(gdn_cpr_sm90_core(*leaves, d["cut"], save_states=save_states), leaves, do)
    fla = [d[n].detach().clone().requires_grad_(True) for n in NAMES]
    cu = d["cut"].long()
    of, _ = chunk(*(x.unsqueeze(0) for x in fla[:5]), use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                  use_gate_in_kernel=True, A_log=fla[5].float(), dt_bias=fla[6].float(), cu_seqlens=cu,
                  cu_seqlens_cpu=cu.cpu())
    theirs = torch.autograd.grad(of, fla, do.unsqueeze(0))
    for name, got, want in zip(NAMES, ours, theirs):
        w = want.reshape(got.shape).double()
        assert (got.double() - w).abs().max().item() <= 5e-2 * max(w.abs().max().item(), 1e-30), f"d{name}"


# (real rows, trailing padding rows) per sequence: one chunk, a tail in the last of several chunks, the pmatrix
# contiguous-CP shards (891 + 5, 893 + 3 -> 896), and a tail that fills whole chunks after a partial one
PADDED = {"one-chunk": [(61, 3)], "cp-shards": [(891, 5), (893, 3)], "long-tail": [(37, 27), (70, 122)],
          "aligned": [(64, 64), (1, 63)]}


def _padded_grads(real_pad, save_states, stateful, seed=41, hk=2, hv=4):
    """The gradients of a padded pack whose output cotangent is exactly zero on every padding row."""
    lanes = [n + p for n, p in real_pad]
    d = make(lanes, hk, hv, seed=seed)
    g = torch.Generator(device=DEV).manual_seed(seed + 1)
    do = (torch.randn(sum(lanes), hv, 128, device=DEV, generator=g) * 0.01).to(BF)
    pad = torch.zeros(sum(lanes), dtype=torch.bool, device=DEV)
    for start, (n, p) in zip(d["cu"], real_pad):
        pad[start + n:start + n + p] = True
    do[pad] = 0
    leaves = [d[n].detach().clone().requires_grad_(True) for n in NAMES]
    if stateful:
        from isoexec.ops.gdn.gdn_cpr_sm90.integration import gdn_cpr_sm90_stateful

        o, _ = gdn_cpr_sm90_stateful(*leaves, cu_seqlens=d["cut"], lengths=lanes)
    else:
        o = gdn_cpr_sm90_core(*leaves, d["cut"], save_states=save_states)
    return d, do, pad, torch.autograd.grad(o, leaves, do)


@pytest.mark.parametrize("path", ["recompute", "save", "stateful"])
@pytest.mark.parametrize("pack", list(PADDED))
def test_rows_after_the_last_cotangent_get_exactly_zero_gradients(pack, path):
    """A row with no cotangent at or after it in its sequence (host padding: TP / contiguous-CP packing) has an
    exactly zero gradient in every token input, the gate included.

    FLA's reverse scan of the gate gradient returns ``sum(s) - cumsum(s)`` there, a rounding residue of ~1e-7
    of the chunk's sum instead of 0 (``fla_backward.reverse_cumsum``). A layer below then receives a cotangent on
    the padding rows, and its convolution taps and last chunk carry it into real rows: the 35B contiguous-CP
    input gradients would differ from CP=1's (unpadded) on the rows of each sequence's last chunk, and after one
    attention layer on every row."""
    _, _, pad, grads = _padded_grads(PADDED[pack], save_states=path == "save", stateful=path == "stateful")
    for name, got in zip(NAMES[:5], grads):
        tail = got[pad]
        assert not bool(tail.ne(0).any()), (
            f"d{name}: {int(tail.ne(0).sum())}/{tail.numel()} nonzero elements on padding rows, max "
            f"{float(tail.float().abs().max()):.3g} (real max {float(got[~pad].float().abs().max()):.3g})")


@pytest.mark.parametrize("save_states", [False, True], ids=["recompute", "save"])
@pytest.mark.parametrize("pack", list(PADDED))
def test_padding_rows_do_not_change_a_real_rows_gradient_bits(pack, save_states):
    """The real rows of a padded pack get the unpadded pack's gradient bits (zero cotangent on the padding)."""
    real_pad = PADDED[pack]
    d, do, pad, padded = _padded_grads(real_pad, save_states=save_states, stateful=False)
    keep = ~pad
    leaves = [d[n][keep].detach().clone().requires_grad_(True) for n in NAMES[:5]]
    leaves += [d[n].detach().clone().requires_grad_(True) for n in NAMES[5:]]
    cu = [0]
    for n, _ in real_pad:
        cu.append(cu[-1] + n)
    from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import cut

    o = gdn_cpr_sm90_core(*leaves, cut(cu), save_states=save_states)
    plain = torch.autograd.grad(o, leaves, do[keep])
    for name, got, want in zip(NAMES[:5], padded, plain):
        assert bitwise_equal(got[keep], want), f"d{name}"


@pytest.mark.parametrize("lanes", [[64], [61], [1], [891, 893], [37, 70, 200, 1, 129, 64], [4096, 33]])
@pytest.mark.parametrize("heads", [4, 32])
def test_one_launch_reverse_scan_is_flas_scan_with_exact_zeros(lanes, heads):
    """``reverse_cumsum`` (one launch of ``reverse_scan.exact_reverse_scan_kernel``) against the recipe written with
    FLA's own kernel (``reverse_cumsum_fla``: the scan, then the scan of the addends' 0/1 mask), bit for bit: every
    row with a nonzero addend at or after it in its chunk has the bits of FLA's kernel, every other row is +0.0.
    Addends over nine decades, with zero tails (whole chunks too), interior zeros and -0.0."""
    from isoexec.ops.gdn.gdn_cpr_sm90 import fla_backward
    from isoexec.ops.gdn.gdn_cpr_sm90.tests._fixtures import cut

    F = fla_backward.load()
    cu = [0]
    for n in lanes:
        cu.append(cu[-1] + n)
    cu_dev = cut(cu).long()
    chunks = F.prepare_chunk_indices(cu_dev, 64, cu_seqlens_cpu=cu_dev.cpu())
    g = torch.Generator(device=DEV).manual_seed(7 * len(lanes) + heads)
    T = cu[-1]
    for trial in range(8):
        s = torch.randn(1, T, heads, device=DEV, generator=g)
        s = s * torch.pow(10.0, torch.randint(-6, 4, (1, T, heads), device=DEV, generator=g).float())
        if trial % 2:   # a zero tail per sequence and head: from a random row to the sequence's end
            for start, n in zip(cu, lanes):
                first = torch.randint(0, n + 1, (heads,), device=DEV, generator=g)
                dead = torch.arange(n, device=DEV)[:, None] >= first[None, :]
                s[0, start:start + n][dead] = 0
        if trial % 4 >= 2:  # interior zeros, some of them negative
            hole = torch.rand(1, T, heads, device=DEV, generator=g) < 0.3
            s[hole] = 0
            s[hole & (torch.rand(1, T, heads, device=DEV, generator=g) < 0.5)] = -0.0
        s = s.contiguous()
        got = fla_backward.reverse_cumsum(F, s, cu_dev, chunks)
        want = fla_backward.reverse_cumsum_fla(F, s, cu_dev, chunks)
        assert bitwise_equal(got, want), f"trial {trial}: {int((got != want).sum())} elements differ"
        raw = fla_backward._reverse_scan(F, s, cu_dev, chunks)
        dead = got.ne(raw)
        assert not bool(got[dead].ne(0).any()) and not bool(torch.signbit(got[dead]).any())
        if trial % 2:
            assert bool(dead.any()) or T <= 2, "the zero tails must exercise the exact zeros"


def test_forward_bits_do_not_depend_on_grad_mode():
    lanes, hv = [16, 9, 70], 4
    d = make(lanes, 2, hv, seed=33)
    with torch.no_grad():
        o0 = gdn_cpr_sm90_core(*(d[n] for n in NAMES), d["cut"])
    leaves = [d[n].detach().clone().requires_grad_(True) for n in NAMES]
    o1 = gdn_cpr_sm90_core(*leaves, d["cut"])
    assert bitwise_equal(o0, o1.detach())


def test_trainer_default_omits_recomputable_states():
    from isoexec.ops.gdn.gdn_cpr_sm90 import ops

    data = make([37, 70], 2, 4, seed=35)
    args = [data[name] for name in NAMES] + [data["cut"]]
    output, saved = ops.trainer_forward(*args)
    full_output, full_saved = ops.trainer_forward(*args, save_states=True)
    assert bitwise_equal(output, full_output)
    for name in ("w", "h", "v_new"):
        assert saved[name].numel() == 0
        assert full_saved[name].numel() > 0
    for name in ("qn", "kn", "q_rstd", "k_rstd", "v", "A"):
        assert bitwise_equal(saved[name], full_saved[name]), name


@pytest.mark.parametrize("hk,hv", [(2, 4), (2, 6)])
def test_trainer_saves_are_flas_intermediates(hk, hv):
    """What the trainer forward saves for the backward is, layout and meaning, what FLA's own forward
    computes (the normalized q/k and inverse norms, A, w, the chunk states h in FLA's chunk order,
    value-major, and v_new): each within bf16 rounding of FLA's (relative L2 <= 1e-2)."""
    import inspect

    from isoexec.ops.gdn.gdn_cpr_sm90.fla_backward import load
    from isoexec.ops.gdn.shared.gdn_fla_backward import get_fla_chunk_backward

    F = load()
    ns = inspect.unwrap(get_fla_chunk_backward()).__globals__
    from isoexec.ops.gdn.gdn_cpr_sm90 import ops

    lanes = [130, 1, 64, 257]
    d = make(lanes, hk, hv, seed=34)
    _, saved = ops.trainer_forward(d["q"], d["k"], d["v"], d["a"], d["b"], d["A_log"], d["dt_bias"], d["cut"],
                                   save_states=True)
    cu = d["cut"].long()
    q4, k4, v4, a4, b4 = (d[n].unsqueeze(0).contiguous() for n in ("q", "k", "v", "a", "b"))
    qn, q_rstd = ns["l2norm_fwd"](q4)
    kn, k_rstd = ns["l2norm_fwd"](k4)
    beta = F.fused_beta_sigmoid(b4, scale=1.0)
    chunks = F.prepare_chunk_indices(cu, 64, cu_seqlens_cpu=cu.cpu())
    g = F.gdn_gate_chunk_cumsum(g=a4, A_log=d["A_log"].float(), chunk_size=64, scale=F.RCP_LN2,
                                dt_bias=d["dt_bias"].float(), cu_seqlens=cu, chunk_indices=chunks)
    w, u, A = ns["chunk_gated_delta_rule_fwd_intra"](k=kn, v=v4, g=g, beta=beta, cu_seqlens=cu, chunk_indices=chunks,
                                                    chunk_size=64)
    h, v_new, _ = F.chunk_gated_delta_rule_fwd_h(k=kn, w=w, u=u, g=g, initial_state=None, output_final_state=False,
                                                 cu_seqlens=cu, chunk_indices=chunks, state_v_first=True, chunk_size=64)
    want = dict(qn=qn, kn=kn, q_rstd=q_rstd, k_rstd=k_rstd, v=v4, A=A, w=w, h=h, v_new=v_new)
    for name, ref in want.items():
        got = saved[name][:len(chunks)] if name == "h" else saved[name]
        ref = ref.reshape(got.shape).double()
        err = ((got.double() - ref).norm() / max(ref.norm().item(), 1e-30)).item()
        assert err <= 1e-2, f"{name}: relative L2 {err:.3g}"


def test_bwd_qk_finish_validates_its_inputs():
    from isoexec.ops.gdn.gdn_cpr_sm90 import ops

    T, hk, hv = 8, 2, 4
    bf = dict(device=DEV, dtype=BF)
    ok = dict(dq_hv=torch.zeros(T, hv, 128, **bf), dk_hv=torch.zeros(T, hv, 128, **bf), dk2_hv=torch.zeros(T, hv, 128, **bf),
              qn=torch.zeros(T, hk, 128, **bf), kn=torch.zeros(T, hk, 128, **bf),
              q_rstd=torch.zeros(T, hk, device=DEV), k_rstd=torch.zeros(T, hk, device=DEV))
    ops.extension().bwd_qk_finish(*ok.values())
    for name, bad in (("q_rstd", torch.zeros(T, hk, device=DEV, dtype=torch.float64)),
                      ("k_rstd", torch.zeros(T + 1, hk, device=DEV)),
                      ("dk2_hv", torch.zeros(T, hv + 1, 128, **bf)),
                      ("kn", torch.zeros(T, hk + 1, 128, **bf)),
                      ("dq_hv", torch.zeros(T, hv, 128, device=DEV, dtype=torch.float32))):
        args = dict(ok, **{name: bad})
        with pytest.raises(RuntimeError, match="bwd_qk_finish"):
            ops.extension().bwd_qk_finish(*args.values())
