"""Contiguous context parallelism of the CPR trainer core: CP = 2, 4, 8 simulated on one GPU, bitwise vs CP=1.

Every simulated rank runs its own production calls (``integration.gdn_core_stateful`` through
``ops/gdn/cp.make_cp_gdn_core``); only the transport is an in-process mailbox, so the bits are the per-rank
kernel calls' bits at any degree. The host pads with ``integrations/verl/thd.padded_lengths(cut_align=64)``,
so every shard cut sits on a CPR chunk boundary. Claims, at the per-rank GDN head shapes of Qwen3.5-35B-A3B
(16 key / 32 value heads; trainer TP 4 and TP 2) and Qwen3.8-27B (16 / 48; TP 4 and TP 2):

* forward: every rank's rows == the CP=1 ``gdn_cpr_sm90_core`` rows, bit for bit;
* backward: dq, dk, dv, da, db (every row's input gradients) == CP=1's, bit for bit -- the forward hands off
  the CPR boundary state and FLA's chunk state, the backward the FLA state's cotangent the reverse way;
* dA_log, ddt_bias (weight gradients: sums over tokens, summed over ranks in a different order; FLA's gate
  backward rounds each rank's ddt_bias partial to bf16) within bf16 rounding of CP=1, and bitwise run to run;
* activation recompute (``cp_region`` record / replay) reproduces the plain-mode bits.

The real NCCL transport is ``runtimes/tests/cp_cpr_nccl_gpu.py``.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.ops._testing import bitwise_equal
from isoexec.ops.collectives.cp_contiguous import ContiguousPlan, CpPlanError, register_plan
from isoexec.ops.collectives.cp_transport import MailboxTransport, cp_region
from isoexec.ops.gdn.cp import make_cp_gdn_core

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="requires an SM90 GPU")

DEV = "cuda"
#: (key heads, value heads) per trainer rank
SHAPES = {"35b-tp4": (4, 8), "35b-tp2": (8, 16), "27b-tp4": (4, 12), "27b-tp2": (8, 24)}
PACKS = {
    "mixed": [1104, 5200, 344, 2560, 7000, 16],
    "one_long": [16384],
    "many_short": [24, 400, 72, 1032, 8, 600, 2048, 104, 512, 1296],
}
CPS = (2, 4, 8)


def padded_cu(lens, cp, tp=1):
    from isoexec.integrations.verl.thd import padded_lengths

    out = [0]
    for n in padded_lengths(lens, tp=tp, cp=cp, cut_align=64):
        out.append(out[-1] + n)
    return out


def inputs(T, hk, hv, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    r = lambda *s, sc=1.0: (sc * torch.randn(*s, generator=g, device=DEV)).to(torch.bfloat16)  # noqa: E731
    return dict(q=r(T, hk, 128), k=r(T, hk, 128), v=r(T, hv, 128), a=r(T, hv), b=r(T, hv),
                A_log=(0.3 * torch.randn(hv, generator=g, device=DEV)).float(),
                dt_bias=(0.3 * torch.randn(hv, generator=g, device=DEV)).float(), do=r(T, hv, 128))


LEAVES = ("q", "k", "v", "a", "b")
PARAMS = ("A_log", "dt_bias")


def cp1(cu, d):
    from isoexec.ops.gdn.gdn_cpr_sm90.integration import gdn_cpr_sm90_core

    leaves = {n: d[n].detach().clone().requires_grad_(True) for n in LEAVES + PARAMS}
    cut = torch.tensor(cu, dtype=torch.int32, device=DEV)
    o = gdn_cpr_sm90_core(*(leaves[n] for n in LEAVES + PARAMS), cut, cu_seqlens_cpu=torch.tensor(cu, dtype=torch.int32))
    o.backward(d["do"])
    return o.detach(), {n: t.grad for n, t in leaves.items()}


class World:
    def __init__(self, cu, cp):
        self.cp, self.box = cp, {}
        self.plans = [ContiguousPlan.build(cu, cp, r) for r in range(cp)]
        self.cus = []
        for plan in self.plans:
            local = torch.tensor(plan.local_cu, dtype=torch.int32, device=DEV)
            register_plan(local, plan)
            self.cus.append(local)

    def factory(self, rank):
        t = MailboxTransport(self.box, self.cp, rank)
        return lambda: t

    def rows(self, rank):
        p = self.plans[rank]
        return slice(p.lo, p.lo + p.local)


def cpk(cu, cp, d, *, mode=None, sync_check=False):
    world = World(cu, cp)
    params = {n: d[n].detach().clone().requires_grad_(True) for n in PARAMS}
    if sync_check:  # the harness's own uploads (World) are done; from here on only the CP core runs
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
    try:
        return _cpk_ranks(world, cp, d, params, mode)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def _cpk_ranks(world, cp, d, params, mode):
    from isoexec.ops.gdn.gdn_cpr_sm90.integration import gdn_core_stateful

    leaves, outs = [], []
    for r in range(cp):
        core = make_cp_gdn_core(gdn_core_stateful(), transport_factory=world.factory(r), cp=cp, rank=r, site="g.core")
        lv = {n: d[n][world.rows(r)].detach().clone().requires_grad_(True) for n in LEAVES}
        leaves.append(lv)
        run = lambda: core(*(lv[n] for n in LEAVES), params["A_log"], params["dt_bias"], world.cus[r])  # noqa: E731
        if mode == "recompute":
            with torch.no_grad(), cp_region("record"):
                run()
            with cp_region("replay"):
                outs.append(run())
        else:
            outs.append(run())
    for r in reversed(range(cp)):
        outs[r].backward(d["do"][world.rows(r)])
    grads = {n: torch.cat([lv[n].grad for lv in leaves]) for n in LEAVES}
    grads.update({n: p.grad for n, p in params.items()})
    return torch.cat([o.detach() for o in outs]), grads


@pytest.mark.parametrize("pack", sorted(PACKS))
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_cpr_cp_equals_cp1_bitwise(shape, pack):
    hk, hv = SHAPES[shape]
    for cp in CPS:
        cu = padded_cu(PACKS[pack], cp)
        d = inputs(cu[-1], hk, hv, seed=cp)
        ref_o, ref_g = cp1(cu, d)
        o, grads = cpk(cu, cp, d)
        assert bitwise_equal(o, ref_o), f"cp={cp}: forward rows differ from CP=1"
        for n in LEAVES:
            assert bitwise_equal(grads[n], ref_g[n]), (
                f"cp={cp}: d{n} differs from CP=1 (max |diff| "
                f"{(grads[n].float() - ref_g[n].float()).abs().max().item():.3e})")
        for n in PARAMS:
            err = (grads[n] - ref_g[n]).abs().max().item() / max(ref_g[n].abs().max().item(), 1e-6)
            assert err < 2e-2, f"cp={cp}: d{n} relative error {err}"
        o2, grads2 = cpk(cu, cp, d)
        assert bitwise_equal(o2, o) and all(bitwise_equal(grads2[n], grads[n]) for n in grads)


#: real (unpadded) lengths: none a multiple of 64, so every sequence's last chunk ends in padding rows; the first
#: is the 35B pmatrix stream (891 + 5 | 893 + 3: one sequence per CP=2 rank), the second crosses its cuts
REAL_PACKS = {"pmatrix-2seq": [891, 893], "crossed": [477, 2000, 61, 1100, 9]}


@pytest.mark.parametrize("pack", sorted(REAL_PACKS))
@pytest.mark.parametrize("cp", [2, 4])
def test_padded_cp_equals_unpadded_cp1_bitwise(pack, cp):
    """What the trainer compares: the padded contiguous-CP stream (no cotangent on the padding rows: the loss masks
    them) against CP=1 on the sequences as they are, unpadded. Every real row's output and input gradients are
    CP=1's bits, and every padding row's input gradients are exactly zero (of either sign) -- the gate's too. FLA's
    reverse scan leaves a ~1e-7 rounding residue in da there (``fla_backward.reverse_cumsum`` zeroes it), which the
    layer below would read as a cotangent on rows that have none: the 35B CP=2 input gradients would then differ
    from CP=1's."""
    hk, hv = SHAPES["35b-tp4"]
    lens = REAL_PACKS[pack]
    cu = padded_cu(lens, cp)
    real = torch.zeros(cu[-1], dtype=torch.bool, device=DEV)
    for start, n in zip(cu, lens):
        real[start:start + n] = True
    assert int((~real).sum()) > 0
    d = inputs(cu[-1], hk, hv, seed=17 + cp)
    d["do"][~real] = 0
    unpadded = {n: (t[real] if n in LEAVES + ("do",) else t) for n, t in d.items()}
    cu_real = [0]
    for n in lens:
        cu_real.append(cu_real[-1] + n)
    ref_o, ref_g = cp1(cu_real, unpadded)
    o, grads = cpk(cu, cp, d)
    assert bitwise_equal(o[real], ref_o), f"cp={cp}: real rows differ from the unpadded CP=1 forward"
    for n in LEAVES:
        tail = grads[n][~real]
        # a zero of either sign: the gate backward multiplies the zero by a negative factor (-0.0), and x + -0.0 is x
        assert bitwise_equal(grads[n][real], ref_g[n]) and not bool(tail.ne(0).any()), (
            f"cp={cp}: d{n} differs from the unpadded CP=1 gradient: {int((grads[n][real] != ref_g[n]).sum())} real "
            f"elements, {int(tail.ne(0).sum())}/{tail.numel()} nonzero padding elements (max "
            f"{float(tail.float().abs().max()):.3g})")


@pytest.mark.parametrize("shape", ["27b-tp4"])
def test_recompute_replays_the_plain_bits(shape):
    hk, hv = SHAPES[shape]
    for cp in (4, 8):
        cu = padded_cu(PACKS["mixed"], cp)
        d = inputs(cu[-1], hk, hv, seed=11)
        o, grads = cpk(cu, cp, d)
        o3, grads3 = cpk(cu, cp, d, mode="recompute")
        assert bitwise_equal(o3, o) and all(bitwise_equal(grads3[n], grads[n]) for n in grads)


def test_tp_and_cp_padding_keeps_cuts_aligned():
    """TP 4 x CP 8 host padding (lcm(tp*cp, 64) per sequence): forward + input gradients still CP=1's bits."""
    hk, hv = SHAPES["35b-tp4"]
    cp = 8
    cu = padded_cu([1500, 33, 4000], cp, tp=4)
    d = inputs(cu[-1], hk, hv, seed=5)
    ref_o, ref_g = cp1(cu, d)
    o, grads = cpk(cu, cp, d)
    assert bitwise_equal(o, ref_o) and all(bitwise_equal(grads[n], ref_g[n]) for n in LEAVES)


def test_an_unaligned_cut_is_refused_before_any_kernel():
    """A cut in the middle of a chunk would change the rank's chunks: refused by the plan check, not run."""
    hk, hv = SHAPES["35b-tp4"]
    cu = [0, 2 * 1000]   # cp=2 cuts at in-sequence offset 1000, not a multiple of 64
    d = inputs(cu[-1], hk, hv, seed=1)
    with pytest.raises(CpPlanError, match="multiple of 64"):
        cpk(cu, 2, d)


@pytest.mark.parametrize("mode", ["two_pass", "fused", "prepared"])
def test_every_prefill_mode_hands_off_exactly(mode):
    """The stateful trainer forward (an input record at a chunk boundary, the backward's saves) in each prefill
    plan: CP=k rows and input gradients == CP=1's, both forced to the same plan."""
    from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G

    hk, hv = SHAPES["27b-tp4"]
    with G._prefill_mode(mode):
        for cp in (2, 8):
            cu = padded_cu(PACKS["mixed"], cp)
            d = inputs(cu[-1], hk, hv, seed=21 + cp)
            ref_o, ref_g = cp1(cu, d)
            o, grads = cpk(cu, cp, d)
            assert bitwise_equal(o, ref_o) and all(bitwise_equal(grads[n], ref_g[n]) for n in LEAVES), cp


def test_cp_hand_off_steady_state_has_no_host_sync():
    """After a warm-up microbatch (kernel loads, per-device constants), a NEW microbatch --
    fresh plans, so nothing from the warm-up's per-plan device tensors is reused -- runs every rank's forward and
    backward under ``torch.cuda.set_sync_debug_mode("error")``: no blocking copy (the CPR state's S index,
    the plan's boundary tensors, the hand-off slot maps) and no device read anywhere in the CP hand-off."""
    hk, hv = SHAPES["27b-tp4"]
    cp = 2
    cu = padded_cu(PACKS["mixed"], cp)
    d = inputs(cu[-1], hk, hv, seed=31)
    cpk(cu, cp, d)  # warm-up
    o, grads = cpk(cu, cp, d, sync_check=True)
    ref_o, ref_g = cp1(cu, d)
    assert bitwise_equal(o, ref_o) and all(bitwise_equal(grads[n], ref_g[n]) for n in LEAVES)


@pytest.mark.parametrize("train", [("A_log",), ("A_log", "dt_bias"), ("q",), ()])
def test_frozen_inputs_pair_the_backward_on_the_production_core(train):
    """On the production CPR core: v frozen with A_log trainable (or only q, or nothing)
    pairs every backward message, and the trainable leaves' gradients still match CP=1 (inputs bitwise)."""
    from isoexec.ops.gdn.gdn_cpr_sm90.integration import gdn_core_stateful

    hk, hv = SHAPES["35b-tp4"]
    for cp in (2, 4):
        cu = padded_cu(PACKS["mixed"], cp)
        d = inputs(cu[-1], hk, hv, seed=41 + cp)
        ref_o, ref_g = cp1(cu, d)
        world = World(cu, cp)
        params = {n: d[n].detach().clone().requires_grad_(n in train) for n in PARAMS}
        leaves, outs = [], []
        for r in range(cp):
            core = make_cp_gdn_core(gdn_core_stateful(), transport_factory=world.factory(r), cp=cp, rank=r,
                                    site="g.core")
            lv = {n: d[n][world.rows(r)].detach().clone().requires_grad_(n in train) for n in LEAVES}
            leaves.append(lv)
            outs.append(core(*(lv[n] for n in LEAVES), params["A_log"], params["dt_bias"], world.cus[r]))
        for r in reversed(range(cp)):
            if outs[r].requires_grad:
                outs[r].backward(d["do"][world.rows(r)])
        assert not {k: len(q) for k, q in world.box.items() if q}, "unconsumed hand-off messages"
        assert bitwise_equal(torch.cat([o.detach() for o in outs]), ref_o)
        for n in train:
            if n in LEAVES:
                assert bitwise_equal(torch.cat([lv[n].grad for lv in leaves]), ref_g[n]), (cp, n)
            else:
                err = (params[n].grad - ref_g[n]).abs().max().item() / max(ref_g[n].abs().max().item(), 1e-6)
                assert err < 2e-2, (cp, n, err)
