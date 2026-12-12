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


def cpk(cu, cp, d, *, mode=None):
    from isoexec.ops.gdn.gdn_cpr_sm90.integration import gdn_core_stateful

    world = World(cu, cp)
    params = {n: d[n].detach().clone().requires_grad_(True) for n in PARAMS}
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
