"""The device combine of the low-bit fixed-order exchange (``moe_sm100.combine_lowbit``, reached through
``ep_lowbit.combine``) is MegaMoE's canonical combine as ``lowbit_reference.combine`` states it, bit for bit: adversarial
values (subnormal inputs, products and sums under FTZ, signed zeros, exact cancellation, FP32 midpoints of the FMA,
huge magnitudes), skipped slots, rows with no routed slot, tied ids, every slot order, strided id / weight tables and
k in {1, 2, 4, 6, 8}. The byte equality to the MegaMoE kernel itself is gated on a release layer by
``_lowbit_fixed_order_child.py``."""
import pytest
import torch

from isoexec.ops.moe.deepseek_v41_sm100 import ep_lowbit
from isoexec.ops.moe.deepseek_v41_sm100 import lowbit_reference as ref

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

H = 512


def _bits(t):
    return t.contiguous().view(torch.int16)


def _case(T, k, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(64, generator=g)[:k] for _ in range(T)]).to(torch.int32)
    w = torch.rand(T, k, generator=g) * 1.5 + 0.05
    y = (torch.randn(T, k, H, generator=g) * 4).bfloat16()
    shared = torch.randn(T, H, generator=g).bfloat16()
    if T > 6:
        ids[3, :] = -1                                                    # shared only
        ids[5, ::2] = -1                                                  # skipped slots
        y[0, :, :8] = torch.tensor([1e-39, -1e-39, 0.0, -0.0, 3e38, -3e38, 1e-38, 2.0 ** -126]).bfloat16()
        w[0, :] = torch.tensor([0.5, 1e-3, 1.0, 1.0, 1e-30, 1.25, 2.0, 0.75])[:k]
        if k > 1:
            y[1, 1] = -y[1, 0]                                            # exact cancellation
            w[1, 1] = w[1, 0]
            ids[6, 1] = ids[6, 0]                                         # tied ids: slot order
        shared[2, :4] = torch.tensor([-0.0, 0.0, -0.0, 1e-40]).bfloat16()
        y[4] = torch.ldexp(torch.ones(k, H), torch.randint(-140, -110, (k, H), generator=g)).bfloat16()
    if T > 7 and k > 1:                                                   # an FP32 midpoint of the FMA
        ids[7, :2] = torch.tensor([0, 1], dtype=torch.int32)
        w[7, :2] = torch.tensor([1.0 + 2.0 ** -8, 5237765 * 2.0 ** -22])
        y[7, 0, :], y[7, 1, :] = 1.0, 205 * 2.0 ** -32
        shared[7] = 0.0
        if k > 2:
            ids[7, 2:] = -1
    return ids, w, y, shared


@pytest.mark.parametrize("k", [1, 2, 4, 6, 8])
@pytest.mark.parametrize("T", [1, 9, 300])
def test_kernel_is_the_combine_statement(T, k):
    ids, w, y, shared = _case(T, k, 10 * T + k)
    want = ref.combine(ids.long(), w, y.float(), shared.float()).bfloat16()
    rows = y.reshape(T * k, H)
    perm = torch.randperm(T * k, generator=torch.Generator().manual_seed(T))   # rows in any buffer order
    index = torch.argsort(perm).to(torch.int32).view(T, k)
    rows = rows[perm]
    # the router's table: [T, k + 1] (the shared column last), sliced to k columns -> strided tables
    ids_ext = torch.cat((ids, torch.full((T, 1), 64, dtype=torch.int32)), 1).cuda()
    w_ext = torch.cat((w, torch.ones(T, 1)), 1).cuda()
    got = ep_lowbit.combine(ids_ext[:, :k], w_ext[:, :k], rows.cuda(), index.cuda(), shared.cuda())
    assert torch.equal(_bits(got.cpu()), _bits(want))
    stmt = ep_lowbit.combine_statement(ids.cuda(), w.cuda(), rows.cuda(), index.cuda(), shared.cuda())
    assert torch.equal(_bits(stmt.cpu()), _bits(want))
    slot = torch.argsort(torch.rand(T, k, generator=torch.Generator().manual_seed(k)), dim=1)
    got2 = ep_lowbit.combine(ids.gather(1, slot).cuda(), w.gather(1, slot).cuda(), rows.cuda(),
                             index.gather(1, slot).cuda(), shared.cuda())      # slot order never orders sums
    if T > 6 and k > 1:
        ties = torch.ones(T, dtype=torch.bool)
        ties[6] = False                                                   # equal ids sum in slot order
        assert torch.equal(_bits(got2.cpu()[ties]), _bits(want[ties]))
    else:
        assert torch.equal(_bits(got2.cpu()), _bits(want))
    if T > 7 and k > 1:
        assert got[7, 0].item() == 1.0 + 2.0 ** -7                        # one rounding, not two


def test_empty_and_refusals():
    dev = "cuda"
    empty = ep_lowbit.combine(torch.empty(0, 6, dtype=torch.int32, device=dev), torch.empty(0, 6, device=dev),
                              torch.empty(0, H, dtype=torch.bfloat16, device=dev),
                              torch.empty(0, 6, dtype=torch.int32, device=dev),
                              torch.empty(0, H, dtype=torch.bfloat16, device=dev))
    assert empty.shape == (0, H)
    with pytest.raises(RuntimeError, match="not instantiated"):
        ep_lowbit.combine(torch.zeros(1, 3, dtype=torch.int32, device=dev), torch.zeros(1, 3, device=dev),
                          torch.zeros(3, H, dtype=torch.bfloat16, device=dev),
                          torch.zeros(1, 3, dtype=torch.int32, device=dev),
                          torch.zeros(1, H, dtype=torch.bfloat16, device=dev))
