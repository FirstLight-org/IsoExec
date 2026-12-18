"""GPU regression: engine decode FC1 and trainer FC1 put the operands in opposite wgmma roles.

gathered_fc1 R16 issues wgmma(acc, W, X) (the weight is the 64-row A operand), wide_fc1 issues
wgmma(acc, X, W). The bits agree on H100 because the wgmma step is symmetric in its operand vectors (the
alloy SM90 core's measured law ``mma_operand_swap``); this pins it on the production kernels with a wide
exponent spread, where any order difference inside an atom would show."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                                reason="SM90 only")


@pytest.mark.parametrize("seed", [0, 1])
def test_engine_decode_fc1_equals_trainer_fc1(seed):
    from isoexec.ops.moe.moe_sm90 import ops

    torch.manual_seed(seed)
    E, H, N = 4, 2048, 4096
    gu = (torch.randn(E, 128, H, device="cuda") * torch.exp(torch.randn(E, 128, 1, device="cuda") * 2) * 0.02).bfloat16()
    x = (torch.randn(N, H, device="cuda") * torch.exp(torch.randn(N, H, device="cuda") * 3)).bfloat16()
    ids = torch.randint(0, E, (N, 1), device="cuda", dtype=torch.int32)
    ones = torch.ones(N, 1, device="cuda")
    s, _, plan = ops.window_route_plan(ids, ones, E)
    trainer = torch.empty(N, 64, device="cuda", dtype=torch.bfloat16)
    trainer[s] = ops.fc1_glu(x[s].contiguous(), gu, plan)  # rows >> 64 E: wide_fc1, tokens as A
    for chunk in (16, 64, 200):  # R16 gathered (weight as A) and R64 gathered
        for lo in range(0, N, chunk * 9):
            xc, ic = x[lo:lo + chunk], ids[lo:lo + chunk]
            sc, _, pc = ops.window_route_plan(ic, ones[:len(ic)], E)
            engine = ops._fc1_from_routes(xc, gu, pc, sc, ic, None)
            assert torch.equal(engine.view(torch.int16), trainer[lo:lo + chunk][sc].view(torch.int16)), (chunk, lo)
