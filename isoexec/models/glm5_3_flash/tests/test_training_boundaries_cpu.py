"""The trainer's empty table pullback and ordered duplicate-ID accumulation."""
import torch

from isoexec.models.glm5_3_flash import layers


def check_embedding(device):
    for ids in ([], [1], [3, 1, 3, 4, 1], [2] * 65 + [1, 3, 2]):
        index = torch.tensor(ids, device=device, dtype=torch.long)
        weights = torch.arange(5 * 131, device=device, dtype=torch.bfloat16).reshape(5, 131).requires_grad_()
        streams = layers.embed(weights, index, 4)
        assert torch.equal(streams, weights[index, None].expand(-1, 4, -1))
        grad = torch.randn((len(ids), 4, 131), generator=torch.Generator().manual_seed(34)).to(device, torch.bfloat16)
        if len(ids) >= 64:
            grad[:3, :, 0] = torch.tensor([2**24, 1, -(2**24)], device=device)[:, None].bfloat16()
        (dw,) = torch.autograd.grad(streams, weights, grad)
        expect = torch.zeros_like(weights, dtype=torch.float32)
        per_token = grad.sum(1)
        for i, token in enumerate(ids):
            expect[token] += per_token[i].float()
        assert torch.equal(dw.view(torch.int16), expect.bfloat16().view(torch.int16))


def check_hyperhead(device):
    for count, width, rows in ((4, 4096, 8), (3, 131, 7), (4, 128, 0)):
        gen = torch.Generator().manual_seed(234)
        x = torch.randn((rows, count, width), generator=gen).to(device, torch.bfloat16).requires_grad_()
        dy = torch.randn((rows, width), generator=gen).to(device, torch.bfloat16)
        if rows:
            dy[0, 0] = -0.0
        with torch.inference_mode():
            serving = layers.hyperhead(x)
        y = layers.hyperhead(x)
        (gx,) = torch.autograd.grad(y, x, dy)
        ref = x.detach().float()[:, 0]
        for slot in range(1, count):
            ref = ref + x.detach().float()[:, slot]
        ref = (ref / count).bfloat16()
        dx = (dy.float() / count).bfloat16()[:, None].expand_as(x)
        assert torch.equal(serving.view(torch.int16), ref.view(torch.int16))
        assert torch.equal(y.view(torch.int16), ref.view(torch.int16))
        assert torch.equal(gx.view(torch.int16), dx.view(torch.int16))


def test_empty_and_duplicate_embedding_cpu():
    check_embedding("cpu")


def test_ordered_hyperhead_cpu():
    check_hyperhead("cpu")
