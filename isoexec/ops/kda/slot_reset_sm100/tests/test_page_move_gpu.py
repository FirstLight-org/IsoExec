"""Physical padding, shared immutable sources and graph replays of KDA prefix transitions."""
import pytest
import torch

from isoexec.ops.kda.slot_reset_sm100 import transition_decode_pages
from isoexec.ops.kda.tests._fixtures import require_sm100


@pytest.mark.parametrize('offset,width,stride', [(0, 256, 288), (1, 73, 79)])
def test_transition_graph_bytes_and_slots(offset, width, stride):
    require_sm100()
    storage = (torch.arange(10 * stride, device='cuda') % 239).byte().reshape(10, stride)
    pages = storage[:, offset:offset+width]
    original = storage.clone()
    table = torch.tensor([[0, 4], [2, 5], [2, 6], [3, 7], [1, 8], [0, 9]], device='cuda', dtype=torch.int32)
    positions = torch.tensor([0, 64, 64, 67, 64, 64], device='cuda')
    valid = torch.tensor([True, True, True, True, False, True], device='cuda')
    transition_decode_pages(pages, table, positions, valid, 64)
    storage.copy_(original)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        slots = transition_decode_pages(pages, table, positions, valid, 64)
    graph.replay()
    expected = original.clone()
    expected[5:7, offset:offset+width] = original[2, offset:offset+width]
    assert torch.equal(expected, storage)
    assert slots.tolist() == [0, 5, 6, 7, 0, 9]
    storage.copy_(original)
    positions.fill_(0)
    valid.fill_(True)
    table[:, 0] = torch.arange(3, 9, device='cuda', dtype=torch.int32)
    graph.replay()
    expected = original.clone()
    expected[3:9, offset:offset+width].zero_()
    assert torch.equal(expected, storage)
    assert slots.tolist() == list(range(3, 9))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason='requires two allocated CUDA devices')
def test_transition_uses_pages_device():
    require_sm100()
    with torch.cuda.device(0):
        pages = torch.full((3, 64), 121, device='cuda:1', dtype=torch.uint8)
        table = torch.tensor([[2]], dtype=torch.int32, device='cuda:1')
        positions = torch.zeros(1, dtype=torch.int64, device='cuda:1')
        valid = torch.ones(1, dtype=torch.bool, device='cuda:1')
        slots = transition_decode_pages(pages, table, positions, valid, 64)
        assert slots.device == pages.device and slots.item() == 2
        assert torch.all(pages[:2] == 121) and torch.all(pages[2] == 0)
        assert torch.cuda.current_device() == 0
