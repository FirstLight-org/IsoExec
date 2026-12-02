"""The weight stream walks the same tensors on every rank: Megatron's ``shared`` mark excludes only the PP-tied head
replica (``shared_embedding``), never the EP-replicated router and shared expert, which the trainer also marks
``shared`` on EP ranks but the first (gradient-norm deduplication)."""
import torch
from torch import nn

from isoexec.sync.weight_source import IsoExecWeightSource


def _source(module: nn.Module) -> IsoExecWeightSource:
    source = object.__new__(IsoExecWeightSource)
    source._module, source._head_name = module, None
    return source


def test_ep_replicated_parameters_marked_shared_stay_in_the_stream():
    module = nn.Module()
    module.router = nn.Parameter(torch.zeros(4, 2))
    module.tied_head = nn.Parameter(torch.zeros(3, 2))
    module.dense = nn.Parameter(torch.zeros(2, 2))
    module.router.allreduce, module.router.ep_replicated, module.router.shared = False, True, True
    module.tied_head.shared, module.tied_head.shared_embedding = True, True
    names = [logical for _, logical, _ in _source(module)._parameters()]
    assert names == ["router", "dense"]
