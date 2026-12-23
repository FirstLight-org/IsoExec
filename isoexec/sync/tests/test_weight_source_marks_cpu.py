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


def test_a_parameter_derived_on_use_streams_its_derived_value():
    """A trainer Parameter whose value is derived on use (``_isoexec_derived``: the low-bit codes freed at the load)
    is described and shipped as that value: its shape and dtype without deriving, then the derived tensor."""
    from isoexec.sync.weight_source import _local, _local_meta

    class Codes:
        shape, dtype = (4, 8), torch.int8

        def __call__(self):
            return torch.arange(32, dtype=torch.int8).view(4, 8)

    held = nn.Parameter(torch.ones(2, 2), requires_grad=False)
    freed = nn.Parameter(torch.empty(0, dtype=torch.int8), requires_grad=False)
    freed._isoexec_derived = Codes()
    assert _local(held) is not held and torch.equal(_local(held), held) and _local_meta(held) is held
    meta = _local_meta(freed)
    assert meta.is_meta and tuple(meta.shape) == (4, 8) and meta.dtype == torch.int8
    assert torch.equal(_local(freed), Codes()())
