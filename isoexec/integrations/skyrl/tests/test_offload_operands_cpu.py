"""The low-bit operands a step re-encodes reach the trainer's next forward through SkyRL's model offload.

SkyRL's offload keeps the first host copy of every ``requires_grad=False`` Parameter outside the DDP buffers and
restores it at every backload (it takes them for frozen). The V4.1 trainer's codes and scales are such Parameters,
re-encoded in place from the trained masters after each step, so the hook after the step must drop their copies.
"""
import inspect
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("megatron.core")


class _Component(nn.Module):
    """One FP8 projection's operand (codes, scale) beside a Parameter that is frozen for real."""

    def __init__(self):
        super().__init__()
        self.codes = nn.Parameter(torch.zeros(4, 8, dtype=torch.uint8), requires_grad=False)
        self.scale = nn.Parameter(torch.zeros(4, 1, dtype=torch.uint8), requires_grad=False)
        self.table = nn.Parameter(torch.zeros(4, 8, dtype=torch.uint8), requires_grad=False)
        op = SimpleNamespace(codes=self.codes, scale=self.scale)
        op.stored = lambda: [op.codes, op.scale]          # requant.Operand.stored: the codes held and the scale
        self.__dict__["_operands"] = SimpleNamespace(operands=[op])

    def weight_operands(self):
        return self._operands


def _offload(module):
    """SkyRL's rule for a frozen Parameter (``offload_megatron_model_to_cpu``): the first host copy is kept."""
    for _, parameter in module.named_parameters():
        if not parameter.requires_grad and parameter.data.numel():
            if getattr(parameter, "_offload_cpu_data", None) is None:
                parameter._offload_cpu_data = parameter.data.detach().clone()
            parameter.data = torch.empty(0, dtype=parameter.dtype)


def _backload(module):
    for _, parameter in module.named_parameters():
        if hasattr(parameter, "_offload_cpu_data") and parameter.data.numel() == 0:
            parameter.data = parameter._offload_cpu_data.clone()


def test_skyrl_offload_keeps_the_first_host_copy_of_frozen_parameters():
    utils = pytest.importorskip("skyrl.backends.skyrl_train.distributed.megatron.megatron_utils")
    source = inspect.getsource(utils.offload_megatron_model_to_cpu)
    # The rule the hook answers: a Parameter that already has ``_offload_cpu_data`` is not copied again.
    assert "not param.requires_grad" in source and "_offload_cpu_data is not None" in source


def test_step_hook_drops_the_host_copies_of_re_encoded_operands(monkeypatch):
    from isoexec.integrations.skyrl import megatron
    from isoexec.runtimes.megatron import optimizer, replicas

    root = nn.Module()
    root.layer = _Component()
    model = SimpleNamespace(actor_module=[root])
    _offload(root)                           # after the trainer's init
    _backload(root)

    def step(modules):                       # the step's requant, in place
        with torch.no_grad():
            root.layer.codes.fill_(7)
            root.layer.scale.fill_(127)

    monkeypatch.setattr(optimizer, "finish_native_optimizer_step", step)
    monkeypatch.setattr(replicas, "check_after_optimizer_step", lambda modules: None)
    megatron.finish_optimizer_step(model)
    _offload(root)                           # the colocated engine generates
    _backload(root)                          # the next step's forward

    assert torch.equal(root.layer.codes, torch.full((4, 8), 7, dtype=torch.uint8))
    assert torch.equal(root.layer.scale, torch.full((4, 1), 127, dtype=torch.uint8))
    assert "_offload_cpu_data" in vars(root.layer.table)       # frozen for real: its copy is kept


def test_without_the_hook_the_backload_restores_the_load_bytes():
    root = nn.Module()
    root.layer = _Component()
    _offload(root)
    _backload(root)
    with torch.no_grad():
        root.layer.codes.fill_(7)
    _offload(root)
    _backload(root)
    assert int(root.layer.codes.max()) == 0
