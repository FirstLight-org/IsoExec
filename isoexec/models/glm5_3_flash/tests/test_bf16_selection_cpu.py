"""Default official-checkpoint serving dispatch and unsupported shape fallback."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from isoexec.models.glm5_3_flash import config, seams
from isoexec.models.glm5_3_flash.bf16 import Bf16CheckpointProjections
from isoexec.ops.moe.moe_sm100.grouped_linear import grouped_leaves, token_tile_for


def test_release_deployment_selects_bf16_provider_without_environment(monkeypatch):
    monkeypatch.delenv("ISOEXEC_GLM53_GROUPED_BF16", raising=False)
    deployment = config.Deployment.load(Path(config.__file__).parent / "deploy/node4x8_gsm8k_bf16.json")
    provider = seams.projections(deployment, geom=SimpleNamespace(checkpoint_fp8=False))
    assert isinstance(provider, Bf16CheckpointProjections)
    assert provider.grouped
    assert not provider._grouped_for(torch.empty(3, 4096, dtype=torch.bfloat16), None)
    monkeypatch.setenv("ISOEXEC_GLM53_GROUPED_BF16", "0")
    assert not seams.projections(deployment, geom=SimpleNamespace(checkpoint_fp8=False)).grouped


@pytest.mark.parametrize(
    "paired,n,k,leaves,want",
    [
        (True, 2048, 4096, 2, 32),
        (False, 4096, 2048, 1, 32),
        (True, 2048, 4096, 1, 0),
        (False, 4096, 2048, 2, 0),
        (True, 1536, 4096, 2, 0),
    ],
)
def test_projection_geometry_and_schedule(paired, n, k, leaves, want):
    kwargs = dict(width=n, k=k, paired=paired, leaves=leaves, experts=100)
    assert token_tile_for((10, 0), target_batch=128, routes=800, **kwargs) == want
    assert token_tile_for((9, 0), target_batch=128, routes=800, **kwargs) == 0
    no_target = grouped_leaves(n, k, paired, None)
    expected = 32 if (n, k) in {(2048, 4096), (4096, 2048)} and no_target == leaves == 1 else 0
    assert token_tile_for((10, 0), target_batch=None, routes=800, **kwargs) == expected
    assert token_tile_for((10, 0), target_batch=128, routes=801, **kwargs) == (64 if want else 0)
    assert token_tile_for((10, 0), target_batch=128, routes=1601, **kwargs) == (128 if want else 0)
    assert token_tile_for((10, 0), target_batch=128, routes=12800, **kwargs) == (128 if want else 0)
    assert token_tile_for((10, 0), target_batch=128, routes=12801, **kwargs) == 0


def test_generic_grouped_support_does_not_depend_on_tuned_projection_dimensions():
    assert grouped_leaves(1536, 4096, True, 128) in (1, 2, 4)
    assert grouped_leaves(4096, 1536, False, 128) in (1, 2, 4)
    assert grouped_leaves(128, 193, True, 128) is None


def test_replicated_graph_warms_the_same_descriptor_key_as_the_forward(monkeypatch):
    from isoexec.models.glm5_3_flash import grouped_bf16

    monkeypatch.delenv("ISOEXEC_GROUPED_BF16_TOKEN_TILE", raising=False)
    monkeypatch.setattr(grouped_bf16, "_geometry", lambda w, target: (
        (2048, 4096, True, 2), (4096, 2048, False, 1)))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    # An EP4 rank holds 72 routed experts and a shared expert. The allocation can hold all
    # 1,152 global slots, including when one owner receives every routed expert.
    expert = SimpleNamespace(gate=SimpleNamespace(master=SimpleNamespace(device="cuda")))
    w = SimpleNamespace(experts=[expert] * 73, cache={"grouped_bf16": {(128, (32, 32)): object()}})
    assert grouped_bf16.prepared(w, 128, 128 * 9, route_experts=289)
    assert not grouped_bf16.prepared(w, 128, 128 * 9)
    assert not grouped_bf16.prepared(w, 128, 1024 * 9, route_experts=289)


def test_input_gradient_amortizes_paired_weight_descriptors_over_device_waves():
    from isoexec.ops.moe.moe_sm100.owner_layout import projection_layout
    counts = (127, 0, 31, 63, 385, 0, 23)
    assert not projection_layout(counts,4096,4096,2,148).dx_tma
    assert projection_layout(tuple(8*n for n in counts),4096,4096,2,148).dx_tma
    assert not projection_layout(counts+(0,)*40,4096,4096,2,148).dx_tma

@pytest.mark.parametrize("declaration", [None, 1, 17, 67, 127, 129, 197, 319, 1537])
@pytest.mark.parametrize("rows", [101, 311, 631])
def test_actor_selection_uses_the_scheduled_projection_across_declarations(declaration, rows):
    from isoexec.ops.moe.moe_sm100.grouped_linear import measured_actor_projection

    for w, k, paired in ((2048, 4096, True), (4096, 2048, False)):
        leaves = grouped_leaves(w, k, paired, declaration)
        shape = dict(width=w, k=k, paired=paired, leaves=leaves, experts=9, target_batch=declaration)
        assert token_tile_for((10, 0), routes=rows, **shape) > 0
        assert measured_actor_projection((10, 0), w, k, paired, leaves, declaration)
        assert not measured_actor_projection((10, 0), w, k, paired, 4, declaration)
