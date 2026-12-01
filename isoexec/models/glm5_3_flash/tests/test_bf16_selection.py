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
    assert token_tile_for((10, 0), target_batch=None, routes=800, **kwargs) == 0
    assert token_tile_for((10, 0), target_batch=128, routes=801, **kwargs) == 0


def test_generic_grouped_support_does_not_depend_on_tuned_projection_dimensions():
    assert grouped_leaves(1536, 4096, True, 128) in (1, 2, 4)
    assert grouped_leaves(4096, 1536, False, 128) in (1, 2, 4)
    assert grouped_leaves(128, 193, True, 128) is None
