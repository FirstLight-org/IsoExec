"""Direct-release KDA has graph-stable serving weights across updates."""
from types import SimpleNamespace

import pytest
import torch

from isoexec.models.glm5_3_flash.layers import GlmKda, KdaWeights


@pytest.mark.parametrize("checkpoint_fp8", [True, False])
def test_release_serving_operands_and_refresh(checkpoint_fp8):
    heads, hidden = 8, 32
    dim = heads * 128
    def bf16(*shape):
        return torch.randn(shape, dtype=torch.bfloat16)
    geometry = SimpleNamespace(checkpoint_fp8=checkpoint_fp8, linear_num_heads=64, linear_head_dim=128,
                               hidden=hidden, rms_norm_eps=1e-6, linear_gate_lower_bound=-5.)
    w = KdaWeights(q_proj=bf16(dim, hidden), k_proj=bf16(dim, hidden), v_proj=bf16(dim, hidden),
                   f_a_proj=bf16(128, hidden), g_a_proj=bf16(128, hidden), b_proj=bf16(heads, hidden),
                   f_b_proj=bf16(dim, 128), g_b_proj=bf16(dim, 128), o_proj=bf16(hidden, dim),
                   q_conv=torch.rand(dim, 4), k_conv=torch.rand(dim, 4), v_conv=torch.rand(dim, 4),
                   A_log=torch.rand(heads), dt_bias=torch.rand(dim), o_norm=bf16(128))
    layer = GlmKda(geometry, w, SimpleNamespace(rank=0, size=8))
    shard = layer._shard(False)
    assert (shard.w_in is None) == checkpoint_fp8
    pointers = {k: t.data_ptr() for k,t in vars(shard).items() if torch.is_tensor(t)}
    for t in vars(w).values():
        t.copy_(torch.rand_like(t))
    layer.refresh()
    assert pointers == {k: t.data_ptr() for k,t in vars(shard).items() if torch.is_tensor(t)}
    assert torch.equal(shard.w_qkv, torch.cat([w.q_proj, w.k_proj, w.v_proj]))
    if not checkpoint_fp8:
        assert torch.equal(shard.w_in, torch.cat([shard.w_qkv, w.f_a_proj, w.g_a_proj, w.b_proj]))
        assert torch.equal(shard.w_fg, torch.stack([w.f_b_proj, w.g_b_proj]))
    assert layer._shard(False) is shard
    assert layer._shard(True).w_in is None
