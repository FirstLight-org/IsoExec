"""The scheduled KDA record and convolution window in vLLM-owned Mamba pages."""

from dataclasses import replace

from torch import nn
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.kv_cache_layout import KVCacheLayout

from .engine import KdaStatePool
from .spec import CHUNK_LENGTH


def native_state_shapes(local_heads):
    conv, records = KdaStatePool.state_shapes(1, local_heads)
    return (conv if is_conv_state_dim_first() else conv[::-1]), records


class ScheduledKdaBackend(GDNAttentionBackend):
    @classmethod
    def supported_kv_cache_layouts(cls):
        return (KVCacheLayout.BLHNC,)


class ScheduledKdaStateLayer(nn.Module, MambaBase):
    def __init__(self, name, local_heads, compilation_config):
        super().__init__()
        self.layer_name = self.prefix = name
        self.heads = local_heads
        self.kv_cache = ()
        context = compilation_config.static_forward_context
        if name in context:
            raise ValueError(f"duplicate cache layer {name}")
        context[name] = self

    @property
    def mamba_type(self):
        return MambaAttentionBackendEnum.GDN_ATTN

    def get_attn_backend(self):
        return ScheduledKdaBackend

    def get_state_shape(self):
        return native_state_shapes(self.heads)

    def get_state_dtype(self):
        return KdaStatePool.state_dtypes()

    def get_prefill_checkpoint_alignment(self):
        return CHUNK_LENGTH

    def get_kv_cache_spec(self, config):
        spec = super().get_kv_cache_spec(config)
        # The BF16 sparse leaf addresses latent pages by 512-channel rows. All
        # groups overlay this arena, so request a whole 1024-byte block stride.
        stride = ((spec.page_size_bytes + 1023) // 1024) * 1024
        return replace(spec, page_size_padded=stride, num_prefill_checkpoint_blocks=1,
                       prefill_checkpoint_alignment=self.get_prefill_checkpoint_alignment())

    def bind_kv_cache(self, raw):
        super().bind_kv_cache(raw)
        conv, records = self.kv_cache
        if not is_conv_state_dim_first():
            conv = conv.transpose(-1, -2)
        self.pool = KdaStatePool(records.shape[0], self.heads, dtype=conv.dtype, device=records.device,
                                 records=records, conv=conv)
