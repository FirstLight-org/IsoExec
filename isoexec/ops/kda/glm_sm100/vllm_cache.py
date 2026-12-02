"""The scheduled KDA record and convolution window in vLLM-owned Mamba pages."""

from dataclasses import replace

from torch import nn
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend, GDNAttentionMetadataBuilder
from vllm.v1.kv_cache_layout import KVCacheLayout

from .engine import KdaStatePool
from .spec import CHUNK_LENGTH


def native_state_shapes(local_heads):
    conv, records = KdaStatePool.state_shapes(1, local_heads)
    return (conv if is_conv_state_dim_first() else conv[::-1]), records


class ScheduledKdaMetadataBuilder(GDNAttentionMetadataBuilder):
    """GDN metadata for the scheduled KDA layers, staged once per step rather than once per layer group.

    Under Model Runner V2's align mode the runner computes every group's state slots in one launch into a buffer
    that stays at one address across steps, and its padded rows come from zeroed block-table rows, the null block.
    A decode lane reads its slot straight from that buffer, so a decode step copies no per-group slot vector into
    a graph buffer, and every group after the first only re-slices the shared metadata (vLLM's block-table reuse).
    Prefill and mixed steps keep the stock metadata."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        if vllm_config.use_v2_model_runner and device.type == "cuda":
            self.supports_update_block_table = True
            self.mamba_aligned_state_indices = None

    def _stage_decode(self, num_prefills, num_decodes, num_spec_decodes):
        aligned = getattr(self, "mamba_aligned_state_indices", None)
        if (aligned is not None and num_prefills == 0 and num_spec_decodes == 0
                and self.vllm_config.cache_config.mamba_cache_mode == "align"
                and aligned.dim() == 2 and aligned.shape[1] == 1):
            return False
        return super()._stage_decode(num_prefills, num_decodes, num_spec_decodes)


class ScheduledKdaBackend(GDNAttentionBackend):
    @classmethod
    def supported_kv_cache_layouts(cls):
        return (KVCacheLayout.BLHNC,)

    @staticmethod
    def get_builder_cls():
        return ScheduledKdaMetadataBuilder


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
