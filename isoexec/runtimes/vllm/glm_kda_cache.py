"""The scheduled KDA record and convolution window in vLLM-owned Mamba pages."""

from dataclasses import replace

from torch import nn
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from isoexec.ops.kda.glm_sm100.engine import KdaStatePool
from isoexec.ops.kda.glm_sm100.spec import CHUNK_LENGTH

from .validation import uses_v2_model_runner


def native_state_shapes(local_heads):
    conv, records = KdaStatePool.state_shapes(1, local_heads)
    return (conv if is_conv_state_dim_first() else conv[::-1]), records


class ScheduledKdaMetadataBuilder(GDNAttentionMetadataBuilder):
    """GDN metadata for the scheduled KDA layers, staged once per step rather than once per layer group.

    Under Model Runner V2's align mode the runner computes every group's state slots in one launch into a buffer
    that stays at one address across steps, and its padded rows come from zeroed block-table rows, the null block.
    A decode lane reads its slot straight from that buffer, so a decode step copies no per-group slot vector into
    a graph buffer, and every group after the first only re-slices the shared metadata (vLLM's block-table reuse).
    A step in which every request decodes one token gets the stock metadata without the stock host analysis.
    Prefill and mixed steps keep the stock metadata."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        if device.type == "cuda" and uses_v2_model_runner(vllm_config):
            self.supports_update_block_table = True
            self.mamba_aligned_state_indices = None

    def _aligned_slots(self):
        """The runner's aligned slot rows for this group ``[requests, 1]``, or None outside V2's align mode."""
        aligned = getattr(self, "mamba_aligned_state_indices", None)
        if (aligned is None or self.vllm_config.cache_config.mamba_cache_mode != "align" or aligned.dim() != 2
                or aligned.shape[1] != 1):
            return None
        return aligned

    def _stage_decode(self, num_prefills, num_decodes, num_spec_decodes):
        if self._aligned_slots() is not None and num_prefills == 0 and num_spec_decodes == 0:
            return False
        return super()._stage_decode(num_prefills, num_decodes, num_spec_decodes)

    def build(self, common_prefix_len, common_attn_metadata, num_accepted_tokens=None,
              num_decode_draft_tokens_cpu=None, fast_build=False):
        m = common_attn_metadata
        aligned = self._aligned_slots()
        prefilling = m.is_prefilling
        # Exactly the stock result of a step whose every request decodes one token (no first chunk among
        # them, no speculative rows): all requests are decodes and their slots are the aligned rows.
        if (aligned is not None and not self.use_spec_decode and m.max_query_len <= 1
                and (prefilling is None or (not prefilling.is_cuda and not bool(prefilling.any())))):
            return GDNAttentionMetadata(
                num_prefills=0, num_prefill_tokens=0, num_decodes=m.num_reqs, num_decode_tokens=m.num_actual_tokens,
                num_spec_decodes=0, num_spec_decode_tokens=0, num_actual_tokens=m.num_actual_tokens,
                non_spec_query_start_loc=m.query_start_loc, non_spec_state_indices_tensor=aligned[: m.num_reqs, 0])
        return super().build(common_prefix_len, m, num_accepted_tokens, num_decode_draft_tokens_cpu, fast_build)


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
