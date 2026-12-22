"""The multimodal processor SGLang's TokenizerManager builds for ``SglangModel``.

When the checkpoint config has a vision or audio config (Qwen3.5 does), the TokenizerManager looks up a
multimodal processor by ``architectures`` and refuses to start without one. ``SglangModel`` gets an
instance of the class SGLang registers for the checkpoint's own architecture, so the tokenizer process
holds the same processor as for SGLang's own model. Media processing is refused per request: the native
model runs text only, and an image, video or audio request would otherwise reach it as placeholder
token IDs.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import ClassVar

from sglang.srt.managers.multimodal_processor import get_mm_processor_cls
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor

from ..entry import SglangModel


async def _refuse_media(*args, **kwargs):
    raise ValueError("SglangModel serves text only: requests with image, video or audio data are refused")


class SglangModelProcessor(BaseMultimodalProcessor):
    """Registers ``SglangModel``; construction returns the checkpoint architecture's processor."""

    models: ClassVar[list[type]] = [SglangModel]

    def __new__(cls, hf_config, *args, **kwargs):
        settings = getattr(hf_config, "isoexec", None)
        raw = settings.get("raw_model_config") if isinstance(settings, Mapping) else None
        architectures = raw.get("architectures") if isinstance(raw, Mapping) else None
        if not architectures:
            raise ValueError("SglangModelProcessor requires isoexec.raw_model_config.architectures")
        checkpoint_cls = get_mm_processor_cls(SimpleNamespace(architectures=list(architectures)))
        if checkpoint_cls is None:
            raise ValueError(f"SGLang registers no multimodal processor for {list(architectures)}")
        # Not an instance of cls, so Python skips __init__; the instance keeps the checkpoint's class.
        processor = checkpoint_cls(hf_config, *args, **kwargs)
        processor.process_mm_data_async = _refuse_media
        return processor
