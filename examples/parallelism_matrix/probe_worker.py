"""Observe p2p calls recorded into vLLM decode CUDA graphs (evidence only; values unchanged)."""

from __future__ import annotations

import torch
from vllm.v1.worker.gpu_worker import Worker


class ProbeWorker(Worker):
    _pm_captured_p2p: int = 0

    def init_device(self) -> None:
        super().init_device()
        # vLLM's ordered-CP module imported ring_gather by name, so patch that reference.
        from isoexec.runtimes.vllm import _ordered_cp

        self._pm_captured_p2p = 0
        original = _ordered_cp.ring_gather

        def ring_gather(tensor: torch.Tensor, group: torch.distributed.ProcessGroup) -> torch.Tensor:
            capturing = torch.cuda.is_current_stream_capturing()
            output = original(tensor, group)
            if capturing:
                self._pm_captured_p2p += 1
            return output

        _ordered_cp.ring_gather = ring_gather
