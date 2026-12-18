"""verl module locations across its package reorganization (verl #8978).

verl moved its Megatron, vLLM and utility modules (``verl.models.mcore`` -> ``verl.workers.engine.megatron.models``,
``verl.workers.rollout.vllm_rollout`` -> ``verl.workers.rollout.vllm``, ``verl.utils.device`` ->
``verl.utils.distributed.device``, ...) without compatibility aliases. :func:`verl_module` imports the current
location and falls back to the previous one, so the integration runs on verl checkouts from either side of
the move. Only a missing candidate module itself falls through; any other import error is raised.
"""

from __future__ import annotations

import importlib
from types import ModuleType

#: key -> (current module, previous module)
MODULES: dict[str, tuple[str, str]] = {
    "config": ("verl.utils.misc.config", "verl.utils.config"),
    "device": ("verl.utils.distributed.device", "verl.utils.device"),
    "tensordict_utils": ("verl.utils.tensor.tensordict_utils", "verl.utils.tensordict_utils"),
    "torch_dtypes": ("verl.utils.tensor.torch_dtypes", "verl.utils.torch_dtypes"),
    "megatron_utils": ("verl.workers.engine.megatron.utils.megatron_utils", "verl.utils.megatron_utils"),
    "megatron_optimizer": ("verl.workers.engine.megatron.utils.optimizer", "verl.utils.megatron.optimizer"),
    "megatron_tensor_parallel": ("verl.workers.engine.megatron.utils.tensor_parallel",
                                 "verl.utils.megatron.tensor_parallel"),
    "mcore_model_forward": ("verl.workers.engine.megatron.models.model_forward", "verl.models.mcore.model_forward"),
    "mcore_util": ("verl.workers.engine.megatron.models.util", "verl.models.mcore.util"),
    "vllm_async_server": ("verl.workers.rollout.vllm.vllm_async_server",
                          "verl.workers.rollout.vllm_rollout.vllm_async_server"),
    "vllm_utils": ("verl.workers.rollout.vllm.utils.vllm_utils", "verl.workers.rollout.vllm_rollout.utils"),
    "bucketed_weight_transfer": ("verl.workers.rollout.vllm.utils.bucketed_weight_transfer",
                                 "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer"),
}


def _missing_itself(error: ModuleNotFoundError, name: str) -> bool:
    """True when ``error`` reports ``name`` or one of its parent packages, not a dependency it imports."""
    return error.name is not None and (name == error.name or name.startswith(error.name + "."))


def verl_module(key: str) -> ModuleType:
    """The verl module registered under ``key``, from its current location or else its previous one."""
    candidates = MODULES[key]
    for name in candidates:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as error:
            if not _missing_itself(error, name):
                raise
    raise ModuleNotFoundError(f"verl provides none of {', '.join(candidates)}", name=candidates[0])


__all__ = ["MODULES", "verl_module"]
