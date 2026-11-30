"""Register the per-benchmark vLLM observer only when this process inherits the requested log path."""
import os
if os.environ.get("GLM_VLLM_EVENTS"):
    from glm_vllm_observer import install
    install()
