"""DeepSeek-V4.1 dense FP8 projection on SM100 (native vLLM 0.33 MXFP8 precision, Policy 7.4 schedule).

``ops.py`` is the GPU path, ``reference.py`` the CPU statement of its reducers, ``deployment.py`` the declaration and
the schedules the policy gives for it. Importing this package never builds CUDA.
"""
