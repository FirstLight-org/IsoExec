"""DeepSeek-V4.1 low-bit: the quantizers of native vLLM 0.33's SM100 program, by name (recipe ``sm100_ckpt_actor``).

Native's low-bit program has one activation scale rule per producing kernel family and one per cache record; IsoExec
uses exactly these (``docs/v41-native-precision.md``, rows cited per function in ``spec.py``). ``reference.py`` is
the CPU statement of each one in binary64 with explicit rounding; the GPU producers are gated byte for byte against
it, and each is gated against its native producer. Importing this package never builds CUDA.
"""
