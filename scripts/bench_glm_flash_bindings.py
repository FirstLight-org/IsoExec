"""Switch a paired benchmark between its stock runtime and the scheduled IsoExec GEMM provider."""

import torch


class BenchmarkBindings:
    """Restore stock ATen CUDA registrations and any active vLLM symbols between benchmark arms."""

    operators = ("aten::mm", "aten::addmm", "aten::bmm", "aten::bmm.dtype")

    def __init__(self):
        from isoexec.models.deepseek_v4_1_flash import providers
        from isoexec.ops.mm import mm_runtime_seam

        if providers._GEMM_LIB is not None:
            raise RuntimeError("the BF16 native control needs a fresh process before IsoExec provider installation")
        self.providers = providers
        self.module = mm_runtime_seam._runtime_module()
        self.stock = {k: getattr(self.module, k) for k in ("matmul_persistent", *mm_runtime_seam._REBIND_WRAPPERS)
                      if self.module is not None and hasattr(self.module, k)}
        self.dispatch = self._dispatch()
        self.installed = False
        self.iso_symbols = {}
        self.restorations = 0

    @classmethod
    def _dispatch(cls):
        return {op: next(line for line in torch._C._dispatch_dump_table(op).splitlines() if line.startswith("CUDA:"))
                for op in cls.operators}

    def native(self):
        if self.providers._GEMM_LIB is not None:
            # A replay host break may call a provider through a nested model helper. Consult the
            # actual dispatcher owner even when the benchmark has not yet selected this arm.
            self.providers._GEMM_LIB._destroy()
            self.providers._GEMM_LIB = None
            for name, original in self.stock.items():
                setattr(self.module, name, original)
            if self._dispatch() != self.dispatch:
                raise RuntimeError("native ATen CUDA registrations differ after removing the IsoExec GEMM override")
            self.restorations += 1
            self.installed = False

    def receipt(self):
        return dict(original_aten_cuda=self.dispatch, verified_restorations=self.restorations,
                    original_vllm_symbols=sorted(self.stock))

    def isoexec(self):
        if not self.installed:
            self.providers.install_projection_gemm()
            if self.iso_symbols:
                for name, selected in self.iso_symbols.items():
                    setattr(self.module, name, selected)
            else:
                self.iso_symbols = {k: getattr(self.module, k) for k in self.stock}
            self.installed = True
