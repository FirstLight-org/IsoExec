"""Install the owned CUDA reductions explicitly in trainer processes."""

from __future__ import annotations

import os

import torch

from . import batch_invariant_reductions as reductions
from . import mm_batch_invariant as gemm

_library = None


def installed() -> bool:
    return _library is not None


def install() -> None:
    global _library
    if installed():
        return
    if torch.cuda.get_device_capability()[0] < 9:
        raise RuntimeError("IsoExec trainer installation requires a certified SM90 or newer CUDA device")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ["CUBLASLT_WORKSPACE_SIZE"] = "1"
    # Setting the environment cannot repair parsers initialized by an earlier GEMM.
    workspace = (
        torch.backends.cuda.cublas_workspace_size(),
        torch.backends.cuda.cublaslt_workspace_size(),
    )
    if workspace != (131072, 1024):
        raise RuntimeError(
            f"IsoExec cuBLAS workspace sizes are {workspace} bytes, expected (131072, 1024); "
            "restart with CUBLAS_WORKSPACE_CONFIG=:16:8 and CUBLASLT_WORKSPACE_SIZE=1 "
            "set before the first native GEMM"
        )
    gemm.configure_fp16_block_size_n(torch.cuda.current_device())
    library = torch.library.Library("aten", "IMPL")
    for name, function in (
        ("_log_softmax", reductions._log_softmax_batch_invariant),
        ("softmax", gemm.softmax_batch_invariant),
        ("_softmax", gemm.softmax_batch_invariant),
        ("mean.dim", reductions.mean_batch_invariant),
        ("bmm", gemm.bmm_batch_invariant),
    ):
        library.impl(name, function, "CUDA", allow_override=True)
    torch.bmm = gemm.bmm_batch_invariant
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = (False, False)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
    torch.backends.cuda.preferred_blas_library(backend="cublaslt")
    _library = library


# The values that stand for each class Triton specializes an integer argument on: 1 (a constexpr), a multiple of 16,
# anything else. A product of two "anything else" values can be a multiple of 16 (4 x 4), so that pair is listed too.
_INT_CLASSES = (1, 3, 16)
#: N and K also take 0: Triton puts a 0 in the class of 16, but a contiguous stride over it is max(size, 1) = 1
_PAIRS = tuple((n, k) for n in (0, *_INT_CLASSES) for k in (0, *_INT_CLASSES)) + ((4, 4),)
_WARMED = False


def mean_operands(device) -> list:
    """The FP32 operands ``warm`` reduces with ``torch.mean(x, dim=1)``: ``[M, N, K]`` for every class of M, N, K and
    N*K (N and K also empty), each once at a 16-byte aligned address and once one element past it (an empty tensor's
    address is null). ``mean.dim`` converts its input to FP32
    and reduces one dimension at a time over a contiguous ``(M, N, K)`` view (``mean_dim``), so every contiguous input
    of any dtype, shape and reduced dimensions launches ``mean_kernel`` with the specialization of one of these."""
    out = []
    for m in _INT_CLASSES:
        for n, k in _PAIRS:
            buf = torch.zeros(m * n * k + 4, dtype=torch.float32, device=device)
            out += [buf[: m * n * k].view(m, n, k), buf[1 : 1 + m * n * k].view(m, n, k)]
    return out


def log_softmax_operands(device) -> list:
    """The operands ``warm`` passes to ``torch.log_softmax(x, dim=-1)``: FP32 and BF16 ``[2, n]`` for every class of n,
    each at an aligned address and one element past it, and ``[0, n]`` with a row stride of every class.
    ``_log_softmax`` runs its kernel on the contiguous ``[rows, n]`` form of its input in the input's dtype (row strides
    are n), so every input of these dtypes launches ``_log_softmax_kernel`` with the specialization of one of these.
    An empty input is contiguous whatever its strides, so it keeps its row stride (its address is null)."""
    out = []
    for dtype in (torch.float32, torch.bfloat16):
        for n in _INT_CLASSES:
            buf = torch.zeros(2 * n + 8, dtype=dtype, device=device)
            out += [buf[: 2 * n].view(2, n), buf[1 : 1 + 2 * n].view(2, n)]
            out += [torch.empty_strided((0, n), (stride, 1), dtype=dtype, device=device) for stride in _INT_CLASSES]
    return out


def warm() -> int:
    """Compile the Triton kernels of the installed reductions before the trainer's ``train`` seal point, after which
    ``ISOEXEC_DG_JIT_SEAL=train`` refuses any compile. ``aten::mean.dim`` and ``aten::_log_softmax`` serve every CUDA
    caller in the process (the loss, metrics, libraries), so their kernels specialize on the caller's operands; this
    runs each through the aten entry on one operand per specialization class (``mean_operands``,
    ``log_softmax_operands``). ``softmax`` / ``_softmax`` are torch ops with no Triton kernel. Not covered: a
    non-contiguous input of ``mean`` whose FP32 form keeps its strides (``to`` keeps the strides of a dense layout, such
    as a transpose, of any dtype, and an empty tensor counts as contiguous whatever its strides; they are classes of
    their own) and ``aten::bmm`` (its specializations
    are products of seven shape and stride classes and three dtypes); the model's own ``bmm`` shapes are in its
    derived kernel lists. Once per process; returns the number of calls (0: not installed, or already warmed)."""
    global _WARMED
    if _WARMED or not installed():
        return 0
    device = torch.device("cuda", torch.cuda.current_device())
    calls = 0
    for x in mean_operands(device):
        torch.mean(x, dim=1)
        calls += 1
    for x in log_softmax_operands(device):
        torch.log_softmax(x, dim=-1)
        calls += 1
    torch.cuda.synchronize(device)
    _WARMED = True
    return calls
