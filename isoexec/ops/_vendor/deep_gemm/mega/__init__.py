import torch
import types
from typing import Optional, Tuple, Union
from ..utils.math import align

# noinspection PyBroadException
try:
    # noinspection PyProtectedMember
    import torch.distributed._symmetric_memory as symm_mem
    import torch.distributed as dist
except Exception as exception:
    print(f'Failed to load mega kernels, please check your PyTorch version: {exception}')

from .. import _C


class SymmBuffer:
    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: str = 'bf16xbf16',
                 activation: str = 'swiglu',
                 base: Optional['SymmBuffer'] = None, *, fp32_returns: bool = False, replicated: bool = False):
        # Align token count
        num_max_tokens_per_rank = align(num_max_tokens_per_rank, _C.get_token_alignment_for_mega_moe())

        # Init
        assert activation == 'swiglu', f'Only `swiglu` activation is supported, got `{activation}`'
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.activation = activation
        self.fp32_returns = fp32_returns
        self.replicated = replicated
        assert not (fp32_returns and replicated), 'the replicated-input mode returns BF16 roots'

        # Allocate or reuse a symmetric buffer
        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(
            group.size(), num_experts,
            num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden,
            mma_type, activation,
            num_shared_experts, fp32_returns, replicated
        )
        if base is None:
            allocator = torch if group.size() == 1 else symm_mem
            self.buffer = allocator.empty(num_bytes, dtype=torch.int8, device='cuda')
            # IsoExec: every rendezvous goes through the process-wide setup-sequence check
            # (a rank-skewed sequence raises `RendezvousSkewError` on every rank instead of hanging)
            from isoexec.ops.moe.symm_rendezvous import rendezvous as _isoexec_rendezvous
            self.handle = (
                types.SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
                if group.size() == 1
                else _isoexec_rendezvous(self.buffer, group, site="deep_gemm.mega.symm_buffer")
            )
            self.buffer.zero_()
            self.group.barrier()
            torch.cuda.synchronize()
        else:
            assert base.buffer is not None and base.handle is not None and base.group is group, \
                'Cannot reuse an invalid symmetric buffer'
            assert num_bytes <= base.buffer.nbytes, \
                (f'The reused Mega MoE config requires {num_bytes} bytes, '
                 f'but the symmetric buffer only has {base.buffer.nbytes} bytes')
            self.buffer = base.buffer
            self.handle = base.handle

        # Create input buffer views
        (self.x, self.x_sf,
         self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf,
         self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf,
         self.l2_acts, self.l2_acts_sf) = slice_input_buffers(self.buffer)

    def destroy(self):
        self.handle = None
        self.buffer = None
        self.group = None
        self.x = None
        self.x_sf = None


# IsoExec (pruned to BF16): `get_symm_buffer_for_mega_moe` is not part of this copy (construct `SymmBuffer` directly).


def _interleave_weights(t: torch.Tensor, gran: int = 8) -> torch.Tensor:
    # [gate: 0..7, up: 0..7, gate: 8..15, up: 8..15, ...] instead of [gate | up]
    # Unsqueeze for 2D
    assert t.dim() in (2, 3)
    squeeze_group_dim = t.dim() == 2
    if squeeze_group_dim:
        t = t.unsqueeze(0)

    # Transpose
    g, n, *rest = t.shape
    half = n // 2
    gate = t[:, :half].reshape(g, half // gran, gran, *rest)
    up = t[:, half:].reshape(g, half // gran, gran, *rest)
    result = torch.empty_like(t).copy_(torch.stack([gate, up], dim=2).reshape(g, n, *rest))
    return result.squeeze(0) if squeeze_group_dim else result


def _transpose_sf_for_utccp(sf: torch.Tensor) -> torch.Tensor:
    # Unsqueeze for 2D
    assert sf.dtype == torch.int and sf.dim() in (2, 3)
    squeeze_group_dim = sf.dim() == 2
    if squeeze_group_dim:
        sf = sf.unsqueeze(0)

    # Transpose
    num_groups, mn, packed_sf_k = sf.shape
    assert mn % 128 == 0
    result = (sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
                .transpose(2, 3)
                .reshape(num_groups, mn, packed_sf_k))
    result = torch.empty_like(sf).copy_(result)
    return result.squeeze(0) if squeeze_group_dim else result


def transform_weights_for_mega_moe(
    l1_weights: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    l2_weights: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    activation: str = 'swiglu'
) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
           Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
    assert activation == 'swiglu', f'Only `swiglu` activation is supported, got `{activation}`'
    if isinstance(l1_weights, tuple):
        # FP8/FP4: interleave gate/up for weight and SF, then transpose L1 SF for UTCCP
        l1_w = _interleave_weights(l1_weights[0])
        l1_sf = _transpose_sf_for_utccp(_interleave_weights(l1_weights[1]))
        l1_transformed = (l1_w, l1_sf)
        # L2: only transpose SF for UTCCP
        l2_transformed = (l2_weights[0], _transpose_sf_for_utccp(l2_weights[1]))
    else:
        # BF16: L1 interleave gate/up, L2 unchanged
        l1_transformed = _interleave_weights(l1_weights)
        l2_transformed = l2_weights
    return l1_transformed, l2_transformed


def fp8_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: Tuple[torch.Tensor, torch.Tensor],
                     l2_weights: Tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     shared_l1_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                     shared_l2_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                     cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                     recipe: Tuple[int, int, int] = (1, 1, 32),
                     activation: str = 'swiglu',
                     activation_clamp: Optional[float] = None,
                     fast_math: bool = True,
                     isoexec_canonical: bool = False,
                     isoexec_routed_act: int = 0,
                     isoexec_replicated: bool = False):
    """Upstream FP8xFP4 MegaMoE, or IsoExec's canonical V4.1 low-bit forward (``isoexec_routed_act``: 1 native).
    ``isoexec_replicated``: every rank's buffer holds all rows (dispatch's bits); never use it for dispatch launches."""
    args = (
        y,
        l1_weights, l2_weights,
        shared_l1_weights, shared_l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe,
        activation, activation_clamp,
        fast_math
    )
    if isoexec_canonical:
        _C.fp8_fp4_mega_moe_isoexec(*args, isoexec_routed_act, isoexec_replicated)
    else:
        assert not isoexec_replicated, 'The replicated-input protocol is canonical only'
        _C.fp8_fp4_mega_moe(*args)



def bf16_mega_moe(y: torch.Tensor,
                  l1_weights: torch.Tensor,
                  l2_weights: torch.Tensor,
                  sym_buffer: SymmBuffer,
                  shared_l1_weights: Optional[torch.Tensor] = None,
                  shared_l2_weights: Optional[torch.Tensor] = None,
                  cumulative_local_expert_recv_stats: Optional[torch.Tensor] = None,
                  activation: str = 'swiglu',
                  activation_clamp: Optional[float] = None,
                  fast_math: bool = True,
                  isoexec_canonical: bool = False,
                  weight_after_down: bool = False,
                  gate_segments: int = 1):
    """Run upstream BF16 MegaMoE, or IsoExec's canonical BF16 forward (``deepseek_v41_bf16_actor_v1``).

    Canonical mode takes L1 weights in the MASTER layout ``[E, 2I, H]`` / ``[2I, H]`` (gate rows, then up
    rows; NOT ``transform_weights_for_mega_moe``'s interleave), fixes the activation arithmetic (ignores
    fast_math), and combines in global expert-id order with the shared expert last.
    """
    if sym_buffer.replicated:
        raise ValueError("a replicated-input symmetric buffer runs bf16_mega_moe_replicated")
    if sym_buffer.fp32_returns != (weight_after_down and sym_buffer.group.size() > 1):
        raise ValueError("the symmetric return layout disagrees with the expert schedule")
    kernel = _C.bf16_mega_moe_isoexec if isoexec_canonical else _C.bf16_mega_moe
    kernel(
        y,
        l1_weights,
        l2_weights,
        shared_l1_weights,
        shared_l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs,
        sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts,
        sym_buffer.num_topk,
        activation, activation_clamp,
        fast_math, weight_after_down, gate_segments
    )


def bf16_mega_moe_replicated(y: torch.Tensor, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                             home_begin: int, home_end: int,
                             l1_weights: torch.Tensor, l2_weights: torch.Tensor, sym_buffer: SymmBuffer,
                             shared_l1_weights: torch.Tensor, shared_l2_weights: torch.Tensor,
                             activation_clamp: Optional[float] = None, gate_segments: int = 1, broadcast: bool = True,
                             shared_early_rows: int = 0):
    """IsoExec replicated-input canonical BF16 MegaMoE (colocated TP = EP; post-down schedule).

    Every rank passes ALL rows ``x [M, H]`` and the router's output for them (``topk_idx`` int32 /
    ``topk_weights`` fp32 ``[M, >= k]``); this rank's home rows are ``[home_begin, home_end)`` (``mega_ep.home_slice``).
    Writes the replicated ``y [M, H]``: each home rank combines its rows (ascending global expert id, shared expert
    last, from BF16 roots) and pushes them to every peer; at decode sizes (``broadcast``, at most 128 rows) every
    expert output goes to every rank and every rank folds every row. Calls of at most ``shared_early_rows`` rows run
    the shared expert's down projection before the routed tasks. Same bits as ``bf16_mega_moe`` with
    ``weight_after_down`` either way.
    """
    if not sym_buffer.replicated:
        raise ValueError("bf16_mega_moe_replicated needs a replicated-input symmetric buffer")
    _C.bf16_mega_moe_isoexec_replicated(
        y, x, topk_idx, topk_weights, home_begin, home_end,
        l1_weights, l2_weights, shared_l1_weights, shared_l2_weights,
        sym_buffer.buffer, sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank, sym_buffer.num_experts, sym_buffer.num_topk,
        activation_clamp, gate_segments, broadcast, shared_early_rows)
