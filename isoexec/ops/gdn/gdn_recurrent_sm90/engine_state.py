"""Engine state for the SM90 native recurrent GDN core: vLLM's mamba cache pages hold the fp32 state.

The state layer (``runtimes/vllm/_gdn.GDNStateLayer``) builds a :class:`RecurrentGDN` on the
(conv, ssm) views vLLM binds into each layer, so vLLM sizes, allocates, evicts and sleeps the state
exactly as for its native GDN layer. Decode is one-token recurrent and capturable; a chunk split at
any token boundary is exact, so chunked prefill and align-mode prefix caching resume exactly.
"""

from __future__ import annotations

import os

import torch

from isoexec.ops.gdn.shared.gdn_recurrent_state import RecurrentGDN, build_recurrent_gdn

_NOTED = False


def _say(msg: str) -> None:
    try:
        os.write(1, f"[ISOEXEC-GDN-RECURRENT-SM90] pid={os.getpid()} {msg}\n".encode())
    except Exception:  # pragma: no cover
        pass


def refuse_incompatible_flags() -> None:
    """Recurrent mode, vLLM-native kernels on both sides and vLLM-owned state, nothing CPR-scoped."""
    global _NOTED
    from isoexec.ops.gdn.shared.gdn_recurrent_state import native_recurrent_flag_problems

    bad = native_recurrent_flag_problems()
    if bad:
        raise RuntimeError("[isoexec-gdn] the selected GDN core is ops/gdn/gdn_recurrent_sm90, and:\n  - "
                           + "\n  - ".join(bad))
    if not _NOTED:
        _NOTED = True
        _say("engine core = gdn.core:fla_native_recurrent_v1 (ops/gdn/gdn_recurrent_sm90), state in vLLM mamba pages")


def build_recurrent_sm90_gdn(*, max_num_seqs: int, chunk_size: int = 64, ssm_state=None, conv_state=None,
                             **kw) -> RecurrentGDN:
    """``ssm_state``/``conv_state`` are the layer's bound vLLM mamba views (both required)."""
    del chunk_size
    refuse_incompatible_flags()
    if ssm_state is None or conv_state is None:
        raise RuntimeError("[isoexec-gdn] gdn_recurrent_sm90 needs vLLM's bound mamba cache (ssm, conv) views")
    return build_recurrent_gdn(max_num_seqs=max_num_seqs, ssm_state=ssm_state, conv_state=conv_state, **kw)


# -- row-addressed state (SGLang) -----------------------------------------------------------------------
# SGLang hands every request a mamba slot and names pool rows itself (prefill_rows / decode_rows / row_state, the
# same surface as gdn_cpr_sm90's row API). The recurrent composition runs here exactly as on vLLM with native
# state: vLLM's conv fn/update and the fused sigmoid-gating recurrence, fp32 state indexed directly by the engine's
# slot id (the slot id IS the row, as vLLM's block id is with ISOEXEC_GDN_NATIVE_STATE=1), row 0 the null row the
# kernels skip. Only the owner of the storage differs: the state layer allocates one row per SGLang slot with
# vLLM's mamba-page layout (ssm fp32 [rows, HV, V, K]; conv [rows, W-1, D] viewed as [rows, D, W-1]).


def _prefill_index(rows32: torch.Tensor, cu_host) -> torch.Tensor:
    """The core's ``[N, Tmax]`` state-index map: the row at column 0 (initial state) and at the sequence's last
    token (final state), 0 elsewhere -- the map vLLM's native prefill builds (``_prefill_step_constants``), with
    the same power-of-2 row stride. Built on the device from ``rows32`` (no host read)."""
    lens = [int(cu_host[i + 1]) - int(cu_host[i]) for i in range(len(cu_host) - 1)]
    n, tmax = len(lens), max(lens)
    pad = max(64, 1 << (tmax - 1).bit_length())
    idx = torch.zeros(n, pad, dtype=torch.int32, device=rows32.device)
    idx[:, 0] = rows32
    last = torch.tensor([ln - 1 for ln in lens], dtype=torch.int64).to(rows32.device, non_blocking=True)
    idx[torch.arange(n, device=rows32.device), last] = rows32
    return idx[:, :tmax]


class RecurrentRowsGDN(RecurrentGDN):
    """:class:`RecurrentGDN` on native kernels with row-addressed state the host names directly (SGLang)."""

    #: decode_rows accepts the caller's per-step normalized rows (unused: the kernels read ``rows32``).
    accepts_decode_slot_in = True

    def row_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(conv_state, ssm_state)``, each ``[rows, ...]``. Copying a row of both moves the sequence state; an
        all-zero row is the fresh state."""
        return self.conv_state, self.ssm_state

    @torch.no_grad()
    def prefill_rows(self, x, a, b, cu, cu_host, *, conv_rows, has, slot_in, slot_out):
        """Packed varlen prefill addressed by rows (the contract of ``gdn_cpr_sm90``'s ``prefill_rows``).

        Sequence ``s`` convolves from row ``conv_rows[s]`` when ``has[s]`` and leaves its window there (a
        negative row is neither read nor written). Its recurrence starts from row ``slot_in[s]`` (negative:
        fresh) and leaves its state in row ``slot_out[s]`` (negative: discarded; then ``slot_in[s]`` must be
        negative too). The initial state is placed in the output row first -- a copy, or zeros for a fresh
        sequence; with ``slot_in == slot_out`` that is the row itself, exactly vLLM's native prefill (fresh rows
        zeroed, resumed rows in place) -- and the core then reads and writes that one row, as on vLLM."""
        from isoexec.ops.gdn.conv_sm90.vendored.causal_conv1d import causal_conv1d_fn
        from isoexec.ops.gdn.shared.gdn_ops import gdn_native_core_kernel

        y = causal_conv1d_fn(x.transpose(0, 1), self.conv_weight, self.conv_bias, activation=self.activation,
                             conv_states=self.conv_state, has_initial_state=has, cache_indices=conv_rows,
                             query_start_loc=cu, metadata=None, null_block_id=-1).transpose(0, 1)
        out_rows = torch.clamp(slot_out, min=0).to(torch.int32)
        # Row 0 is never written by the core, so it stays the zero state: gathering it is the fresh state.
        init = self.ssm_state.index_select(0, torch.clamp(slot_in, min=0).long())
        self.ssm_state.index_copy_(0, out_rows.long(), init)
        q, k, v, a, b = self._split_qkv_raw(y, a, b)
        n = len(cu_host) - 1
        o = gdn_native_core_kernel(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), a, b, self.A_log, self.dt_bias,
                                   ssm_state=self.ssm_state, state_indices=_prefill_index(out_rows, cu_host),
                                   cu_seqlens=cu[: n + 1])
        return o[0]

    @torch.no_grad()
    def decode_rows(self, rows32, x, a, b, *, slot_in=None):
        """One decode step on rows ``rows32`` (int32; ``<= 0`` is a padded lane): vLLM's native decode --
        the in-place conv window slide, then the fused core. Host-free, so it captures into a CUDA graph."""
        del slot_in
        from isoexec.ops.gdn.conv_sm90.vendored.causal_conv1d import causal_conv1d_update
        from isoexec.ops.gdn.shared.gdn_ops import gdn_native_core_kernel

        y = causal_conv1d_update(x, self.conv_state, self.conv_weight, self.conv_bias, self.activation,
                                 conv_state_indices=rows32)
        if a.is_contiguous() and b.is_contiguous():
            q, k, v = self._split_qkv_raw(y)
        else:
            q, k, v, a, b = self._split_qkv_raw(y, a, b)
        return gdn_native_core_kernel(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), a, b, self.A_log, self.dt_bias,
                                      ssm_state=self.ssm_state, state_indices=rows32, cu_seqlens=None)[:, 0]


def state_row_bytes(*, num_v_heads: int, head_v_dim: int, head_k_dim: int) -> int:
    """Recurrence bytes per row and layer (the fp32 state); the conv window is counted by the caller."""
    return num_v_heads * head_v_dim * head_k_dim * 4


def build_row_pool(*, max_num_seqs: int, on_alloc=None, conv_weight, num_k_heads: int, head_k_dim: int,
                   num_v_heads: int, head_v_dim: int, dtype=torch.bfloat16, device="cuda", **kw) -> RecurrentRowsGDN:
    """A row-addressed recurrent state: ``max_num_seqs`` slots plus the null row 0, vLLM's mamba-page layout."""
    refuse_incompatible_flags()
    kw.pop("slot_map_hint", None)
    kw.pop("chunk_size", None)
    rows = int(max_num_seqs) + 1
    width = conv_weight.shape[-1]
    dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
    ssm = torch.zeros(rows, num_v_heads, head_v_dim, head_k_dim, dtype=torch.float32, device=device)
    conv = torch.zeros(rows, width - 1, dim, dtype=dtype, device=device).transpose(1, 2)
    if on_alloc is not None:
        on_alloc("ssm_state", ssm)
        on_alloc("conv_state", conv)
    return RecurrentRowsGDN(capacity=int(max_num_seqs), ssm_state=ssm, conv_state=conv, conv_weight=conv_weight,
                            num_k_heads=num_k_heads, head_k_dim=head_k_dim, num_v_heads=num_v_heads,
                            head_v_dim=head_v_dim, dtype=dtype, device=device, **kw)
