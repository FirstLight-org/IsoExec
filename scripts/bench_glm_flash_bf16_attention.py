"""Matched per-rank GLM-5.3-Flash BF16 attention stages. Public entry points from the pinned runtimes."""
import argparse
import importlib.metadata
import json
import statistics
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class Pair:
    isoexec: Callable
    native: Callable
    native_binding: str
    variables: tuple = ()
    reset: Callable | None = None
    membership: bool = False
    native_variables: tuple = ()
    policy_check: Callable | None = None


def rand(*shape, dtype=torch.bfloat16, grad=False):
    return torch.randn(*shape, device="cuda", dtype=dtype).requires_grad_(grad)


def compare_bits(a, b, label):
    assert a.shape == b.shape and a.dtype == b.dtype, label
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), label
    return a.numel()


def rel_error(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1.e-30)).item()


def kda_contract(operands, cu, rows, materialized, native_vk):
    from isoexec.ops.kda.glm_sm100 import ops, reference

    exact, state = ops.forward(*operands, cu, output_final_state=True)
    t = (cu[1] - cu[0]).item()
    # Every tested batch is packed at a uniform sequence length. Decode returns just its latest row.
    wanted = exact if rows.shape == exact.shape else exact.index_select(0, cu[1:].long() - 1)
    counts = dict(scheduled_output_elements=compare_bits(rows, wanted, "scheduled output"),
                  scheduled_state_elements=compare_bits(materialized, state, "scheduled materialized state"))
    one = tuple(x[:t] for x in operands)
    fp_out, fp_state = reference.recurrence(*one, cu[:2])
    errors = dict(fp64_row_rel_l2=rel_error(exact[:t], fp_out), fp64_state_rel_l2=rel_error(state[:1], fp_state),
                  native_state_rel_l2=rel_error(materialized, native_vk.transpose(-1, -2)))
    assert errors["fp64_row_rel_l2"] <= .01 and errors["fp64_state_rel_l2"] <= .01, errors
    return {**counts, **errors, "chunk_tokens": 64, "independent_fp64_positions": t,
            "fp64_heads": fp_out.shape[1], "native_state_layout": "V,K", "isoexec_state_layout": "K,V"}


def kda(args):
    from isoexec.ops.kda.glm_sm100 import integration, ops

    b, t, h = args.batch, args.tokens, args.heads
    n = b * t
    training = args.phase == "train"
    q, k, v, f = [rand(n, h, 128, grad=training) for _ in range(4)]
    beta = rand(n, h, grad=training)
    bias = rand(h * 128, dtype=torch.float32, grad=training)
    a = rand(h, dtype=torch.float32, grad=training)
    cu = torch.arange(b + 1, device="cuda", dtype=torch.int32) * t
    lb = -5.0

    def gates():
        g = integration.forget_gate(f.flatten(1), bias, a, lb).view_as(f)
        return g, integration.sigmoid_beta(beta)

    if training:
        from fla.ops.kda import chunk_kda

        def native():
            y, _ = chunk_kda(q[None], k[None], v[None], f[None], beta.float().sigmoid()[None],
                             A_log=a, dt_bias=bias, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                             safe_gate=True, lower_bound=lb, cu_seqlens=cu.long())
            return y[0]

        def ours():
            return integration.kda_core(q, k, v, *gates(), cu_seqlens=cu)

        return Pair(ours, native, "fla.ops.kda.chunk_kda", (q, k, v, f, beta, bias, a))

    from vllm.models.glm5next.common.kda import _resolve_kda_prefill_backend, fused_recurrent_kda
    if _resolve_kda_prefill_backend("auto", 128, q.dtype, lb) != "flashkda":
        raise RuntimeError("The native B200 configuration requires FlashKDA")
    import vllm._flashkda_C  # noqa: F401

    rec = ops.KdaState(b + 1, h)
    # vLLM returns before writing any output for slot 0, its NULL_BLOCK_ID.
    slots = torch.arange(1, b + 1, device="cuda", dtype=torch.int32)
    fresh = torch.full_like(slots, -1)
    native_state = torch.zeros((b if args.phase == "prefill" else b + 1), h, 128, 128, device="cuda")
    native_out = torch.full_like(q, float("nan"))[None]

    if args.phase == "prefill":
        ws_bytes = torch.ops._flashkda_C.get_workspace_size(n, h, b)
        workspace = torch.empty(ws_bytes, dtype=torch.uint8, device="cuda")
        final = torch.empty_like(native_state)

        def native():
            torch.ops._flashkda_C.fwd(q[None], k[None], v[None], f[None], beta[None], 128**-0.5,
                                     native_out, workspace, a, bias.view(h, 128), lb, native_state, final, cu, None, None)
            return native_out[0]

        def ours():
            return ops.prefill(q, k, v, *gates(), cu, rec, fresh, slots)

        def policy_check():
            rows = ours()
            native()
            results = kda_contract((q, k, v, *gates()), cu, rows, ops.record_state(rec, slots), final)
            assert (rec.positions()[slots.long()] == t).all().item()
            return {**results, "record_position": t, "prefill_from_zero": True,
                    "native_checkpoint_export": False}

        return Pair(ours, native, "vllm._flashkda_C.fwd", policy_check=policy_check)

    def native_decode():
        output, _ = fused_recurrent_kda(q=q[None], k=k[None], v=v[None], g=f[None], beta=beta[None],
                                        initial_state=native_state, use_qk_l2norm_in_kernel=True,
                                        cu_seqlens=cu, ssm_state_indices=slots, out=native_out, sigmoid_beta=True,
                                        a_log=a, g_bias=bias, compute_gate=True, lower_bound=lb)
        return output[0]

    def ours_decode():
        return ops.decode_step(q, k, v, *gates(), rec, slots)

    # The deployed layer on the audited commit uses the explicit gate/beta path.
    # Replay the same prefix on both to select either a normal step or a chunk close.
    history = None
    if args.mixed_positions:
        # A packed generation batch can contain any residue modulo 64. Seed distinct histories
        # through each provider's real prefill and let the next measured decode advance every row.
        lengths = [1 + (i * 47) % 64 for i in range(b)]
        pre_cu = torch.tensor([0, *lengths], device=q.device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
        total = sum(lengths)
        qp, kp, vp, fp = (rand(total, h, 128) for _ in range(4))
        bp = rand(total, h)
        gp = integration.forget_gate(fp.flatten(1), bias, a, lb).view_as(fp)
        inputs = (qp, kp, vp, gp, integration.sigmoid_beta(bp))
        ops.prefill(*inputs, pre_cu, rec, fresh, slots)
        ws = torch.empty(torch.ops._flashkda_C.get_workspace_size(total, h, b), dtype=torch.uint8, device=q.device)
        tmp = torch.empty_like(qp)[None]
        torch.ops._flashkda_C.fwd(qp[None], kp[None], vp[None], fp[None], bp[None], 128**-0.5, tmp,
                                  ws, a, bias.view(h, 128), lb, torch.zeros_like(native_state[1:]),
                                  native_state[1:], pre_cu, None, None)
        current = (q, k, v, *gates())
        def append_each(past, now):
            return torch.cat([piece for i, seq in enumerate(past.split(lengths)) for piece in (seq, now[i:i+1])])
        history = tuple(append_each(prev, now) for prev, now in zip(inputs, current))
        history_cu = pre_cu + torch.arange(b + 1, device=q.device, dtype=torch.int32)
    else:
        for _ in range(args.open_rows):
            ours_decode()
            native_decode()
    initial_record, initial_native = rec.data.clone(), native_state.clone()

    def reset():
        rec.data.copy_(initial_record)
        native_state.copy_(initial_native)

    def policy_check():
        # Reconstruct the entire measured history in request-major order. The streaming record,
        # whole-sequence scheduled forward and independent FP64 oracle consume the same gate values.
        length = args.open_rows + 1
        raw = (q, k, v, *gates())
        packed = history if history is not None else tuple(x.repeat_interleave(length, 0) for x in raw)
        bounds = history_cu if history is not None else cu * length
        reset()
        rows = ours_decode()
        materialized = ops.record_state(rec, slots)
        explicit_bytes = rec.data.clone()
        native_decode()
        results = kda_contract(packed, bounds, rows, materialized, native_state[1:])
        reset()
        fused_rows = ops.decode_step_fused(q, k, v, f.flatten(1), beta, bias, a, lb, rec, slots)
        results.update(fused_gate_output_elements=compare_bits(rows, fused_rows, "fused gate output"),
                       fused_gate_record_bytes=compare_bits(explicit_bytes, rec.data, "fused gate record"))
        final_positions = bounds[1:] - bounds[:-1]
        assert torch.equal(rec.positions()[slots.long()], final_positions)
        results["record_position"] = final_positions.tolist() if history is not None else length
        results["closing_lanes"] = int((final_positions % 64 == 0).sum().item())
        reset()
        return results

    return Pair(ours_decode, native_decode, "vllm.glm5next.nvidia.fused_recurrent_kda", reset=reset,
                policy_check=policy_check)


def convolution(args):
    from isoexec.ops.gdn.conv_sm100 import ops

    b, t, h = args.batch, args.tokens, args.heads
    training = args.phase == "train"
    d = h * 128
    x = rand(b * t, 3 * d, grad=training)
    native_weights = rand(3 * d, 4, grad=training)
    weights = native_weights.detach().float().requires_grad_(training)
    cu = torch.arange(b + 1, device="cuda", dtype=torch.int32) * t
    if training:
        from fla.modules.convolution import causal_conv1d

        def native():
            pieces = []
            for xi, wi in zip(x.split(d, 1), native_weights.split(d)):
                y, _ = causal_conv1d(x=xi.contiguous()[None], weight=wi, bias=None, activation="silu",
                                     initial_state=None, output_final_state=False, cu_seqlens=cu.long())
                pieces.append(y[0])
            return torch.cat(pieces, -1)

        return Pair(lambda: ops.conv(x, weights, cu_seqlens=cu, activation="silu"),
                    native, "fla.modules.convolution.causal_conv1d x3 + concatenate", (x, weights),
                    native_variables=(x, native_weights))

    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update

    slots = torch.arange(1, b + 1, device="cuda", dtype=torch.int32)
    # vLLM stores its state SDC on B200 by default; kernels consume that buffer as D x 3.
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    native_state = (x.new_zeros(b + 1, 3 * d, 3) if is_conv_state_dim_first()
                    else x.new_zeros(b + 1, 3, 3 * d).transpose(1, 2))
    state = x.new_zeros(b + 1, 3 * d, 3)
    if args.phase == "prefill":
        has = torch.zeros(b, device="cuda", dtype=torch.bool)
        # vLLM computes the Triton launch indices once in the metadata builder.
        from types import SimpleNamespace
        blocks_per_seq = (t + 7) // 8
        batch_ptr = torch.arange(b, device="cuda", dtype=torch.int32).repeat_interleave(blocks_per_seq)
        offsets = torch.arange(blocks_per_seq, device="cuda", dtype=torch.int32).repeat(b)
        launch = dict(tot=b * blocks_per_seq, mlist=batch_ptr, mlist_len=len(batch_ptr), offsetlist=offsets,
                      batch_ptr=batch_ptr, token_chunk_offset_ptr=offsets)
        meta = SimpleNamespace(nums_dict={8: launch}, batch_ptr=batch_ptr, token_chunk_offset_ptr=offsets)
        return Pair(lambda: ops.varlen(x, weights, cu_seqlens=cu, conv_state=state, cache_indices=slots,
                                       has_initial_state=has),
                    lambda: causal_conv1d_fn(x.T, weights, None, native_state, cu, slots, has,
                                             activation="silu", metadata=meta).T,
                    "vllm.mamba.ops.causal_conv1d_fn")

    seed = rand(*state.shape)
    native_x = x.clone()
    def reset():
        native_x.copy_(x)  # stock recurrent convolution overwrites its input in place
        state.copy_(seed)
        native_state.copy_(seed)

    return Pair(lambda: ops.update(x, state, weights, cache_indices=slots),
                lambda: causal_conv1d_update(native_x, native_state, weights, activation="silu", conv_state_indices=slots),
                "vllm.mamba.ops.causal_conv1d_update", reset=reset)


def gate_norm(args):
    from isoexec.ops.kda.glm_sm100.integration import gated_rms_norm

    training = args.phase == "train"
    n = args.batch * args.tokens
    x, gate = (rand(n, args.heads, 128, grad=training) for _ in range(2))
    weight = rand(128, grad=training)
    reset = None
    if training:
        from fla.modules import FusedRMSNormGated

        module = FusedRMSNormGated(128, eps=1e-5, activation="sigmoid", device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            module.weight.copy_(weight)
        native_weight = module.weight
        native = lambda: module(x, gate)
        binding = "fla.modules.FusedRMSNormGated"
    else:
        from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated

        native_weight = weight
        native_x = x.clone()  # stock CUDA forward overwrites its input
        reset = lambda: native_x.copy_(x)
        native = lambda: rms_norm_gated(native_x, gate, weight, None, "sigmoid", eps=1e-5)
        binding = "vllm.kda.rms_norm_gated (FusedRMSNormGated.forward_cuda; excludes Inductor decomposition)"
    return Pair(lambda: gated_rms_norm(x, gate, weight, 1e-5), native, binding, (x, gate, weight),
                native_variables=(x, gate, native_weight), reset=reset)


def input_projections(args):
    from isoexec.ops.kda.glm_sm100 import engine
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

    # The native model merges q/k/v, beta and both low-rank input factors in
    # that order; IsoExec's current layer merges q/k/v only. Compare those
    # complete groups, exposing views only after each GEMM.
    n, h = args.batch * args.tokens, args.heads
    widths = (3 * h * 128, h, 128, 128)
    fused = rand(sum(widths), 4096)
    parts = fused.split(widths)
    f_up, g_up = rand(h * 128, 128), rand(h * 128, 128)
    x = rand(n, 4096)
    native_gemm = dispatch_unquantized_gemm("auto")

    def ours():
        qkv, beta, fa, ga = (engine.linear(x, w) for w in parts)
        return qkv, beta, engine.linear(fa, f_up), engine.linear(ga, g_up)

    def native():
        qkv, beta, fa, ga = native_gemm(None, x, fused, None).split(widths, dim=-1)
        return qkv, beta, native_gemm(None, fa, f_up, None), native_gemm(None, ga, g_up, None)

    return Pair(ours, native, "vllm.dispatch_unquantized_gemm(auto):" + native_gemm.__name__)


def engine_selector(args):
    from isoexec.ops.attention.glm_kpool_sm100 import engine
    from vllm.models.glm5next.common.sparse_indexer import _fill_causal_indices

    b, t, c = args.batch, args.tokens, args.context
    if c < t or c > 2048:
        raise ValueError("the stock vLLM short causal fill requires tokens <= context <= 2048")
    # Identity page layout; selection returns logical request-local members.
    # Providers' cache population and subsequent physical-row mapping are separate.
    blocks = (c + 63) // 64
    cache = engine.allocate(b * blocks)
    cache.pooled.normal_()
    table = torch.arange(b * blocks, device="cuda", dtype=torch.int32).reshape(b, blocks)
    table = table.repeat_interleave(t, dim=0)
    pos = torch.arange(c - t, c, device="cuda", dtype=torch.int32).repeat(b)
    length = pos + 1
    q = rand(b * t, 1, 32, 128)
    weights = rand(b * t, 1, 32)
    buf = torch.empty(b * t, 2176, device="cuda", dtype=torch.int32)

    def ours():
        logical, _physical = engine.select(q, weights, cache, table, length)
        return logical[:, 0]

    def native():
        _fill_causal_indices(buf, pos)
        return buf

    def policy_check():
        # Test the exact physical member order consumed by the leaf, including
        # -1 padding. Logical score-order top-k remains a separate API.
        saved = cache.pooled.clone()
        old_table = table.clone()
        try:
            # Reverse all pages, force tied pool scores, and include empty rows.
            table.copy_(b * blocks - 1 - old_table)
            for tied in (False, True):
                if tied:
                    cache.pooled.zero_()
                lens = length.clone()
                lens[0] = 0
                logical, physical = engine.select(q, weights, cache, table, lens)
                slots = torch.arange(physical.shape[-1], device=table.device)
                logical_expected = slots.expand(len(lens), -1)
                pages = (logical_expected // 64).clamp(max=blocks - 1)
                expected = (table.gather(1, pages) * 64 + logical_expected % 64).int()
                expected.masked_fill_(logical_expected >= lens[:, None], -1)
                assert torch.equal(physical[:, 0], expected)
                # Table order depends on score, but membership is all visible.
                expected_logical = logical_expected.masked_fill(logical_expected >= lens[:, None], -1)
                assert torch.equal(canonical_members(logical[:, 0], 2051),
                                   canonical_members(expected_logical, 2051))
        finally:
            cache.pooled.copy_(saved)
            table.copy_(old_table)
        return {"canonical_physical_order": True, "tied_scores": True, "empty_row": True, "permuted_pages": True}

    return Pair(ours, native, "vllm.glm5next._fill_causal_indices (logical table only)",
                membership=True, policy_check=policy_check)


def index_cache(args):
    from isoexec.ops.attention.glm_kpool_sm100 import engine
    from vllm.models.glm5next.nvidia.sparse_indexer import _kpool_compress_insert
    from vllm.models.glm5next.nvidia.ops import kpool_compress as stock

    b, t = args.batch, args.tokens
    c = args.context if args.phase == "decode" else t
    if c < 1:
        raise ValueError("context must be positive")
    blocks = (c + 63) // 64
    table = torch.arange(b * blocks, device="cuda", dtype=torch.int32).view(b, blocks)
    cache = engine.allocate(b * blocks)
    req = torch.arange(b, device="cuda", dtype=torch.int32).repeat_interleave(t)
    pos = torch.arange(c - t, c, device="cuda", dtype=torch.int32).repeat(b)
    rows = engine.cache_rows(table[req.long()], pos)
    key, gate, ape = rand(b * t, 128), rand(b * t, 128), rand(4, 128, dtype=torch.float32)
    count = torch.full((b,), c, device="cuda", dtype=torch.int32)
    pool_from = torch.full_like(count, (c - t) // 4)
    # Native stores 32 pooled keys per 128 input-token page, each with
    # 128 e4m3 bytes and four bytes of FP32 scale.
    nblocks = (c + 127) // 128
    packed = torch.zeros(b * nblocks, 32, 132, dtype=torch.uint8, device="cuda")
    tail = key.new_zeros(b, 2, 4, 128)
    loc = (req * nblocks * 32 + pos // 4).masked_fill(pos % 4 != 3, -1)
    tail_slot = req * 4 + pos % 4
    # Seed only the open pool. Completed earlier pools are never read on this update.
    if args.phase == "decode":
        for previous in range((c - 1) // 4 * 4, c - 1):
            px = torch.full_like(count, previous)
            kk, gg = rand(b, 128), rand(b, 128)
            engine.write(cache, table, px, k=kk, gate=gg)
            tail[:, 0, previous % 4].copy_(kk)
            tail[:, 1, previous % 4].copy_(gg)

    def ours():
        cache.k.view(-1, 128).index_copy_(0, rows, key)
        cache.gate.view(-1, 128).index_copy_(0, rows, gate)
        engine.update_pools(cache, ape, table, count, pool_from)
        return cache.k.view(b, -1, 128)[:, c - 1]

    def native():
        if args.phase == "prefill":
            _kpool_compress_insert(key, gate, ape, packed, loc, 4, 128, True)
            stock.kpool_seed_tail_cache(tail, key, gate, tail_slot, 4, 128)
        else:
            stock.kpool_decode_update_and_maybe_write_cache_batched(
                packed, tail, tail_slot[:, None], key[:, None], gate[:, None], ape, loc[:, None],
                pos[:, None], 4, 128, round_scale=True)
        return tail[:, 0, (c - 1) % 4]

    def check():
        ours()
        native()
        for ix in range(max(c - t, c - 4, 0), c):
            check_x = key.view(b, t, 128)[:, ix - (c - t)]
            check_gate = gate.view(b, t, 128)[:, ix - (c - t)]
            assert torch.equal(tail[:, 0, ix % 4], check_x)
            assert torch.equal(tail[:, 1, ix % 4], check_gate)
            assert torch.equal(cache.k.view(b, -1, 128)[:, ix], check_x)
            assert torch.equal(cache.gate.view(b, -1, 128)[:, ix], check_gate)
        return {"raw_tail_k_and_gate": True, "pooled_encoding": "BF16 vs FWHT+FP8; no byte equality expected"}

    return Pair(ours, native, "vllm.glm5next.kpool_compress_insert+seed_tail / batched_decode_update",
                policy_check=check)


def trainer_sparse(args):
    from isoexec.ops.attention.glm_kpool_sm100 import absorbed as ab, ops as sel
    from megatron.core.transformer.experimental_attention_variant import dsa

    b, t, h = args.batch, args.tokens, args.heads
    if args.op == "selector":
        q = rand(b, t, 32, 128)
        k, gate = rand(b, t, 128), rand(b, t, 128)
        ape = rand(4, 128, dtype=torch.float32)
        weights = rand(b, t, 32)
        lens = torch.arange(1, t + 1, dtype=torch.int32, device="cuda")
        first, count = torch.zeros_like(lens[:b]), torch.full((b,), t, dtype=torch.int32, device="cuda")
        starts, pos = torch.zeros_like(lens), lens - 1
        cu = torch.tensor([0, t], dtype=torch.int32, device=q.device)
        native_weights = weights.float().transpose(0, 1) * (32 * 128)**-.5
        def ours():
            _, ids = sel.glm_kpool_select(q, k, gate, ape, weights, first=first, count=count,
                                          topk=2048, pool_size=4, abs_list_stride=t)
            return ids.view(b, t, -1)

        def native():
            _, ids = dsa.fused_qk_topk_kpool(q.transpose(0, 1), k.transpose(0, 1),
                                             native_weights,
                                             2048, 4, gate.transpose(0, 1), ape,
                                             varlen_starts=starts, varlen_ends=lens,
                                             key_positions=pos, cu_seqlens_kv=cu,
                                             always_select_tail=True, fp8_indexer=False, return_index_scores=False)
            return ids

        return Pair(ours, native, "megatron.dsa.fused_qk_topk_kpool", membership=True)
    from bench_glm_flash_sparse import reference_lists
    q, latent = rand(t, h, 256, grad=True), rand(t, 512, grad=True)
    w = (rand(h * 512, 512) / (512**.5)).requires_grad_()
    ids = reference_lists(t, t, torch.Generator().manual_seed(args.seed)).cuda()
    valid = ids[:, :2051].contiguous()[None]
    lens = torch.arange(1, t + 1, dtype=torch.int32, device=q.device)
    starts, pos = torch.zeros_like(lens), lens - 1
    def native():
        # get_dsa_module_spec_for_backend binds AbsorbedMLASelfAttention; the
        # published BF16 recipe leaves dsa_kernel_backend at its 'none' default.
        wq, wv = w.view(h, 512, 512).split(256, dim=1)
        query = torch.einsum("thd,hdk->thk", q, wq).contiguous()[:, None]
        latent_out = dsa._unfused_absorbed_dsa_fn(query, latent[:, None, None], valid, 1 / 16, 512,
                                                  mask=None, varlen_starts=starts, varlen_ends=lens,
                                                  key_positions=pos)
        return torch.einsum("tbhk,hdk->tbhd", latent_out, wv)[:, 0].contiguous()

    return Pair(lambda: ab.glm_abs_attention(q, latent, w, ids, max_members=t, causal_sequence_length=t), native,
                "megatron.dsa._unfused_absorbed_dsa_fn + native absorption/value-up", (q, latent, w))


def canonical_members(x, width):
    # Both builders emit -1 for invalid entries. Sorting is diagnostic only.
    sentinel = torch.iinfo(torch.int32).max
    return x.to(torch.int32).masked_fill(x < 0, sentinel).sort(-1).values[..., :width]


def cupti_breakdown(call, reset, *, intervals=False):
    """Exclusive CUDA kernel durations of a warm provider call. State reset occurs before collection."""
    from collections import defaultdict
    from torch.profiler import ProfilerActivity, profile

    if reset:
        reset()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        result = call()
        torch.cuda.synchronize()
    kernels = defaultdict(list)
    spans = []
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            kernels[event.name].append(event.device_time_total)
            if intervals:
                spans.append((event.time_range.start, event.time_range.end, event.name))
    if not kernels:
        raise RuntimeError("CUPTI returned no device activities")
    result = {"sum_cuda_us": sum(sum(t) for t in kernels.values()),
              "kernels": sorted(({"kernel": k, "us": sum(ts), "calls": len(ts)} for k, ts in kernels.items()),
                                key=lambda row: row["us"], reverse=True)}
    if spans:
        names = {row["kernel"]: i for i, row in enumerate(result["kernels"])}
        spans.sort()
        origin = previous_end = spans[0][0]
        idle = 0.
        for begin, end, _ in spans:
            idle += max(0., begin - previous_end)
            previous_end = max(previous_end, end)
        span = previous_end - origin
        result["timeline"] = dict(span_us=span, idle_us=idle, covered_us=span-idle,
                                  intervals=[[names[name], start-origin, end-origin] for start, end, name in spans])
    return result


def measure(args, pair):
    call = {"isoexec": pair.isoexec, "native": pair.native}
    if args.backward:
        fwd = {name: fn() for name, fn in call.items()}
        dy = torch.randn_like(fwd["isoexec"])
        variables = {"isoexec": pair.variables, "native": pair.native_variables or pair.variables}
        call = {name: (lambda y=y, v=variables[name]: torch.autograd.grad(y, v, dy, retain_graph=True))
                for name, y in fwd.items()}

    def invoke(name):
        if pair.reset:
            pair.reset()
        value = call[name]()
        return (value,) if isinstance(value, torch.Tensor) else value

    policy = pair.policy_check() if pair.policy_check else None
    first = {}
    for name in call:
        first[name] = [x.detach().clone() for x in invoke(name)]
        assert all(torch.isfinite(x).all().item() for x in first[name]), name
    repeated = invoke("isoexec")
    def bits(x):
        return x.detach().contiguous().view(torch.uint8)
    if not all(torch.equal(bits(a), bits(b)) for a, b in zip(first["isoexec"], repeated, strict=True)):
        raise RuntimeError("IsoExec repeat from identical state changed output bits")

    diff = []
    for ours, native in zip(first["isoexec"], first["native"], strict=True):
        if pair.membership:
            width = min(ours.shape[-1], native.shape[-1])
            a, b = canonical_members(ours, width), canonical_members(native, width)
            diff.append({"rows_differ": (a != b).any(-1).sum().item(), "rows": a.numel() // width})
        else:
            a, b = ours.float(), native.float()
            delta = a - b
            diff.append({"max_abs": delta.abs().max().item(),
                         "relative_l2": (delta.norm() / b.norm().clamp_min(1.e-30)).item()})
    for _ in range(2):
        for name in call:
            invoke(name)
    torch.cuda.synchronize()
    if args.graph:
        graphs = {}
        outputs = {}  # retain capture allocations
        for name, fn in call.items():
            if pair.reset:
                pair.reset()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs[name] = fn()
            if pair.reset:
                pair.reset()
            graph.replay()
            got = outputs[name]
            parts = (got,) if isinstance(got, torch.Tensor) else got
            if not all(torch.equal(bits(x), bits(y)) for x, y in zip(parts, first[name], strict=True)):
                raise RuntimeError(f"{name} graph replay differs from its eager call")
            graphs[name] = graph
        call = {name: graph.replay for name, graph in graphs.items()}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    from bench_glm_flash_sparse import device_occupancy
    occupied = device_occupancy()
    clean = []
    samples = {key: [] for key in call}
    for rnd in range(args.rounds):
        before = occupied()
        for name in (tuple(call) if rnd % 2 == 0 else tuple(reversed(call))):
            if pair.reset:
                pair.reset()
            start.record()
            call[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000)
        clean.append(not (before or occupied()))
    medians = {name: (statistics.median(v for v, ok in zip(values, clean) if ok) if any(clean) else None)
               for name, values in samples.items()}
    profiles = None
    if args.profile:
        profiles = {}
        for name, fn in call.items():
            before = occupied()
            profiles[name] = cupti_breakdown(fn, pair.reset)
            profiles[name]["clean"] = not (before or occupied())
    print(json.dumps(dict(vars(args), cupti=profiles, native_binding=pair.native_binding, provider_versions={
        name: importlib.metadata.version(name) for name in ("torch", "vllm", "megatron-core", "fla-core")},
        gpu=torch.cuda.get_device_name(), local_heads=args.heads, per_round_cuda_us=samples,
        clean_round=clean, median_cuda_us=medians,
        isoexec_over_native=(medians["isoexec"] / medians["native"] if any(clean) else None),
        isoexec_repeat_bits=True, policy=policy, cross_provider=diff)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=["kda", "conv", "gate-norm", "projection", "short-select", "index-cache", "selector", "absorbed"])
    p.add_argument("phase", choices=["prefill", "decode", "train"])
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--tokens", type=int, default=1, help="tokens per request in this call")
    p.add_argument("--heads", type=int, default=8, choices=(8, 16, 32, 64), help="local TP heads")
    p.add_argument("--context", type=int, default=512, help="total visible KV length for short-select")
    p.add_argument("--mixed-positions", action="store_true", help="seed different 1..64-token histories through stock and scheduled prefill")
    p.add_argument("--open-rows", type=int, default=0, help="seed this many rows of an open KDA chunk before decode")
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--graph", action="store_true", help="measure CUDA graph replay after own-eager bit check")
    p.add_argument("--profile", action="store_true", help="collect a separate warm CUPTI device-kernel breakdown")
    p.add_argument("--backward", action="store_true", help="time the VJP only using retained forward saves")
    args = p.parse_args()
    if min(args.batch, args.tokens, args.rounds) < 1 or not 0 <= args.open_rows < 64:
        p.error("positive dimensions/rounds and open rows 0..63 required")
    if args.graph and args.phase != "decode":
        p.error("graph timings are for decode")
    if args.mixed_positions and ((args.op, args.phase) != ("kda", "decode") or args.open_rows):
        p.error("mixed positions serve KDA decode and replace --open-rows")
    if args.open_rows and (args.op, args.phase) != ("kda", "decode"):
        p.error("open rows applies to KDA decode")
    if args.phase == "decode" and args.tokens != 1:
        p.error("decode has one new token per request")
    if args.phase == "train" and args.op in ("projection", "short-select", "index-cache"):
        p.error("projection and short-select use rollout engine bindings")
    if args.backward and (args.phase != "train" or args.op == "selector"):
        p.error("VJP applies to differentiable training ops")
    if args.op in ("selector", "absorbed") and (args.phase != "train" or args.batch != 1):
        p.error("the trainer sparse benchmarks run one sequence per packed microbatch")
    torch.manual_seed(args.seed)
    builder = {"kda": kda, "conv": convolution, "gate-norm": gate_norm, "projection": input_projections,
               "short-select": engine_selector, "index-cache": index_cache, "selector": trainer_sparse, "absorbed": trainer_sparse}
    measure(args, builder[args.op](args))


if __name__ == "__main__":
    main()
