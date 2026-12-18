"""Import-light declarations for SM90 experts, routing and combination.
Twin classes cover sorted-topk/O2 routing and fixed-order/EP combination;
leaf plan, leaf dtype and activation are the expert region's inputs."""


from isoexec.core.registry import ANY, ImplSpec, OneOf

#: The FC1 GLU epilogue's activation. The arithmetic is the CUDA sources' -- ``csrc/chunk_fc1.cuh``,
#: ``csrc/gathered_fc1.cuh``, ``csrc/wide_fc1.cuh`` and ``csrc/small_gemm.cuh`` each spell
#: ``x / (1 + expf(-x))`` inline -- and ``mlp.act`` owns the reference function this names.
FC1_GLU_ACT = "silu"

# Combine walks ascending expert ID, then route slot within each expert (csrc/compact_combine.cuh).
SM90_COMBINE_ORDER = "ascending_expert_then_slot"

_SM90 = frozenset({"sm90"})
KORDER = "moe.combine.korder_fp32"
SORTED_TOPK = "moe.route.sorted_topk"
#: The fc2 leaf-tree plan the caller supplies, plus the activation the expert MLP calls (`mlp.act`
#: owns its arithmetic).
_EXPERT_INPUTS = {"leaves": ANY, "leaf_dtype": OneOf("bf16", "fp32"), "act": ANY}

IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(op="moe.route_mechanics", impl_id="deterministic_softmax_topk", version=1, supported_archs=_SM90),
    ImplSpec(op="moe.expert_mlp", impl_id="cuda_wgmma_after_fc2_v1", version=1,
             supported_archs=_SM90, inputs=dict(_EXPERT_INPUTS)),
    ImplSpec(
        op="moe.route_score",
        impl_id="deterministic_fp32_gemm",
        # v2: FP32 operands, one ascending fma.rn.f32 chain per output (mm_sm90.fp32_tiles); v1 ran the vendored
        # Triton tl.dot, which truncated the operands to TF32 (a violation of ROUTER_DTYPE = "fp32").
        # v3: the router shapes (K % 1024, N % 64) run mm_sm90.fp32_tiles' x3 program: FP32 operands split exactly
        # into three bf16 parts, 9 wgmma K16 steps a block on FP32 accumulators, 8 lanes of 64-term units, add tree
        # (other bits than v2, same FP32 contract); other FP32 shapes keep the v2 chain.
        version=3,
        supported_archs=_SM90,
    ),
    ImplSpec(
        op="moe.route_mechanics",
        impl_id="deterministic_sorted_topk",
        # v2: the top-k renormaliser is ``ROUTER_NORM_REDUCER`` (one FP32 chain in ascending expert ID,
        # ``eager.renorm_selected``); v1 normalised with ``softmax_batch_invariant`` over the selection order.
        version=2,
        supported_archs=_SM90,
        twin_class=SORTED_TOPK,
    ),
    ImplSpec(
        op="moe.route_mechanics",
        impl_id="fused_o2",
        # v2: the top-k renormaliser is ``ROUTER_NORM_REDUCER`` (one FP32 chain in ascending expert ID,
        # ``eager.renorm_selected``); v1 normalised with ``softmax_batch_invariant`` over the selection order.
        version=2,
        supported_archs=_SM90,
        twin_class=SORTED_TOPK,
    ),
    # Sigmoid scores with a no-aux expert bias and group top-k: a different selection function,
    # not a different implementation of the same one.
    ImplSpec(op="moe.route_mechanics", impl_id="sigmoid_noaux_bias_select", version=1, supported_archs=_SM90),
    ImplSpec(
        op="moe.expert_mlp",
        impl_id="cuda_wgmma_v1",
        version=1,
        supported_archs=_SM90,
        inputs=dict(_EXPERT_INPUTS),
    ),
    ImplSpec(
        op="moe.combine",
        impl_id="pik_leaf_tree",
        version=1,
        supported_archs=_SM90,
        twin_class=KORDER,
    ),
    ImplSpec(
        op="moe.combine",
        impl_id="pik_leaf_tree_ep_owner_fold",
        version=1,
        supported_archs=_SM90,
        twin_class=KORDER,
    ),
    ImplSpec(op="moe.shared_expert", impl_id="eager", version=1, supported_archs=_SM90),
)


# ---- Reducer declarations (isoexec/ops/schedule_policy.py). The kernels' cuts must equal these.
#: FC2's contraction over the intermediate width I: rule 3. ``d_max`` is the placement's leaf count
#: (``ISOEXEC_PIK_LEAVES``, the largest TP of either side); the WGMMA reducer's exact block is a k16 atom; it
#: declares no ``min_segment`` (one FP32 accumulator chain per leaf), so G = 1: one segment of I / d_max per
#: shard, rounded to the operand dtype, adjacent tree over the d_max shards (lower index on the left).
FC2_REDUCER = {"rule": 3, "block": 16, "min_segment": None, "max_segments": None, "leaf_dtype": "operand"}
#: FC1's input gradient, the contraction over the 2I gate/up width (``ops.fc1_dgrad_leaves``): rule 3 with FC2's
#: reducer. The 2I axis is ETP-sharded as matching gate and up row ranges, so shard ``l`` of ``d_max`` is gate rows
#: ``l*I/d_max..`` then the same up rows (``2I / d_max`` positions): one K16 chain per shard, rounded to the operand
#: dtype, adjacent tree over the ``d_max`` shards. An ETP rank folds its ``d_max / ETP`` shards and the cross-rank tree
#: (``pik`` tree all-reduce, lower rank on the left) finishes it; at EP>1 the FC2 tree finishes the same way
#: (``expert_parallel._ETPReduceRows``).
DGRAD_REDUCER = {**FC2_REDUCER, "shard": "gate_l_then_up_l"}
#: The routed k-sum: rule 2 (sum over data-selected coordinates), one segment per selected expert, an FP32
#: chain in ascending global expert ID (then route slot), the shared expert added after the chain, one final
#: narrowing (``SM90_COMBINE_ORDER``).
KSUM_REDUCER = {"rule": 2, "order": SM90_COMBINE_ORDER, "accumulator": "fp32", "shared": "after_chain"}
#: The router's top-k softmax normaliser (sum of exp over the k selected experts): rule 2, one segment per
#: selected expert, an FP32 chain from the first selected term in ascending expert ID. One definition for both
#: sides: ``eager.renorm_selected`` (trainer, and the engine's fallback) and ``moe_router_o2_kernel`` (engine).
ROUTER_NORM_ORDER = "ascending_expert"
ROUTER_NORM_REDUCER = {"rule": 2, "order": ROUTER_NORM_ORDER, "accumulator": "fp32"}


def fc2_policy(intermediate: int, d_max: int):
    """``schedule_policy`` segments for FC2's K at leaf count ``d_max``."""
    from isoexec.ops import schedule_policy

    if intermediate % d_max:
        raise ValueError(f"I={intermediate} does not split into {d_max} leaves")
    return schedule_policy.reduce(intermediate // d_max, b=FC2_REDUCER["block"],
                                  min_segment=FC2_REDUCER["min_segment"], max_segments=FC2_REDUCER["max_segments"])


def fc2_bound(intermediate_local: int, n_leaves_local: int) -> dict:
    """What ``ops.fc2`` binds on one rank: ``n_leaves_local`` leaves of ``K_local / n_leaves_local`` columns."""
    return {"S": intermediate_local // n_leaves_local, "G": 1, "leaves": n_leaves_local}


def dgrad_policy(intermediate: int, d_max: int):
    """``schedule_policy`` segments for FC1's input-gradient K (2I) at leaf count ``d_max``."""
    from isoexec.ops import schedule_policy

    if intermediate % d_max:
        raise ValueError(f"I={intermediate} does not split into {d_max} leaves")
    return schedule_policy.reduce(2 * intermediate // d_max, b=DGRAD_REDUCER["block"],
                                  min_segment=DGRAD_REDUCER["min_segment"], max_segments=DGRAD_REDUCER["max_segments"])


def dgrad_bound(intermediate_local: int, n_leaves_local: int) -> dict:
    """What ``ops.fc1_dgrad_leaves`` binds on one rank: ``n_leaves_local`` leaves of ``2 * I_local / n_leaves_local``."""
    return {"S": 2 * intermediate_local // n_leaves_local, "G": 1, "leaves": n_leaves_local}


def ksum_policy():
    from isoexec.ops import schedule_policy

    return schedule_policy.selected()
