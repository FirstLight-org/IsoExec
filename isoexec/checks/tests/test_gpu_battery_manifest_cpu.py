"""Index isolated GPU batteries and check manifest completeness in the CPU lane."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[3]

REQUIRE_ENV = "ISOEXEC_GPU_BATTERIES"


@dataclass(frozen=True)
class Battery:
    """One battery, the way its own docstring says to run it."""

    path: str
    claim: str
    mode: str = "script"
    argv: tuple[str, ...] = ()
    timeout_s: int = 900
    extra_env: dict = field(default_factory=dict)
    #: The one device arch (``core.arch`` tag) whose kernels the claim is about; "" when any GPU can witness it.
    arch: str = ""

    def command(self) -> list[str]:
        target = str(_REPO_ROOT / self.path)
        if self.mode == "pytest":
            return [sys.executable, "-m", "pytest", target, "-q", "-rs"] + list(self.argv)
        return [sys.executable, target] + list(self.argv)


BATTERIES: tuple[Battery, ...] = (
    Battery(
        "isoexec/ops/collectives/tests/context_parallel_seams_gpu.py",
        "CP=2 trainer seams on one SM100 GPU (two Gloo ranks): the gqa_sm100 core's CP form and GDN's "
        "head-wise region give every local row and gradient the CP=1 bits.",
        mode="pytest",
        arch="sm100",
    ),
    Battery(
        "isoexec/runtimes/vllm/tests/weights_sleep_gpu.py",
        "exact level-2 sleep on vLLM's real CuMem pool: every non-Parameter byte of the weights pool survives "
        "sleep(2) + wake_up, and the pool is bitwise identical once Parameters are rewritten (1 GPU).",
    ),
    Battery(
        "isoexec/runtimes/vllm/tests/cpr_slab_sleep_gpu.py",
        "the CPR boundary store's slab on vLLM's real CuMem pool with every layer's arena declined: the slab is the "
        "tagged allocation and installs the sleep hooks, sleep(2) releases it without a host copy, and after a "
        "staged wake (weights, then kv_cache) it is mapped again and captures and restores exactly (1 GPU).",
    ),
    Battery(
        "isoexec/runtimes/vllm/tests/gdn_slot_map_gpu.py",
        "GDN slot-map growth at vLLM's cache initialization on its real CuMem pool: the grown map keeps its rows and "
        "the weights tag, CUDA graphs captured over it replay exactly after a level-1 sleep at an unchanged address, "
        "and growth after finalization is refused (1 GPU).",
    ),
    Battery(
        "isoexec/ops/moe/moe_sm100/tests/moe_relations_gpu.py",
        "SM100 router selection, canonical combine order, expert segment-tree invariance, and float64 accuracy.",
        arch="sm100",
    ),
    Battery(
        "isoexec/ops/mm/mm_sm100/tests/mm_sm100_battery_gpu.py",
        "SM100 fixed-segment GEMM accuracy and bitwise invariance across execution plans and batch composition.",
        arch="sm100",
    ),
    Battery(
        "isoexec/ops/attention/tests/eager_no_runtime_gpu.py",
        "the eager attention binding runs with no runtime package importable (needs a fresh interpreter: "
        "it installs a meta-path finder).",
    ),
    Battery(
        "isoexec/ops/mm/tests/mm_fwd_only_bmm_gpu.py",
        "the forward-scoped bmm replacement is active in forward and absent in backward.",
    ),
    Battery(
        "isoexec/ops/mm/tests/mm_column_slice_gpu.py",
        "a column slice of the head GEMM is exact, and the provider that actually served is the "
        "one reported.",
        mode="pytest",
    ),
    Battery(
        "isoexec/ops/moe/tests/shared_expert_biteq_gpu.py",
        "moe.shared_expert:eager is row/batch invariant -- a token's output is bit-identical alone, "
        "in a batch of 8 and at position 5000 of 8192 -- and the two mm providers give it the same "
        "bits. That invariance IS the trainer-long-batch vs engine-decode-row claim.",
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/moe/moe_sm90/tests/moe_router_fused_o2_gpu.py",
        "TWIN_PROOFS['moe.route.sorted_topk'] in full: the fused O2 router makes the same selection "
        "and the same probs as the dense reference, under the (score desc, index asc) tie rule.",
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/logprobs/tests/logprobs_head_biteq_gpu.py",
        "logprobs.head:eager is ROW-INVARIANT -- a row's logits are the same bits scored alone as "
        "inside a batch of 8192 -- which is the half of TWIN_PROOFS['logprobs.row_select'] a CPU "
        "cannot decide. Composed with tests/test_row_select_biteq_cpu.py it is the engine-vs-trainer "
        "shared-row claim end to end.",
        argv=("--negative-controls", "--vendor"),
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/gdn/shared/tests/gdn_native_kernel_parity_test_gpu.py",
        "half of TWIN_PROOFS['gdn.cpr']: the fused GDN core matches the unfused chain.",
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/gdn/shared/tests/gdn_vendored_determinism_gpu.py",
        "the vendored GDN and conv kernels are run-to-run deterministic (value, bit pattern, finite) at "
        "production per-rank geometry and chunk-boundary packs.",
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/gdn/shared/tests/gdn_conv_vjp_biteq_gpu.py",
        "the GDN conv VJP is bitwise-equal to the reference backward.",
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/collectives/tests/pik_narrow_leaf_battery_gpu.py",
        "the fixed-tree reduction holds at narrow leaf counts, including the shared expert's fc2.",
    ),
    Battery(
        "isoexec/ops/moe/tests/moe_context_parallel_gpu.py",
        "the released MoE layer under a CP=2 cut, at EP1 and with the CP pair as the EP=2 group: every "
        "local row's output, router scores and input gradient equal the CP=1 bits, and backward is "
        "deterministic (two Gloo ranks on one SM90 or SM100 GPU).",
        mode="pytest",
        timeout_s=3600,
    ),
    Battery(
        "isoexec/ops/moe/moe_sm90/tests/operand_roles_gpu.py",
        "SM90 MoE: engine decode FC1 (weight as the wgmma A operand) equals trainer FC1 (activations as A) bit for "
        "bit on the production kernels with a wide exponent spread (one H100).",
        mode="pytest",
        arch="sm90",
    ),
    Battery(
        "isoexec/ops/moe/moe_sm90/tests/window_routes_gpu.py",
        "SM90 MoE: the windowed route plan, the SUB=2 compact-root FC2 and the in-place single-leaf node each equal "
        "the path they replaced, bitwise (one H100).",
        mode="pytest",
        arch="sm90",
    ),
    Battery(
        "isoexec/ops/moe/tests/router_modes_gpu.py",
        "SM90 rollout == trainer on the released MoE layer under the production installs: router scores, expert "
        "ids, probabilities, output and logprobs are the same bits under inference_mode (engine), no_grad, grad "
        "and Megatron's checkpoint forward and re-forward, at M = 64, 1024, 1025, 4096 (one H100).",
        mode="pytest",
        timeout_s=1800,
        arch="sm90",
    ),
    Battery(
        "isoexec/ops/moe/router_sm100/tests/router_relations_gpu.py",
        "SM100 fused routers: select-only and fused tables equal the torch program bit for bit, invariant "
        "to batch, ownership point and graph replay; the backward equals its reference op for op.",
        timeout_s=1800,
        arch="sm100",
    ),
    Battery(
        "isoexec/models/glm5_3_flash/tests/bf16_post_down_mega_gpu.py",
        "post-down BF16 MegaMoE on one SM100 (mega.experts, no EP) equals an independently evaluated oracle "
        "(per-expert BF16 MLP roots, FP32 slot fold weighted after the down projection, shared expert last, one BF16 "
        "rounding) bit for bit at 1/8/32/128 rows, eager and in CUDA-graph replays with changed rows and routes.",
        timeout_s=1800,
        arch="sm100",
    ),
    Battery(
        "isoexec/models/glm5_3_flash/tests/bf16_direct_slots_gpu.py",
        "the direct BF16 slot projections (moe_sm100.sparse_slots.SlotProjections) equal the dense expert oracle bit "
        "for bit at 1-15 tokens under declarations 37 and 211, eager and in CUDA-graph replays that change rows, "
        "routes, scores and weight rows in place (one SM100).",
        timeout_s=1800,
        arch="sm100",
    ),
    Battery(
        "isoexec/models/glm5_3_flash/tests/bf16_direct_slot_fold_stress_gpu.py",
        "the ordered local completion fold of the direct slot projections stays bit-exact against the oracle over "
        "64 rounds of two CUDA graphs (1 and 7 rows) replayed on independent streams with changing inputs and expert "
        "ids (one SM100).",
        timeout_s=1800,
        arch="sm100",
    ),
    Battery(
        "isoexec/models/glm5_3_flash/tests/bf16_direct_slot_refresh_gpu.py",
        "a persistent BF16 expert binding (Bf16CheckpointProjections.prepare_engine_experts) captured before its "
        "first eager call replays the ungrouped reference's bits, keeps its buffer addresses when the router, bias "
        "and named expert weights are replaced and re-prepared, and then replays the new weights' bits; pooled eager "
        "calls match too (declarations 37 and 211, one SM100).",
        timeout_s=1800,
        arch="sm100",
    ),
    Battery(
        "isoexec/models/glm5_3_flash/tests/bf16_mega_serving_gpu.py",
        "engine preparation through the BF16 provider at one rank (64 experts): MoE outputs at 1/7/128 rows equal the "
        "ungrouped oracle bit for bit, and graphs captured before an in-place and a fresh-storage weight update "
        "(persistent.refresh) replay the updated weights' bits without moving the persistent buffers (one SM100).",
        timeout_s=1800,
        arch="sm100",
    ),
    Battery(
        "isoexec/models/glm5_3_flash/tests/prefix_cache_engine_gpu.py",
        "the GLM prefix-cache page move (prefix.move over bind_pages) copies a KDA record and convolution window to "
        "the next page and zeroes a fresh sequence's first page, is a no-op off a page boundary, and does the same "
        "from a CUDA-graph replay with changed positions. The micro mode only: the four-layer APC run needs the "
        "slice named by ISOEXEC_GLM53_SLICE and is not driven from here.",
        argv=("micro",),
    ),
)

NOT_RUN_HERE: dict[str, str] = {
    "isoexec/ops/collectives/tests/cp_contiguous_nccl_gpu.py": (
        "a torchrun script (one NCCL rank per GPU, 2 or 4 GPUs): contiguous CP attention + GDN hand-off over real "
        "point-to-point, bitwise vs CP=1; run with torchrun --nproc-per-node N"
    ),
    "isoexec/ops/collectives/tests/cp_conv_exact_dx_nccl_gpu.py": (
        "a torchrun script (one NCCL rank per GPU, 2, 4 or 8 GPUs): the contiguous-CP conv tail on the sm90 trainer "
        "conv, forward and every row's input gradient bitwise vs CP=1; run with torchrun --nproc-per-node N"
    ),
    "isoexec/runtimes/tests/cp_cpr_nccl_gpu.py": (
        "a torchrun script (one NCCL rank per GPU, 2, 4 or 8 GPUs): contiguous CP of the sm90 CPR GDN core, rows "
        "and input gradients bitwise vs CP=1; run with torchrun --nproc-per-node N"
    ),
    "isoexec/ops/moe/tests/ep_etp_matrix_gpu.py": (
        "multi-mode EP x ETP battery: one torchrun per Megatron NCCL layout (4/8 ranks) plus a 1-GPU reference and a "
        "compare pass; driven by its suite mode (see its docstring), not by one pytest process"
    ),
    "isoexec/ops/moe/tests/etp_gather_members_gpu.py": (
        "two NCCL ranks, one GPU each (torchrun --nproc-per-node 2): the unpadded expert-tensor gather with uneven, "
        "empty and equal member sizes; not one pytest process"
    ),
    "isoexec/ops/moe/tests/ep_matrix_gpu.py": (
        "multi-mode EP battery: one torchrun per NCCL layout (2/4 ranks), 8/16-rank simulations on one GPU, then "
        "a compare pass; driven by a session script (see its docstring), not by one pytest process"
    ),
    "isoexec/runtimes/vllm/tests/cpr_apc_engine_gpu.py": (
        "builds vLLM engines (TP1 and TP2) per case from a GDN checkpoint named by ISOEXEC_TEST_GDN_MODEL_PATH, "
        "which no CPU-lane run provides"
    ),
    "isoexec/models/deepseek_v4_1_flash/tests/prefix_cache_engine_gpu.py": (
        "builds nine vLLM engines, each in its own child process (about half an hour on one B200), from a DeepSeek "
        "V4.1 checkpoint named by ISOEXEC_TEST_V41_MODEL_PATH, which no CPU-lane run provides"
    ),
    "isoexec/runtimes/vllm/tests/cpr_v2_engine_gpu.py": (
        "builds a vLLM engine per case from a GDN checkpoint named by ISOEXEC_TEST_GDN_MODEL_PATH, which "
        "no CPU-lane run provides"
    ),
    "isoexec/ops/moe/moe_sm90/tests/owner_graph_tp8_gpu.py": (
        "8-rank NCCL owner-combine graph and saved-reference check; needs torchrun"
    ),
    "isoexec/ops/collectives/tests/pik_capture_pool_lifetime_gpu.py": (
        "2-rank torch.distributed.run; a single-process pytest worker cannot launch it"
    ),
    "isoexec/ops/collectives/tests/rs_bf16_wire_gpu.py": (
        "multi-GPU NCCL/P2P wire test; needs a reserved multi-device allocation"
    ),
    "isoexec/ops/collectives/tests/seq_p2p_gather_gpu.py": (
        "torchrun on an even number (>= 4) of ranks, and its body runs at import -- it asserts the "
        "world size before any function is called, so it can never be collected, only launched"
    ),
    "isoexec/ops/collectives/tests/collectives_multirank_battery_gpu.py": (
        "spawns --tp NCCL ranks itself and needs that many visible GPUs; one pytest worker owns one"
    ),
    "isoexec/ops/collectives/tests/pik_owner_allreduce_gpu.py": (
        "spawns --world NCCL ranks itself (or --sim on one GPU) and needs that many visible GPUs"
    ),
    "isoexec/ops/collectives/tests/pik_owner_flat_gpu.py": (
        "spawns --world NCCL ranks itself (one GPU per rank, 2 to 8) and needs that many visible GPUs"
    ),
    "isoexec/ops/collectives/tests/pik_owner_flat_seq_gpu.py": (
        "spawns --world NCCL ranks itself (4 by default, one GPU per rank) and needs that many visible GPUs"
    ),
    "isoexec/ops/collectives/tests/pik_owner_admit_scope_gpu.py": (
        "spawns 3 NCCL ranks itself (overlapping groups {0,1}, {1,2}, {0,2}; one GPU per rank) and needs 3 visible GPUs"
    ),
    "isoexec/ops/collectives/tests/pik_owner_flat_lazy_gpu.py": (
        "spawns 2 NCCL ranks itself (one GPU per rank; reads device memory from the driver, so the GPUs must be "
        "otherwise idle) and needs 2 visible GPUs"
    ),
    "isoexec/ops/collectives/tests/pik_gather_vocab_gpu.py": (
        "spawns --world NCCL ranks itself (the engine's symmetric-memory logits gather vs NCCL all-gather) "
        "and needs that many visible GPUs"
    ),
    "isoexec/ops/collectives/tests/pik_owner_lamport_gpu.py": (
        "multi-rank Lamport protocol + fused add+RMSNorm epilogue battery (--world N spawns N ranks); its "
        "single-GPU half (--sim) needs no peers but shares the script"
    ),
    "isoexec/ops/collectives/tests/pik_overlap_gpu.py": (
        "spawns --world NCCL ranks itself (optionally one visible GPU per rank, --ray-sim) or --sim on one GPU"
    ),
    "isoexec/ops/collectives/tests/pik_ce_overlap_gpu.py": (
        "spawns --world NCCL ranks itself (one GPU per rank) and needs that many visible GPUs"
    ),
    "isoexec/ops/collectives/tests/pik_rp_chunk_gpu.py": (
        "spawns --world NCCL ranks itself (one SM90 GPU per rank, 2 to 8) and needs that many visible GPUs"
    ),
    "isoexec/ops/collectives/tests/pik_rp_chunk_reuse_gpu.py": (
        "spawns --world NCCL ranks itself (one SM90 GPU per rank) and needs that many visible GPUs"
    ),
    "isoexec/ops/collectives/tests/pik_rp_chunk_graph_gpu.py": (
        "spawns --world NCCL ranks itself (one SM90 GPU per rank, 2 or 4) and needs that many visible GPUs; its "
        "layout / config / mode / diverge legs pass only when no rank hangs (--timeout)"
    ),
    "isoexec/ops/collectives/tests/pik_plan_memo_gpu.py": (
        "launched under torchrun (its docstring), one GPU per rank; a single-process pytest worker cannot launch it"
    ),
    "isoexec/ops/collectives/tests/symm_setup_groups_gpu.py": (
        "spawns --world NCCL ranks itself (2 or 4, one GPU each) and needs that many visible GPUs"
    ),
    "isoexec/ops/collectives/tests/pik_p2p_groups_gpu.py": (
        "spawns --world NCCL ranks itself (one GPU each) and needs that many visible GPUs"
    ),
    "isoexec/ops/collectives/tests/pik_workspace_lifetime_gpu.py": (
        "requires --out for its workspace ownership, stream-lifetime and graph-replay receipt"
    ),
    "isoexec/runtimes/megatron/tests/grad_kernels_gpu.py": (
        "needs a live megatron.core plus a built model; belongs to the trainer gate, not a unit run"
    ),
    "isoexec/models/deepseek_v4_1_flash/tests/prefix_cache_engine_gpu.py": (
        "builds vLLM engines (nine starts, each in a child process) from a DeepSeek V4.1 checkpoint named by "
        "ISOEXEC_TEST_V41_MODEL_PATH, which no CPU-lane run provides; without it its pytest cases skip and exit 0, "
        "which would witness nothing"
    ),
    "isoexec/models/glm5_3_flash/tests/engine_check_gpu.py": (
        "builds an in-process vLLM engine of the GLM-5.3-Flash slice named by ISOEXEC_GLM53_SLICE (read at import), "
        "which no CPU-lane run provides; belongs to the engine gate"
    ),
    "isoexec/models/glm5_3_flash/tests/sync_check_gpu.py": (
        "builds an in-process vLLM engine and a Megatron trainer of the slice named by ISOEXEC_GLM53_SLICE; belongs "
        "to the weight-sync gate"
    ),
    "isoexec/models/glm5_3_flash/tests/trainer_check_gpu.py": (
        "builds the Megatron trainer of the slice named by ISOEXEC_GLM53_SLICE on one GPU; belongs to the trainer gate"
    ),
    "isoexec/models/glm5_3_flash/tests/trainer_ep_sum_check_gpu.py": (
        "torchrun --nproc-per-node 2 (its docstring) over the BF16 slice named by ISOEXEC_GLM53_SLICE: the Megatron "
        "trainer's per-step EP gradient sum; a single-process pytest worker cannot launch it"
    ),
    "isoexec/models/glm5_3_flash/tests/bf16_published_owner_serving_gpu.py": (
        "takes a GLM-5.3 checkpoint directory as its argument (layer 3's published weights), which no CPU-lane run "
        "provides"
    ),
    "isoexec/models/glm5_3_flash/tests/bf16_trainer_ep_gpu.py": (
        "torchrun with --checkpoint naming the published GLM-5.3 BF16 checkpoint (its first MoE layer at physical "
        "TP/EP); needs both the ranks and the checkpoint"
    ),
    "isoexec/models/glm5_3_flash/tests/bf16_post_down_peer_gpu.py": (
        "torchrun on 2 or 4 ranks (it asserts the world size): FP32 NVLink expert returns and the ordered post-down "
        "home fold"
    ),
    "isoexec/models/glm5_3_flash/tests/bf16_replicated_gpu.py": (
        "torchrun (reads LOCAL_RANK, initializes NCCL): the two FP32 expert-root transports exist only at EP > 1"
    ),
    "isoexec/models/glm5_3_flash/tests/bf16_replicated_mega_gpu.py": (
        "torchrun (reads LOCAL_RANK, initializes NCCL): replicated-input MegaMoE across ranks vs the oracle and the "
        "dispatch protocol, with optional --stress replays"
    ),
    "isoexec/models/glm5_3_flash/tests/bf16_replicated_mega_geometry_gpu.py": (
        "torchrun --nproc-per-node 4 (its docstring): replicated MegaMoE across alternating tile geometries at the "
        "GLM-5.3 shape; a hang exits 3"
    ),
    "isoexec/models/glm5_3_flash/tests/bf16_tp_subtree_gpu.py": (
        "torchrun (reads LOCAL_RANK, initializes NCCL): the physical TP KDA subtree transport and its rank order "
        "need TP >= 2"
    ),
    "isoexec/ops/collectives/tests/ordered_two_peer_gpu.py": (
        "torchrun on exactly two ranks (it asserts world size 2): the two-rank FP32 gradient chain on NCCL"
    ),
    "isoexec/ops/moe/router_sm100/tests/concurrent_graphs_gpu.py": (
        "takes a GLM-5.3 checkpoint directory as its argument (layer 3's router weight and bias), which no CPU-lane "
        "run provides"
    ),
    "isoexec/models/glm5_3_flash/tests/trainer_sp_check_gpu.py": (
        "torchrun on 4 GPUs (its docstring), --arm tp then --arm sp over the BF16 slice named by ISOEXEC_GLM53_SLICE: "
        "SP's log-probs and gradients equal TP's bit for bit"
    ),
}


def _uncollected_battery_files() -> list[str]:
    """Every ``*_gpu.py`` a default ``pytest`` would NOT collect, repo-relative and sorted."""
    found = []
    for path in sorted((_REPO_ROOT / "isoexec").rglob("*_gpu.py")):
        if "__pycache__" in path.parts or path.name.startswith("test_"):
            continue
        found.append(path.relative_to(_REPO_ROOT).as_posix())
    return found


def test_manifest_covers_every_battery_file():
    """CPU, always runs: no battery file is invisible to both pytest and this manifest."""
    on_disk = _uncollected_battery_files()
    assert len(on_disk) >= 20, f"only {len(on_disk)} battery files found; the scan is probably wrong"
    known = {b.path for b in BATTERIES} | set(NOT_RUN_HERE)
    missing = [p for p in on_disk if p not in known]
    assert not missing, (
        "battery files that a default pytest does not collect and this manifest does not name "
        f"either -- they are evidence nothing runs: {missing}. Add a Battery(...) for each, or an "
        "entry in NOT_RUN_HERE saying why it cannot be driven from here."
    )
    stale = sorted(known - set(on_disk))
    assert not stale, f"manifest names battery files that no longer exist: {stale}"


def test_manifest_entries_are_distinct_and_present():
    paths = [b.path for b in BATTERIES]
    assert len(paths) == len(set(paths)), "a battery is listed twice"
    assert not (set(paths) & set(NOT_RUN_HERE)), "a battery is both run and excluded"
    for battery in BATTERIES:
        assert (_REPO_ROOT / battery.path).is_file(), battery.path
        assert battery.claim.strip(), f"{battery.path} names no claim"
        assert battery.arch in ("", "sm90", "sm100"), f"{battery.path} names an unknown arch {battery.arch!r}"
