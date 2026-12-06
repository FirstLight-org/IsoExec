#!/usr/bin/env python3
"""Configuration matrix for the zero-update parallelism forward experiment.

This file is the single source of truth for which configurations run, on how many GPUs, in which
order, and which IsoExec or harness work must land before a configuration may run. Every launcher
reads it; nothing else lists cases.

Terms:
- Enabled: every worker executes the IsoExec model and numerical operations; installation alone
  is insufficient. Native: stock runtime computation with IsoExec activation and patches disabled.
- Full logprobs: FP32 log probabilities of every vocabulary entry at every valid response position.
- Phase "inference": vLLM generates from the fixed prompt and keeps its full logprobs.
- Phase "scoring": Megatron recomputes full logprobs for tokens an inference case generated.

No case runs backward or an optimizer step.

Run ``python cases.py`` to print the ordered plan, ``python cases.py --json`` for machine output.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field

# DeltaAI ghx4: four GH200 per node (default). One 8xB200 node: PM_GPUS_PER_NODE=8 (b200/env.sh),
# so every case, 8-GPU ones included, runs on one node without Ray or a cross-node TP group.
GPUS_PER_NODE = int(os.environ.get("PM_GPUS_PER_NODE", "4"))
MAX_GPUS = 8

MODEL = "Qwen/Qwen3.5-35B-A3B"
MODEL_REVISION = "59d61f3ce65a6d9863b86d2e96597125219dc754"
MODEL_VOCAB = 248320  # text_config.vocab_size; every full row has this many entries
DATASET = "openai/gsm8k"
DATASET_CONFIG = "main"
DATASET_SPLIT = "train"
DATASET_ROW = 0
DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"

# Runtime pins. vLLM is the version in the DeltaAI runtime (SkyRL d8700468 lock).
VLLM_VERSION = "0.33.0"
VLLM_COMMIT = "4ba787ec9959e566d3b587a796dff07673324da5"  # tag v0.33.0
MEGATRON_CORE_COMMIT = "ed9c2c8c1cf4a5438922ae8d215181e7c8b9e0fe"  # megatron-core 0.21.0 in the lock
MEGATRON_BRIDGE_COMMIT = "7171584bd7452caf2adfa6afd12fb89cc37fbc64"  # megatron-bridge 0.8.0 in the lock

# Length policy (user decision 2026-11-10: lengths are maximal). max_model_len is the model's
# max_position_embeddings; the prompt is never truncated and the output cap is whatever remains.
# Generation stops at EOS; it does not force tokens after EOS.
MAX_MODEL_LEN = 262144
STOP_AT_EOS = True

# Work items a case can depend on. A case whose requirements are not all in IMPLEMENTED is refused
# by every launcher instead of running in a degraded form.
REQUIREMENTS = {
    "megatron_sp_padding": "Scoring pads the packed input to a multiple of TP for SP, keeps every real "
                           "token, and compares only the original response rows.",
    "megatron_cp": "IsoExec MegatronModel with context_parallel_size>1 for Qwen3.5 GDN/MoE "
                   "(ordered context parallelism, zanderjiang/IsoExec#170).",
    "megatron_cp_ep": "IsoExec MegatronModel with CP>1 and EP>1 together "
                      "(PR #170 refused it only because it was not implemented then).",
    "vllm_ep": "IsoExec VllmModel with enable_expert_parallel=True.",
    "vllm_runner_v2": "IsoExec vLLM integration on Model Runner V2 (the IsoExec default since "
                      "zanderjiang/IsoExec#170; vLLM refuses Model Runner V1 with PCP>1).",
    "vllm_pcp": "Prefill context parallel in the IsoExec Model Runner V2 path (ordered context "
                "parallelism, zanderjiang/IsoExec#170).",
    "vllm_dcp": "Decode context parallel in the IsoExec Model Runner V2 path (ordered context "
                "parallelism, zanderjiang/IsoExec#170).",
    "vllm_native_cp": "Stock vLLM PCP/DCP support for the Qwen3.5 hybrid GDN model at the pinned "
                      "revision (unverified; upstream tests cover MLA models).",
    "vllm_native_pcp_non_mla": "Stock vLLM v0.33.0 Model Runner V2 PCP supports MLA models only "
                               "(vllm/v1/worker/gpu/pcp_manager.py:164-165); Qwen3.5 is GQA, so "
                               "Native PCP shapes are not run (user decision 2026-11-13).",
    "vllm_engine_sp": "IsoExec engine sequence parallelism on vLLM Model Runner V2 "
                      "(additional_config.isoexec.engine_sp): zero-padded ceil(T/TP) token chunks between "
                      "components and the fixed-tree reduce-scatter (isoexec/runtimes/vllm/sequence_parallel.py).",
    "vllm_native_sp_compile": "Stock vLLM sequence parallelism is an Inductor compilation pass "
                              "(compilation_config.pass_config.enable_sp), and the matrix pins compilation "
                              "mode 0, so Native SP shapes are not run.",
    "native_full_rows_vllm": "Full-vocabulary FP32 rows from stock vLLM without IsoExec kernels "
                             "or normalization.",
    "megatron_native_scoring": "Stock Megatron (Megatron-Bridge) Qwen3.5 MoE forward that returns "
                               "full FP32 rows without IsoExec.",
}

# Requirements whose code exists and has passed Codex review. Launchers run a case only when every
# requirement is here. A key here but not in VERIFIED has not been evaluated on GPU yet: its case
# runs as an evaluation and the receipt says so.
IMPLEMENTED: frozenset[str] = frozenset({
    "megatron_sp_padding",       # score_megatron.packed_inputs
    "megatron_cp",               # isoexec/runtimes/megatron/model.py (zanderjiang/IsoExec#170)
    "vllm_ep",                   # isoexec/runtimes/vllm/model.py accepts EP for MoE layers
    "vllm_runner_v2",            # isoexec/runtimes/vllm/vllm_patches.apply_vllm_isoexec_env
    "vllm_pcp",                  # isoexec/runtimes/vllm/context_parallel.py
    "vllm_dcp",                  # isoexec/runtimes/vllm/context_parallel.py
    "megatron_cp_ep",            # CP>1 with EP>1 admitted in isoexec/runtimes/megatron/model.py
                                 # (user decision 2026-11-13); first evaluated on GPU here
    "native_full_rows_vllm",     # infer_vllm.install_native_full_rows
    "vllm_native_cp",            # stock vLLM runs as configured; a refusal is a recorded result
    "megatron_native_scoring",   # score_megatron.build_native
    "vllm_engine_sp",            # isoexec/runtimes/vllm/sequence_parallel.py; Codex and Claude reviewed,
                                 # not yet evaluated on GPU
})
# Runtimes in the current run: vLLM inference and Megatron scoring. Launchers skip inactive runtimes.
ACTIVE_RUNTIMES: frozenset[str] = frozenset({"vllm", "megatron"})
# Modes in the current run (user decision 2026-11-13): the Enabled block first, then Native
# (IsoExec disabled). Native runs every vLLM shape stock vLLM accepts, then every Native Megatron
# case scores every successful Native vLLM output; shapes stock vLLM refuses are not run.
ACTIVE_MODES: frozenset[str] = frozenset({"enabled", "native"})
# Largest case the current allocation tier runs. 8-GPU cases need two DeltaAI nodes; until such an
# allocation exists, launch with PM_MAX_GPUS=4 so consistency and scoring cover the 1/2/4-GPU tier
# only. The value is recorded in every receipt by the launcher's environment.
ACTIVE_MAX_GPUS = int(os.environ.get("PM_MAX_GPUS", str(MAX_GPUS)))
# Context-parallel transport for every CP/PCP/DCP case in this run (user decision 2026-11-13: p2p
# only; all_gather, a2a and a2a+p2p are tested later).
CP_COMM_TYPE = "p2p"
# Attention heads of the pinned model (text_config). vLLM v0.33.0 vllm/config/model.py checks DCP
# against them for GQA models.
NUM_ATTENTION_HEADS = 16
NUM_KV_HEADS = 2

# Requirements evaluated on GPU with their README section 4 evaluation passing.
VERIFIED: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Parallel:
    """Requested degrees. dp and edp are derived, not chosen."""

    tp: int = 1
    sp: bool = False
    ep: int = 1
    cp: int = 1   # Megatron context parallel
    pcp: int = 1  # inference prefill context parallel
    dcp: int = 1  # inference decode context parallel
    pp: int = 1
    dp: int = 1   # inference attention data parallel (vLLM EP size is tp*dp*pcp)

    def label(self) -> str:
        parts = []
        for name in ("tp", "ep", "cp", "pcp", "dcp", "dp", "pp"):
            value = getattr(self, name)
            if value > 1:
                parts.append(f"{name}{value}")
        if self.sp:
            parts.insert(1 if self.tp > 1 else 0, "sp")
        return "-".join(parts) or "base"


@dataclass(frozen=True)
class Case:
    """One runnable configuration of one runtime in one mode."""

    phase: str            # "inference" or "scoring"
    runtime: str          # "vllm" or "megatron"
    mode: str             # "enabled" or "native"
    group: str            # the user's grouping: base, tp_sp, tp, ep, cp, combo, full
    parallel: Parallel
    gpus: int
    requires: tuple[str, ...] = ()
    notes: tuple[str, ...] = field(default=())

    @property
    def case_id(self) -> str:
        return f"{self.runtime}-{self.mode}-{self.parallel.label()}"

    @property
    def nodes(self) -> int:
        return -(-self.gpus // GPUS_PER_NODE)

    def missing(self, implemented: frozenset[str] = IMPLEMENTED) -> tuple[str, ...]:
        return tuple(r for r in self.requires if r not in implemented)

    def runnable(self, implemented: frozenset[str] = IMPLEMENTED) -> bool:
        return not self.missing(implemented)

    @property
    def active(self) -> bool:
        return (self.runtime in ACTIVE_RUNTIMES and self.mode in ACTIVE_MODES
                and self.gpus <= ACTIVE_MAX_GPUS)

    def unverified(self) -> tuple[str, ...]:
        """Implemented requirements this case would evaluate for the first time."""
        return tuple(r for r in self.requires if r in IMPLEMENTED and r not in VERIFIED)


# ---------------------------------------------------------------------------------------------
# The user's selected degrees (2026-11-10). Duplicate rows in the source list are merged.
# ---------------------------------------------------------------------------------------------

def megatron_world(p: Parallel) -> int:
    """Megatron world size: TP*CP*PP*DP for dense layers; EP must divide TP*CP*DP (ETP=1)."""
    dense = p.tp * p.cp * p.pp
    # Smallest DP such that EP experts fit inside the non-PP ranks with ETP=1 when EP>1.
    world = dense
    while (world // p.pp) % p.ep != 0:
        world += dense
    return world


def inference_world(p: Parallel) -> int:
    """Inference world size: TP*PCP*PP*DP. DCP reuses existing TP/PCP ranks."""
    return p.tp * p.pcp * p.pp * p.dp


# Megatron runs SP whenever TP>1 (user decision 2026-11-13), so the plain TP rows would duplicate
# the TP+SP rows and are not listed twice.
MEGATRON_SHAPES: tuple[tuple[str, Parallel, tuple[str, ...]], ...] = (
    ("base", Parallel(), ()),
    ("tp_sp", Parallel(tp=2, sp=True), ()),
    ("tp_sp", Parallel(tp=4, sp=True), ()),
    ("tp_sp", Parallel(tp=8, sp=True), ()),
    ("ep", Parallel(ep=2), ("Implicit DP=2 (ETP=1).",)),
    ("ep", Parallel(ep=4), ("Implicit DP=4 (ETP=1).",)),
    ("ep", Parallel(ep=8), ("Implicit DP=8 (ETP=1).",)),
    ("cp", Parallel(cp=2), ()),
    ("combo", Parallel(tp=2, sp=True, cp=2), (("User listed TP2+CP2 as the common non-MoE trainer shape; it "
                                               "runs on the same MoE model with EP=1 (ETP=TP=2) and SP on."),)),
    ("combo", Parallel(tp=2, sp=True, ep=8), ("Implicit DP=4.",)),
    ("combo", Parallel(tp=4, sp=True, ep=8), ("Implicit DP=2.",)),
    # Degrees may only grow, never be cut (user decision 2026-11-13): the all-on shape runs as
    # requested and needs CP+EP support in MegatronModel.
    ("full", Parallel(tp=2, sp=True, ep=2, cp=2), ()),
)
# CP and EP at degrees 1, 2 and 4: appended so the earlier layouts run first in their tier.
MEGATRON_SHAPES += (
    ("cp", Parallel(cp=4), ()),
    ("combo", Parallel(cp=2, ep=4), ("Implicit DP=2, ETP=1; EP spans both CP and DP ranks.",)),
    ("combo", Parallel(cp=4, ep=2), ("Implicit DP=1, ETP=1; two replicas of each expert shard.",)),
    ("combo", Parallel(cp=4, ep=4), ("Implicit DP=1, ETP=1; CP and EP use the same four ranks.",)),
)


# vLLM v0.33.0 builds EP from the flattened DP x PCP x TP ranks
# (vllm/distributed/parallel_state.py:2327-2336, fused_moe/config.py:1198-1231), so the EP size is
# derived. Requested shapes that vLLM cannot express were redesigned (user decision 2026-11-13):
#   EPn (TP1)            -> TPn + enable_expert_parallel (EP=n); every rank serves the one request
#   TP1+DCP2, TP2+DCP2   -> TP4+DCP2 (PCP=1 needs TP % DCP == 0 and, for GQA, TP > KV heads)
#   TP1+DCP4             -> TP8+DCP4
#   TP2+EP2+PCP2+DCP2    -> TP2+PCP2+DCP2 with EP on (EP=4)
VLLM_SHAPES: tuple[tuple[str, Parallel, tuple[str, ...]], ...] = (
    ("base", Parallel(), ()),
    ("tp", Parallel(tp=2), ()),
    ("tp", Parallel(tp=4), ()),
    ("tp", Parallel(tp=8), ("Two nodes; tp8 > num_key_value_heads=2.",)),
    ("ep", Parallel(tp=2, ep=2), ("Requested EP2 (TP1); vLLM EP = TP2 with EP on.",)),
    ("ep", Parallel(tp=4, ep=4), ("Requested EP4 (TP1); vLLM EP = TP4 with EP on.",)),
    ("ep", Parallel(tp=8, ep=8), ("Requested EP8 (TP1); vLLM EP = TP8 with EP on; two nodes.",)),
    ("cp", Parallel(tp=1, pcp=2), ()),
    ("cp", Parallel(tp=1, pcp=4), ()),
    ("cp", Parallel(tp=4, dcp=2), ("Requested TP1+DCP2 and TP2+DCP2; GQA DCP needs TP > 2 KV heads.",)),
    ("cp", Parallel(tp=8, dcp=4), ("Requested TP1+DCP4; two nodes.",)),
    # Requested TP4+EP8 needs DP2 in vLLM; the user chose TP8+EP8 instead, which is the EP8 row
    # above, so it is not listed twice (user decision 2026-11-13).
    ("combo", Parallel(tp=2, pcp=2, ep=4), ("EP4 = TP2 x PCP2.",)),
    # Preserve the original TP4+PCP2+DCP2 degrees, with and without EP. Their DCP spans PCP and they
    # pass the stock GQA DCP check, so they do not depend on IsoExec's PCP=DCP admission; the
    # Enabled-only rows below do.
    ("combo", Parallel(tp=4, pcp=2, dcp=2), ("Requested TP2+PCP2+DCP2; GQA DCP2 needs TP4; two nodes.",)),
    ("full", Parallel(tp=4, ep=8, pcp=2, dcp=2),
     ("Requested TP2+EP2+PCP2+DCP2; GQA DCP2 needs TP4, so vLLM EP = TP4 x PCP2 = 8; two nodes.",)),
    # IsoExec engine SP (additional_config.isoexec.engine_sp). Stock vLLM SP is an Inductor pass that
    # compilation mode 0 never runs, so the Native rows of these shapes stay blocked.
    ("tp_sp", Parallel(tp=2, sp=True), ()),
    ("tp_sp", Parallel(tp=4, sp=True), ()),
    ("tp_sp", Parallel(tp=8, sp=True), ("Two nodes.",)),
    ("combo", Parallel(tp=2, sp=True, pcp=2), ()),
    ("combo", Parallel(tp=2, sp=True, ep=4, pcp=2), ("EP4 = TP2 x PCP2.",)),
    ("combo", Parallel(tp=8, sp=True, ep=8), ("vLLM EP = TP8 with EP on; two nodes.",)),
)

# This addition satisfies stock vLLM's GQA DCP admission in both modes.
VLLM_SHAPES += (
    ("combo", Parallel(tp=4, ep=4, dcp=2), ("EP4 = TP4; DCP2 spans TP ranks.",)),
)
# Preserve all existing Native declarations, including the blocked PCP/SP rows.
VLLM_NATIVE_SHAPES = VLLM_SHAPES

# These additions require IsoExec. Stock MRV2 refuses PCP for this non-MLA model.
VLLM_SHAPES += (
    ("combo", Parallel(pcp=2, ep=2), ("EP2 = PCP2 at TP1.",)),
    ("combo", Parallel(pcp=4, ep=4), ("EP4 = PCP4 at TP1.",)),
    ("combo", Parallel(pcp=2, dcp=2, ep=2),
     ("EP2 = PCP2 at TP1; DCP2 spans PCP ranks.",)),
    ("combo", Parallel(tp=2, pcp=2, dcp=2, ep=4),
     ("EP4 = TP2 x PCP2; DCP2 spans PCP ranks.",)),
    ("combo", Parallel(pcp=4, dcp=4),
     ("TP1; DCP4 spans PCP4 ranks with EP disabled.",)),
    ("combo", Parallel(pcp=4, dcp=4, ep=4),
     ("EP4 = PCP4 at TP1; DCP4 spans PCP ranks.",)),
)


def _vllm_requires(mode: str, p: Parallel) -> tuple[str, ...]:
    req: list[str] = []
    if mode == "native":
        req.append("native_full_rows_vllm")
        if p.pcp > 1 or p.dcp > 1:
            req.append("vllm_native_cp")
        if p.pcp > 1:
            req.append("vllm_native_pcp_non_mla")  # never implemented: stock vLLM refuses it
        if p.sp:
            req.append("vllm_native_sp_compile")  # never implemented: mode 0 runs no Inductor pass
        return tuple(req)
    if p.ep > 1:
        req.append("vllm_ep")
    if p.pcp > 1 or p.dcp > 1 or p.sp:
        req.append("vllm_runner_v2")
    if p.pcp > 1:
        req.append("vllm_pcp")
    if p.dcp > 1:
        req.append("vllm_dcp")
    if p.sp:
        req.append("vllm_engine_sp")
    return tuple(req)


# Native pairing (user decision 2026-11-13): Native Megatron runs the same parallel layout as each
# Native vLLM shape stock vLLM accepts and scores only that shape's output. Megatron has no PCP or
# DCP (DCP shards only the decode KV cache), and it runs SP whenever TP>1.
def megatron_mirror(p: Parallel) -> Parallel:
    return Parallel(tp=p.tp, sp=p.tp > 1, ep=p.ep)


def native_vllm_sources(p: Parallel) -> tuple["Case", ...]:
    """Runnable Native vLLM cases whose Megatron mirror is ``p``, in vLLM shape order."""
    return tuple(c for c in build_vllm_native() if not c.missing() and megatron_mirror(c.parallel) == p)


def build_vllm_native() -> tuple["Case", ...]:
    return tuple(Case("inference", "vllm", "native", group, p, inference_world(p),
                      _vllm_requires("native", p), notes) for group, p, notes in VLLM_NATIVE_SHAPES)


def native_megatron_shapes() -> tuple[tuple[str, Parallel, tuple[str, ...]], ...]:
    shapes: dict[Parallel, tuple[str, tuple[str, ...]]] = {}
    for c in build_vllm_native():
        if c.missing():
            continue
        mirror = megatron_mirror(c.parallel)
        group, notes = shapes.get(mirror, (c.group, ()))
        shapes[mirror] = (group, notes + (f"Scores Native {c.case_id}.",))
    return tuple((group, mirror, notes) for mirror, (group, notes) in shapes.items())


def _megatron_requires(mode: str, p: Parallel) -> tuple[str, ...]:
    req: list[str] = []
    if mode == "native":
        req.append("megatron_native_scoring")
    elif p.cp > 1:
        req.append("megatron_cp")
        if p.ep > 1:
            req.append("megatron_cp_ep")
    if p.sp:
        req.append("megatron_sp_padding")
    return tuple(req)


def build_cases() -> tuple[Case, ...]:
    cases: list[Case] = []
    for mode in ("enabled", "native"):
        vllm = VLLM_SHAPES if mode == "enabled" else VLLM_NATIVE_SHAPES
        for group, p, notes in vllm:
            cases.append(Case("inference", "vllm", mode, group, p, inference_world(p),
                              _vllm_requires(mode, p), notes))
        megatron = MEGATRON_SHAPES if mode == "enabled" else native_megatron_shapes()
        for group, p, notes in megatron:
            cases.append(Case("scoring", "megatron", mode, group, p, megatron_world(p),
                              _megatron_requires(mode, p), notes))
    return tuple(cases)


RUNTIME_ORDER = {"vllm": 0, "megatron": 1}
MODE_ORDER = {"enabled": 0, "native": 1}
PHASE_ORDER = {"inference": 0, "scoring": 1}


def ordered(cases: tuple[Case, ...]) -> list[Case]:
    """Enabled block before Native; inside a mode, inference before scoring (scoring consumes
    inference tokens); inside a phase 1 -> 2 -> 4 -> 8 GPUs (user decision 2026-11-13), then a
    fixed runtime order. The single-GPU baseline therefore comes first in each phase."""
    # Declaration order inside each tier, so earlier layouts run before later additions.
    position = {(c.runtime, c.mode, c.parallel): i for i, c in enumerate(cases)}
    return sorted(cases, key=lambda c: (MODE_ORDER[c.mode], PHASE_ORDER[c.phase], c.gpus,
                                        RUNTIME_ORDER[c.runtime], position[(c.runtime, c.mode, c.parallel)]))


def validate(cases: tuple[Case, ...]) -> None:
    ids = [c.case_id for c in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate case ids: {duplicates}")
    for c in cases:
        if not 1 <= c.gpus <= MAX_GPUS:
            raise ValueError(f"{c.case_id}: {c.gpus} GPUs outside 1..{MAX_GPUS}")
        if c.gpus > GPUS_PER_NODE and c.gpus % GPUS_PER_NODE:
            raise ValueError(f"{c.case_id}: multi-node case must use whole nodes")
        unknown = set(c.requires) - set(REQUIREMENTS)
        if unknown:
            raise ValueError(f"{c.case_id}: unknown requirements {sorted(unknown)}")
        p = c.parallel
        expected_gpus = megatron_world(p) if c.runtime == "megatron" else inference_world(p)
        if c.gpus != expected_gpus:
            raise ValueError(f"{c.case_id}: world size requires {expected_gpus} GPUs, got {c.gpus}")
        if p.sp and p.tp == 1:
            raise ValueError(f"{c.case_id}: SP requires TP>1")
        if c.runtime == "megatron" and p.tp > 1 and not p.sp:
            raise ValueError(f"{c.case_id}: Megatron runs SP whenever TP>1")
        if c.runtime == "megatron" and (p.pcp > 1 or p.dcp > 1 or p.dp > 1):
            raise ValueError(f"{c.case_id}: Megatron derives DP and has no PCP/DCP")
        if c.runtime != "megatron" and p.cp > 1:
            raise ValueError(f"{c.case_id}: inference uses pcp/dcp, not cp")
        if c.runtime == "vllm" and p.ep > 1 and p.ep != p.tp * p.dp * p.pcp:
            raise ValueError(f"{c.case_id}: vLLM EP is derived as tp*dp*pcp")
        if c.runtime == "vllm" and p.sp and p.pp > 1:
            # isoexec/runtimes/vllm/sequence_parallel.py refuses PP>1.
            raise ValueError(f"{c.case_id}: IsoExec engine SP requires PP=1")
        if c.runtime == "vllm":
            # vLLM v0.33.0 vllm/config/parallel.py: DCP adds no GPUs.
            if p.pcp == 1 and p.tp % p.dcp:
                raise ValueError(f"{c.case_id}: DCP must divide TP when PCP=1")
            if p.pcp > 1 and p.dcp not in (1, p.pcp, p.tp * p.pcp):
                raise ValueError(f"{c.case_id}: with PCP>1, DCP must be 1, PCP, or TP*PCP")
            # IsoExec ordered CP (isoexec/runtimes/vllm/context_parallel.py) is stricter.
            if c.mode == "enabled" and p.pcp > 1 and p.dcp not in (1, p.pcp):
                raise ValueError(f"{c.case_id}: IsoExec ordered PCP+DCP requires DCP=PCP or DCP=1")
            # context_parallel.install_admission bypasses the stock GQA DCP check only for
            # IsoExec architectures with PCP=DCP>1. Native keeps the stock check.
            pcp_dcp = c.mode == "enabled" and p.pcp > 1 and p.dcp == p.pcp
            if p.dcp > 1 and not pcp_dcp and (
                p.tp <= NUM_KV_HEADS or p.dcp > p.tp // NUM_KV_HEADS
                or (NUM_ATTENTION_HEADS // NUM_KV_HEADS) % p.dcp
            ):
                raise ValueError(f"{c.case_id}: GQA DCP needs TP > KV heads and DCP <= TP / KV heads")


CASES = build_cases()
validate(CASES)


def by_id(case_id: str) -> Case:
    for c in CASES:
        if c.case_id == case_id:
            return c
    raise KeyError(case_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--phase", choices=sorted(PHASE_ORDER))
    parser.add_argument("--mode", choices=sorted(MODE_ORDER))
    parser.add_argument("--runnable-only", action="store_true")
    parser.add_argument("--all-runtimes", action="store_true", help="include runtimes outside ACTIVE_RUNTIMES")
    args = parser.parse_args(argv)
    rows = [c for c in ordered(CASES) if (args.phase is None or c.phase == args.phase)
            and (args.mode is None or c.mode == args.mode)
            and (not args.runnable_only or c.runnable()) and (args.all_runtimes or c.active)]
    if args.json:
        json.dump([{**asdict(c), "case_id": c.case_id, "nodes": c.nodes, "active": c.active,
                    "missing": list(c.missing()),
                    "unverified": list(c.unverified())}
                   for c in rows], sys.stdout, indent=2)
        print()
        return 0
    for i, c in enumerate(rows, 1):
        status = ("blocked: " + ",".join(c.missing()) if not c.runnable()
                  else "ready" + (" (evaluates: " + ",".join(c.unverified()) + ")" if c.unverified() else ""))
        print(f"{i:3d}  {c.phase:9s} {c.gpus}gpu/{c.nodes}n  {c.case_id:36s} {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
