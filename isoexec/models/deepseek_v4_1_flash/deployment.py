"""Multi-node deployments of the DeepSeek-V4.1-Flash low-bit GSM8K comparison (``deploy/*.json``), in GLM-5.3's file
form: each side's placement, the program both sides run, and the run switches. The launcher
(``examples/skyrl/run_v41_flash.sh``), the trainer EP preflight and the capacity estimate read them.

    {"name", "nodes", "gpus_per_node",
     "engine": {"count", "per_node", "tp", "ep", "dp"},
     "trainer": {"tp", "ep", "dp", "etp", "sequence_parallel", "mlp_chunks_for_training", "recompute",
                 "remove_microbatch_padding"},
     "shared": {"recipe", "ced_prefill"}, switches, "workload" (optional)}

* ``engine`` / ``trainer``: the placement of each side. Engines fill every GPU (colocated with the trainer), each at
  TP = EP over its own ranks. The trainer runs ETP1 with EP over every GPU and TP in ``TRAINER_TP`` inside one node
  (DP = GPUs / TP; Megatron's grid: the EP group is whole TP groups), the GLM-5.3 pair's layout; both arms run it.
  ``trainer.sequence_parallel`` (TP > 1 only) is Megatron's sequence parallelism, in every arm (native megatron-core's
  MoE layer needs it at TP > 1; the IsoExec trainer's rows are bitwise those of its TP program without it).
  ``trainer.mlp_chunks_for_training`` (optional; when declared, every arm runs it) is megatron-core's MLP chunk count;
  IsoExec's components run their MLP and experts over exactly that many row pieces (``runtimes/megatron/_binding``).
  ``trainer.recompute`` (optional, only ``false``) runs every arm without activation recomputation
  (``trainer.gradient_checkpointing=false``); undeclared, each arm keeps its own (IsoExec full, native none).
  ``trainer.remove_microbatch_padding`` (optional, only ``true``) packs every arm's microbatches (THD; IsoExec refuses
  padded ones, native needs SkyRL's packed V4.1 attention, ``NATIVE_THD_SKYRL``); undeclared, native pads.
* ``shared``: the program (``config.program_identity`` of the recipe and the CED prefill program). Every declaration
  of the comparison holds the same one; ``program_digest`` hashes it.
* switches: the engine's scheduler bounds and graphs, and the trainer's rows per launch (``trainer_max_tokens``),
  the one source of two numbers that must agree: ``isoexec.trainer_capture_max_tokens`` (the launcher passes it) and
  the sweep's ``--trainer-max-tokens`` (``sweep_args``). SkyRL's token budget (``trainer.max_tokens_per_microbatch``,
  the recipe's 1,536) caps a microbatch's real tokens; SkyRL pads each packed sequence to a multiple of TP, so the
  rows per launch reach the budget plus (TP - 1) per packed sequence, and the declaration must cover that and the
  longest sequence (the launcher's inputs check, ``v41_flash_run_record.packed_row_problems``). At TP1 the bound is
  the budget. The row bounds are the prebuilt store's (``prebuilt_sweep.bounds``).
* ``workload`` (optional): a labelled deviation from the recipe's GSM8K workload (``RECIPE_WORKLOAD``),
  ``{"label", "reason", "max_generate_length", "max_tokens_per_microbatch"}``, run identically by every arm; the
  launcher reads both numbers from ``workload(dep)``, and the report and the cross-arm diff name the deviation with
  its reason.

    python -m isoexec.models.deepseek_v4_1_flash.deployment check DEPLOYMENT [--config CKPT/config.json]
    python -m isoexec.models.deepseek_v4_1_flash.deployment overrides DEPLOYMENT     SkyRL key=value, one per line
    python -m isoexec.models.deepseek_v4_1_flash.deployment sweep-args DEPLOYMENT    prebuilt_sweep's placement args
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, fields
from pathlib import Path

DEPLOY = Path(__file__).parent / "deploy"
DEFAULT = DEPLOY / "node3x8_gsm8k_lowbit.json"
#: The trainer TP degrees this comparison runs (inside one node; the GLM-5.3 pair's TP4, and TP2 / TP1).
TRAINER_TP = (1, 2, 4)
#: the torch extensions the V4.1 engine and trainer load (docs/v41-lowbit-prebuilt-kernels.md); the store must hold
#: every one of them, built with the cluster's toolkit
PREBUILT_LABELS = ("deep_gemm_C", "deepgemm_mega_ep_io", "deepseek_v41_rows", "detreduce_sm100", "digest_sm100",
                   "dsa_attn", "dsa_bwd", "dsa_dualrail", "dsa_indexer", "dsa_mqa", "dsa_prims", "dsa_topk",
                   "engram_sm100", "fused_sm100", "logprobs_sm100", "logprobs_sm100_sampler", "mhc_sm100", "mm_sm100",
                   "mmgen_sm100", "moe_sm100", "norms_sm100", "router_sm100")


class DeploymentError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class EnginePlacement:
    count: int
    per_node: int
    tp: int
    ep: int
    dp: int = 1


@dataclass(frozen=True)
class TrainerPlacement:
    tp: int
    ep: int
    dp: int
    etp: int = 1
    sequence_parallel: bool = False
    mlp_chunks_for_training: int | None = None
    recompute: bool | None = None
    remove_microbatch_padding: bool | None = None


#: the recipe's GSM8K workload (the GLM-5.3 pair's): response length limit and SkyRL's token budget per microbatch
RECIPE_WORKLOAD = {"max_generate_length": 1024, "max_tokens_per_microbatch": 1536}
#: the SkyRL commit that runs native V4.1 attention on packed (THD) microbatches
NATIVE_THD_SKYRL = "09340ef9"


@dataclass(frozen=True)
class Workload:
    label: str
    reason: str
    max_generate_length: int
    max_tokens_per_microbatch: int


@dataclass(frozen=True)
class Deployment:
    name: str
    nodes: int
    gpus_per_node: int
    engine: EnginePlacement
    trainer: TrainerPlacement
    recipe: str
    ced_prefill: str
    prefix_caching: bool
    chunked_prefill: bool
    cudagraph_mode: str
    max_cudagraph_capture_size: int
    max_model_len: int
    max_num_batched_tokens: int
    max_num_seqs: int
    trainer_max_tokens: int
    workload: Workload | None = None

    @property
    def ranks(self) -> int:
        return self.nodes * self.gpus_per_node

    def shared(self) -> dict:
        return {"recipe": self.recipe, "ced_prefill": self.ced_prefill}


SHARED_FIELDS = ("recipe", "ced_prefill")


def _side(cls, raw, side):
    names = {f.name for f in fields(cls)}
    if not isinstance(raw, dict) or set(raw) - names:
        raise DeploymentError("DEPLOYMENT_FORMAT", f"{side}: keys {sorted(raw) if isinstance(raw, dict) else raw!r}, "
                                                   f"known {sorted(names)}")
    try:
        return cls(**raw)
    except TypeError as exc:
        raise DeploymentError("DEPLOYMENT_FORMAT", f"{side}: {exc}") from None


def parse(raw: dict) -> Deployment:
    raw = dict(raw)
    engine = _side(EnginePlacement, raw.pop("engine", None), "engine")
    trainer = _side(TrainerPlacement, raw.pop("trainer", None), "trainer")
    shared = raw.pop("shared", None)
    if not isinstance(shared, dict) or set(shared) != set(SHARED_FIELDS):
        raise DeploymentError("DEPLOYMENT_FORMAT", f"shared: {shared!r}, expected exactly {SHARED_FIELDS}")
    workload = raw.pop("workload", None)
    if workload is not None:
        workload = _side(Workload, workload, "workload")
    rest = {f.name for f in fields(Deployment)} - {"engine", "trainer", "workload", *SHARED_FIELDS}
    if set(raw) != rest:
        raise DeploymentError("DEPLOYMENT_FORMAT", f"unknown {sorted(set(raw) - rest)}, "
                                                   f"missing {sorted(rest - set(raw))}")
    return Deployment(engine=engine, trainer=trainer, workload=workload, **shared, **raw)


def load(path) -> Deployment:
    return parse(json.loads(Path(path).read_text()))


def _placement(side: str, tp: int, ep: int, sp: bool = False):
    from isoexec.schema import Axis, Placement

    one = Axis(1, 0, None)
    return Placement(tp=Axis(tp, 0, None), ep=Axis(ep, 0, None), dp=one, pp=one, etp=one, cp=one, side=side, leaves=8,
                     sp=sp)


def admit(dep: Deployment, config: dict | None = None) -> None:
    """Refuse, by name, a declaration this comparison does not run. With ``config`` (the checkpoint's config.json),
    also the model's own admission of both placements and the checkpoint's recipe declaration."""
    from .config import CED_PREFILL_MODES, RECIPES

    e, t = dep.engine, dep.trainer
    if dep.recipe not in RECIPES or dep.ced_prefill not in CED_PREFILL_MODES:
        raise DeploymentError("DEPLOYMENT_PROGRAM", f"recipe {dep.recipe!r} / ced_prefill {dep.ced_prefill!r}; one of "
                                                    f"{RECIPES} / {CED_PREFILL_MODES}")
    if e.dp != 1 or e.ep != e.tp or e.per_node * e.tp != dep.gpus_per_node or e.count != dep.nodes * e.per_node:
        raise DeploymentError("DEPLOYMENT_ENGINE", f"engines at TP = EP within a node, filling every GPU: {e} on "
                                                   f"{dep.nodes} x {dep.gpus_per_node}")
    if (t.tp not in TRAINER_TP or dep.gpus_per_node % t.tp or t.etp != 1 or t.ep != dep.ranks
            or t.dp * t.tp != dep.ranks):
        raise DeploymentError("DEPLOYMENT_TRAINER", f"the trainer runs TP in {TRAINER_TP} inside a node, ETP1, EP = "
                                                    f"every GPU and DP = GPUs / TP: {t} on {dep.ranks} GPUs")
    if type(t.sequence_parallel) is not bool or (t.sequence_parallel and t.tp == 1):
        raise DeploymentError("DEPLOYMENT_TRAINER", f"trainer sequence_parallel is a bool, and true only at TP > 1: "
                                                    f"{t.sequence_parallel!r} at TP {t.tp}")
    chunks = t.mlp_chunks_for_training
    if chunks is not None and (type(chunks) is not int or chunks < 1):
        raise DeploymentError("DEPLOYMENT_TRAINER", f"trainer mlp_chunks_for_training is a positive int: {chunks!r}")
    # Declared, every arm runs the same: no recomputation (the arms' recomputations differ: IsoExec's full uniform,
    # megatron-core's selective on V4.1's mHC layers), packed microbatches (IsoExec refuses padded ones).
    if t.recompute is not None and t.recompute is not False:
        raise DeploymentError("DEPLOYMENT_TRAINER", f"trainer recompute, when declared, is false: {t.recompute!r}")
    if t.remove_microbatch_padding is not None and t.remove_microbatch_padding is not True:
        raise DeploymentError("DEPLOYMENT_TRAINER", f"trainer remove_microbatch_padding, when declared, is true: "
                                                    f"{t.remove_microbatch_padding!r}")
    w = dep.workload
    if w is not None and (not all(type(x) is str and x.strip() for x in (w.label, w.reason))
                          or not all(type(n) is int and n > 0
                                     for n in (w.max_generate_length, w.max_tokens_per_microbatch))):
        raise DeploymentError("DEPLOYMENT_WORKLOAD", f"workload: a label, a reason and positive token counts: {w}")
    if dep.cudagraph_mode != "FULL_AND_PIECEWISE" or dep.max_cudagraph_capture_size > dep.max_num_seqs:
        raise DeploymentError("DEPLOYMENT_GRAPHS", f"{dep.cudagraph_mode}, capture to {dep.max_cudagraph_capture_size} "
                                                   f"of {dep.max_num_seqs} seats")
    if config is None:
        return
    from isoexec.ops.attention.deepseek_v41_cache_sm100.ops import lowbit_supported

    from . import admission
    from .config import LOWBIT_RECIPE, recipe_of, text_geometry

    declared = recipe_of(config)
    if declared != dep.recipe:
        raise DeploymentError("DEPLOYMENT_RECIPE", f"the checkpoint declares {declared} (isoexec_recipe), the "
                                                   f"deployment {dep.recipe}")
    cfg = text_geometry(config)
    for side, tp, ep, sp in (("engine", e.tp, e.ep, False), ("trainer", t.tp, t.ep, t.sequence_parallel)):
        admission.admit(cfg, _placement(side, tp, ep, sp), f"{dep.name}.{side}", program=dep.ced_prefill)
        if dep.recipe == LOWBIT_RECIPE:
            lowbit_supported(cfg, tp)


def program_digest(dep: Deployment, config: dict) -> str:
    """SHA-256 of the canonical JSON (``isoexec.sync.identity``'s) of the program identity both sides of ``dep`` run:
    independent of the placement, so the 4x8 and 3x8 declarations name one program."""
    from isoexec.sync.identity import _plain

    from .config import program_identity, text_geometry

    identity = program_identity(text_geometry(config), dep.ced_prefill, dep.recipe)
    return hashlib.sha256(json.dumps(_plain(identity), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def skyrl_overrides(dep: Deployment) -> list[str]:
    """The SkyRL settings the declaration fixes (``examples/run_v41_gsm8k.py`` key=value overrides). The engines take
    EP through ``enable_expert_parallel`` over their TP ranks (``expert_parallel_size`` stays 1, as in
    ``run_v41_lowbit.sh``)."""
    e, t = dep.engine, dep.trainer
    mc, ie = "trainer.policy.megatron_config", "generator.inference_engine"
    kw = f"{ie}.engine_init_kwargs"
    flag = lambda value: "true" if value else "false"  # noqa: E731
    return [f"trainer.placement.policy_num_nodes={dep.nodes}",
            f"trainer.placement.policy_num_gpus_per_node={dep.gpus_per_node}",
            f"{mc}.tensor_model_parallel_size={t.tp}", f"{mc}.expert_model_parallel_size={t.ep}",
            f"{mc}.expert_tensor_parallel_size={t.etp}", f"{mc}.pipeline_model_parallel_size=1",
            f"{mc}.transformer_config_kwargs.sequence_parallel={flag(t.sequence_parallel)}",
            *([f"{mc}.transformer_config_kwargs.mlp_chunks_for_training={t.mlp_chunks_for_training}"]
              if t.mlp_chunks_for_training is not None else []),
            *(["trainer.gradient_checkpointing=false"] if t.recompute is False else []),
            *(["trainer.remove_microbatch_padding=true"] if t.remove_microbatch_padding else []),
            f"{ie}.num_engines={e.count}", f"{ie}.tensor_parallel_size={e.tp}", f"{ie}.pipeline_parallel_size=1",
            f"{ie}.expert_parallel_size=1", f"{ie}.max_num_batched_tokens={dep.max_num_batched_tokens}",
            f"{ie}.enable_prefix_caching={flag(dep.prefix_caching)}",
            f"{kw}.enable_expert_parallel={flag(e.ep > 1)}", f"{kw}.enable_chunked_prefill={flag(dep.chunked_prefill)}",
            f"{kw}.max_num_seqs={dep.max_num_seqs}", f"{kw}.max_model_len={dep.max_model_len}",
            f"{kw}.compilation_config.cudagraph_mode={dep.cudagraph_mode}",
            f"{kw}.compilation_config.max_cudagraph_capture_size={dep.max_cudagraph_capture_size}"]


def workload(dep: Deployment) -> dict:
    """The GSM8K workload every arm of ``dep`` runs: the recipe's, or the declaration's labelled deviation from it
    (``label``, ``reason``, ``deviations``: {setting: [recipe, declared]})."""
    w = dep.workload
    values = dict(RECIPE_WORKLOAD) if w is None else {k: getattr(w, k) for k in RECIPE_WORKLOAD}
    return dict(values, label=w.label if w else None, reason=w.reason if w else None,
                deviations={k: [RECIPE_WORKLOAD[k], v] for k, v in values.items() if v != RECIPE_WORKLOAD[k]})


def sweep_args(dep: Deployment) -> list[str]:
    """``prebuilt_sweep``'s recipe, placements and row bounds of both sides."""
    e, t = dep.engine, dep.trainer
    return ["--recipe", dep.recipe, "--engine", f"{e.tp}:{e.ep}", "--max-num-batched-tokens",
            str(dep.max_num_batched_tokens), "--max-num-seqs", str(dep.max_num_seqs), "--trainer", f"{t.tp}:{t.ep}",
            "--trainer-max-tokens", str(dep.trainer_max_tokens)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="deepseek_v4_1_flash.deployment", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("check", "overrides", "sweep-args"))
    ap.add_argument("deployment", type=Path, nargs="?", default=DEFAULT)
    ap.add_argument("--config", type=Path, help="check: the checkpoint's config.json (or its directory)")
    args = ap.parse_args(argv)
    try:
        dep = load(args.deployment)
        config = None
        if args.config is not None:
            path = args.config / "config.json" if args.config.is_dir() else args.config
            config = json.loads(path.read_text())
        admit(dep, config)
    except (DeploymentError, ValueError) as exc:
        print(f"{args.deployment}: {exc}", file=sys.stderr)
        return 1
    if args.command == "overrides":
        print("\n".join(skyrl_overrides(dep)))
    elif args.command == "sweep-args":
        print("\n".join(sweep_args(dep)))
    else:
        record = dict(name=dep.name, nodes=dep.nodes, gpus_per_node=dep.gpus_per_node, shared=dep.shared(),
                      engine=vars(dep.engine), trainer=vars(dep.trainer), workload=workload(dep))
        if config is not None:
            record["program_sha256"] = program_digest(dep, config)
        print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
