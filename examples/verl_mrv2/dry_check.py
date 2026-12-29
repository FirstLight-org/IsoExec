"""Compose verl's config with the launcher's overrides, expand isoexec.enable and run every IsoExec validator.

No Ray, no GPU. Hydra's ``--cfg job`` prints a config without running ``main``, so it would skip the
expansion and validation; this checker runs them. It mirrors verl's own driver order (expand, then
validate) and the engine budgets verl's worker copies in before building the engine.

Usage: python examples/verl_mrv2/dry_check.py <hydra overrides...>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(overrides: list[str]) -> None:
    import hydra
    import verl
    from isoexec.integrations.verl._compat import verl_module

    omega_conf_to_dataclass = verl_module("config").omega_conf_to_dataclass

    from isoexec.integrations.verl import config as isoexec_config
    from isoexec.integrations.verl.engine import capture_bound, validate_engine_config
    from isoexec.integrations.verl.full_distribution import FULL_ROWS_ENV, full_rows_enabled
    from isoexec.integrations.verl.model import resolve_model
    from isoexec.integrations.verl.rollout import expected_workers, validate_rollout_config
    from isoexec.integrations.verl.trainer import validate_trainer_config
    from omegaconf import OmegaConf

    with hydra.initialize_config_dir(config_dir=str(Path(verl.__file__).parent / "trainer/config"), version_base=None):
        config = hydra.compose(config_name="ppo_trainer", overrides=overrides)
    if not config.isoexec.enable:
        raise SystemExit("dry check requires isoexec.enable=true")
    isoexec_config.apply(config)
    model = resolve_model(config.actor_rollout_ref.model.path)
    rows = OmegaConf.select(config, f"ray_kwargs.ray_init.runtime_env.env_vars.{FULL_ROWS_ENV}")
    validate_trainer_config(config)
    if config.trainer.v1.trainer_mode == isoexec_config.QUALIFICATION_MODE:
        from isoexec.integrations.verl.qualification import validate_qualification

        validate_qualification(config)
        if rows != "1":
            raise SystemExit(f"the qualification requires {FULL_ROWS_ENV}=1 for every Ray worker")
    rollout = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
    validate_rollout_config(rollout)
    engine = omega_conf_to_dataclass(config.actor_rollout_ref.actor).engine
    engine.max_token_len_per_gpu = config.actor_rollout_ref.actor.ppo_max_token_len_per_gpu
    engine.infer_max_token_len_per_gpu = config.actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu
    engine.use_dynamic_bsz = config.actor_rollout_ref.actor.use_dynamic_bsz
    validate_engine_config(engine, config.actor_rollout_ref.model)
    world = config.trainer.n_gpus_per_node * config.trainer.nnodes
    per_replica = expected_workers(rollout)
    if world % per_replica:
        raise SystemExit(f"rollout replica size {per_replica} does not divide the trainer world {world}")
    # verl pads the overall batch, but each actor mini-batch must split evenly across DP workers.
    model_parallel = (engine.tensor_model_parallel_size * engine.pipeline_model_parallel_size
                      * engine.context_parallel_size)
    actor_dp, remainder = divmod(world, model_parallel)
    if remainder or not actor_dp:
        raise SystemExit(f"actor TP * PP * CP ({model_parallel}) must divide the trainer world ({world})")
    mini = config.actor_rollout_ref.actor.ppo_mini_batch_size
    if (mini * rollout.n) % actor_dp:
        raise SystemExit(f"verl requires ppo_mini_batch_size * rollout.n ({mini} * {rollout.n}) "
                         f"to be divisible by actor DP ({actor_dp})")
    print(json.dumps({"dry_check": "PASS", "trainer_mode": config.trainer.v1.trainer_mode,
                      "model_package": model["source"]["package"],
                      "train_batch_size": config.data.train_batch_size,
                      "ppo_mini_batch_size": mini, "actor_dp": actor_dp,
                      "use_v1": config.trainer.use_v1, "rollout_workers_per_replica": per_replica,
                      "replicas": world // per_replica, "capture_bound": capture_bound(engine),
                      "total_training_steps": config.trainer.total_training_steps, "total_epochs": config.trainer.total_epochs,
                      "full_rows": full_rows_enabled() if rows is None else rows == "1",
                      "rollout_tp": rollout.tensor_model_parallel_size,
                      "rollout_pp": rollout.pipeline_model_parallel_size,
                      "logprobs_mode": rollout.logprobs_mode, "calculate_log_probs": rollout.calculate_log_probs,
                      "custom_server": [rollout.agent.custom_async_server.path, rollout.agent.custom_async_server.name]},
                     sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
