"""Exercise the actual pinned recipe advantage and objective with an independent scalar oracle."""

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch


def check_objective(width, seed):
    from skyrl.backends.skyrl_train.utils import ppo_utils
    from skyrl.train.config.config import AlgorithmConfig

    cfg = AlgorithmConfig()
    cfg.loss_reduction = "sequence_mean"
    cfg.use_kl_loss = False
    assert (
        cfg.policy_loss_type == "dppo"
        and cfg.dppo.dppo_type == "binary_tv"
        and not cfg.grpo_norm_by_std
        and not cfg.use_entropy_loss
    )
    # Interleave prompt IDs, unequal answer lengths, a singleton and a padding-only answer.
    ids = np.array([2, 7, 2, 7, 11, 7, 19, 19, 19])
    rng = random.Random(seed)
    lengths = [rng.randrange(width // 3, width + 1) for _ in ids]
    lengths[-1] = 0
    n = len(ids)
    scores = [0, 1, 1, 0, 1, 0, 0.5, 0.5, 0]
    mask = (torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]).float()
    rew = torch.zeros(n, width)
    for i, L in enumerate(lengths):
        if L:
            rew[i, L - 1] = scores[i]
    actual_adv, actual_returns = ppo_utils.compute_grpo_outcome_advantage(
        rew, mask, ids, grpo_norm_by_std=cfg.grpo_norm_by_std
    )
    adv = ppo_utils.apply_loss_reduction_to_advantages_minibatch(actual_adv, mask, cfg.loss_reduction, 3, width)
    gen = torch.Generator().manual_seed(seed)
    current = (torch.rand((n, width), generator=gen) * 0.94 + 0.02).log().requires_grad_()
    behavior = (torch.rand((n, width), generator=gen) * 0.94 + 0.02).log()
    old = torch.full_like(current, math.log(0.1))
    fn = ppo_utils.PolicyLossRegistry.get(cfg.policy_loss_type)
    loss, metrics = fn(current, old, adv, cfg, loss_mask=mask, rollout_logprobs=behavior)
    (actual_dx,) = torch.autograd.grad(loss, current)
    # Reconstruct every contribution from scalar Bernoulli probabilities and unnormalized rewards.
    want_dx = torch.zeros_like(current, dtype=torch.float64)
    want_adv = torch.zeros_like(want_dx)
    want = 0.0
    dropped = 0
    retained = 0
    for i, uid in enumerate(ids):
        group = [scores[j] for j, q in enumerate(ids) if q == uid]
        centered = scores[i] - (sum(group) / len(group) if len(group) > 1 else 0.0)
        for j in range(lengths[i]):
            want_adv[i, j] = centered
            c = float(current[i, j].detach())
            b = float(behavior[i, j])
            diff = math.exp(c) - math.exp(b)
            keep = (
                centered == 0
                or (centered > 0 and diff <= cfg.dppo.delta_high)
                or (centered < 0 and -diff <= cfg.dppo.delta_low)
            )
            if not keep:
                dropped += 1
                continue
            retained += 1
            d = -math.exp(max(-20, min(20, c - b))) * centered / (n * max(1, lengths[i]))
            want += d
            if abs(c - b) < 20:
                want_dx[i, j] = d
    # Max absolute errors are over the complete objective and all action-coordinate gradients.
    err = [
        (actual_adv.double() - want_adv).abs().max().item(),
        (actual_returns.double() - want_adv).abs().max().item(),
        abs(float(loss.detach()) - want),
        (actual_dx.double() - want_dx).abs().max().item(),
        abs(metrics["clip_ratio"] - dropped / max(1, sum(lengths))),
    ]
    assert max(err) < 2e-6, (err, metrics, want)
    return {
        "rows": n,
        "tokens_per_row": width,
        "seed": seed,
        "lengths": lengths,
        "kept": retained,
        "dropped": dropped,
        "loss": float(loss.detach()),
        "max_abs": dict(zip(("adv", "returns", "loss", "action_logprob_vjp", "valid_clip_fraction"), err)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skyrl-source", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.skyrl_source.resolve()), str((args.skyrl_source / "skyrl-gym").resolve())]
    from skyrl.backends.skyrl_train.utils import off_policy_correction_utils, ppo_utils

    sources = {}
    for module in (ppo_utils, off_policy_correction_utils):
        source = Path(module.__file__).resolve()
        sources[str(source.relative_to(args.skyrl_source.resolve()))] = hashlib.sha256(source.read_bytes()).hexdigest()
    result = {
        "skyrl_sources_sha256": sources,
        "provider": "pinned SkyRL CPU",
        "cases": [check_objective(width, seed) for width, seed in ((37, 7141), (95, 827), (271, 11887))],
    }
    data = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(data)
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
