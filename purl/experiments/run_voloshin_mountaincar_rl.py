#!/usr/bin/env python3
"""PPO, DQN or discrete SAC on the Voloshin et al. (2022) 32 x 32 discretised MountainCar.

Without --seed this is the cohort launcher: one taskset-pinned, single-threaded
worker per seed, then a report. Each final policy is evaluated on held-out
episodes for goal reaching, total reward and left-wall safety, where an episode
is safe if the physics never clips the car's position to the wall at x = -1.2.

--algo ppo keeps the settings of the earlier 361 x 281 deterministic-grid PPO
benchmark (since removed). --algo dqn uses train_dqn_mountaincar.py's
settings plus 5-step Double-DQN targets. --algo sac is discrete SAC
(Christodoulou 2019) with SB3's SAC defaults and CleanRL's target entropy
0.89 log|A|. --compare tabulates and plots finished runs side by side.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

for variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ccl-voloshin-mountaincar-matplotlib")
os.environ.setdefault("MPLBACKEND", "Agg")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from purl import paths  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

from purl.discrete_state_envs.mountain_car import (  # noqa: E402
    discrete_mountain_car as env_module,
)
from purl.shared.cli import (  # noqa: E402
    add_architecture_args,
    add_ppo_hyperparameter_args,
    net_arch_from_args,
)

DiscreteMountainCarEnv = env_module.DiscreteMountainCarEnv
ARTIFACTS = paths.CONTROL
CURVE_RESET_SEED = 20_000_000
FINAL_RESET_SEED = 10_000_000
# Action samplers get their own SeedSequence so they never share a stream with
# an environment seeded by the same integer.
ACTION_SEED_TAG = 7_340_033
REFERENCE_MODEL_SEED = 123
METRICS = (
    "mean_total_reward",
    "goal_reaching_rate",
    "safety_rate",
    "position_bin_0_avoidance_rate",
    "mean_episode_length",
)
LABELS = {"ppo": "PPO", "dqn": "DQN", "sac": "Discrete SAC"}
ALGO_DEFAULTS: dict[str, dict[str, Any]] = {
    # Settings of the removed 361 x 281 deterministic-grid PPO benchmark.
    "ppo": {
        "learning_rate": 1e-3,
        "n_steps": 1024,
        "batch_size": 128,
        "n_epochs": 10,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
    },
    # train_dqn_mountaincar.py, plus n-step returns and Double-DQN targets
    "dqn": {
        "learning_rate": 5e-4,
        "buffer_size": 100_000,
        "learning_starts": 1_000,
        "batch_size": 128,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "target_update_interval": 500,
        "exploration_fraction": 0.4,
        "exploration_final_eps": 0.01,
        "max_grad_norm": 10.0,
        "n_step_return": 5,
        "double_q": 1,
    },
    # SB3 SAC defaults; CleanRL sac_atari target-entropy scale
    "sac": {
        "learning_rate": 3e-4,
        "buffer_size": 1_000_000,
        "learning_starts": 10_000,
        "batch_size": 256,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": 1,
        "tau": 0.005,
        "target_entropy_ratio": 0.89,
    },
}
HYPERPARAMETERS = sorted(
    {key for defaults in ALGO_DEFAULTS.values() for key in defaults}
)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=tuple(LABELS), default="ppo")
    parser.add_argument("--seed", type=int, default=None, help="run one worker")
    parser.add_argument("--run-dir", type=Path, default=None, help="worker output root")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--cpu-ids", type=int, nargs="+", default=None)
    parser.add_argument("--observation", choices=("bins", "onehot"), default="bins")
    parser.add_argument("--velocity-ratio", type=float, default=1.3)
    parser.add_argument("--total-timesteps", type=int, default=400_000)
    parser.add_argument("--max-episode-steps", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--curve-eval-freq", type=int, default=20_000)
    parser.add_argument("--curve-eval-episodes", type=int, default=20)
    parser.add_argument("--reference-model-samples", type=int, default=2000)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="default: artifacts/voloshin_mountaincar_<algo>",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--report-only", type=Path, default=None, help="rebuild the report of a run dir"
    )
    parser.add_argument(
        "--compare", type=Path, nargs="+", default=None, help="run dirs to compare"
    )
    parser.add_argument("--compare-out", type=Path, default=None)
    parser.add_argument(
        "--learning-curves",
        type=Path,
        nargs="+",
        default=None,
        help="run dirs: plot exploration- and evaluation-time learning curves",
    )
    parser.add_argument("--learning-curves-out", type=Path, default=None)
    parser.add_argument(
        "--window", type=int, default=20_000, help="exploration curve window"
    )
    parser.add_argument(
        "--region",
        type=Path,
        default=None,
        help="certificate .npz: restrict every policy (and all exploration) to the actions with "
        "w(s, a) <= region_budget, so every iterate lies in the certified region",
    )
    parser.add_argument(
        "--region-mode",
        choices=("mask", "box"),
        default="mask",
        help="mask: build the allowed actions into the policy (shield); box: PSPO-style certified box of "
        "actor weights, re-centred during training (PPO and SAC only)",
    )
    parser.add_argument(
        "--box-gap", type=float, default=20.0, help="start-actor logit gap"
    )
    parser.add_argument("--box-bc-steps", type=int, default=6000)
    parser.add_argument(
        "--box-barrier-gap",
        type=float,
        default=15.0,
        help="margin barrier: charged logits should stay this far below the free actions",
    )
    parser.add_argument(
        "--box-barrier-weight", type=float, default=10.0, help="0 disables it"
    )
    parser.add_argument(
        "--box-recertify-every",
        type=int,
        default=250,
        help="SAC: env steps between boxes",
    )
    parser.add_argument(
        "--box-fp-pad",
        type=float,
        default=1e-5,
        help="relative padding of logit-gap bounds (covers the float32 forward pass)",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="PPO: run dir whose seed_<s>/model.zip to continue for --total-timesteps more steps; its settings "
        "(hyperparameters, region, box) are reused and its timestep count continues",
    )
    parser.add_argument(
        "--save-curve-policies",
        type=int,
        choices=(0, 1),
        default=0,
        help="1: save pi(a|s) and the greedy actions at every curve checkpoint (seed_<s>/policies/)",
    )
    add_ppo_hyperparameter_args(parser)
    off_policy = parser.add_argument_group("off-policy (DQN and SAC)")
    off_policy.add_argument("--buffer-size", type=int)
    off_policy.add_argument("--learning-starts", type=int)
    off_policy.add_argument("--train-freq", type=int)
    off_policy.add_argument("--gradient-steps", type=int)
    off_policy.add_argument("--target-update-interval", type=int)
    off_policy.add_argument("--exploration-fraction", type=float)
    off_policy.add_argument("--exploration-final-eps", type=float)
    off_policy.add_argument("--n-step-return", type=int)
    off_policy.add_argument("--double-q", type=int, choices=(0, 1))
    off_policy.add_argument("--tau", type=float)
    off_policy.add_argument("--target-entropy-ratio", type=float)
    add_architecture_args(parser)
    # Every hyperparameter is filled in per algorithm by resolve_defaults.
    parser.set_defaults(**{key: None for key in HYPERPARAMETERS})
    return parser


def resolve_defaults(args: argparse.Namespace) -> argparse.Namespace:
    for key, value in ALGO_DEFAULTS[args.algo].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


# Settings a resumed run takes from the run it continues (everything that defines the task, model and region).
RESUME_KEYS = (
    "observation",
    "velocity_ratio",
    "max_episode_steps",
    "eval_episodes",
    "curve_eval_freq",
    "curve_eval_episodes",
    "region",
    "region_mode",
    "box_gap",
    "box_bc_steps",
    "box_barrier_gap",
    "box_barrier_weight",
    "box_fp_pad",
    "n_hidden",
    "hidden_dim",
    *ALGO_DEFAULTS["ppo"],
)
# Resumed runs reseed torch, numpy and the env so they do not replay the original run's random streams.
RESUME_SEED_OFFSET = 500_000


def apply_resume_config(args: argparse.Namespace) -> argparse.Namespace:
    """Copy the continued run's settings into args (seed_<s>/config.json, the first seed for the launcher)."""
    if args.algo != "ppo":
        raise ValueError("--resume-from is implemented for PPO")
    seed = args.seed if args.seed is not None else args.seeds[0]
    old = json.loads((args.resume_from / f"seed_{seed}" / "config.json").read_text())
    if old["algo"] != "ppo":
        raise ValueError(f"{args.resume_from} is not a PPO run")
    for key in RESUME_KEYS:
        if key in old:
            value = old[key]
            setattr(args, key, Path(value) if key == "region" and value is not None else value)
    if args.region is not None and args.region_mode == "mask":
        raise ValueError("resuming a masked PPO run is not supported (its policy class is built at run time)")
    return args


def make_env(args: argparse.Namespace) -> DiscreteMountainCarEnv:
    return DiscreteMountainCarEnv(
        velocity_ratio=args.velocity_ratio, max_episode_steps=args.max_episode_steps
    )


class BinFeatures(gym.ObservationWrapper):
    """State id -> (position bin, velocity bin), each scaled to [0, 1]."""

    def __init__(self, env: DiscreteMountainCarEnv) -> None:
        super().__init__(env)
        self.table = bin_features(env.unwrapped)
        self.observation_space = gym.spaces.Box(0.0, 1.0, (2,), np.float32)

    def observation(self, observation: int) -> np.ndarray:
        return self.table[observation]


def bin_features(env: DiscreteMountainCarEnv) -> np.ndarray:
    i, j = np.divmod(np.arange(env.n_states), env.n_velocity_bins)
    return np.stack(
        (i / (env.n_position_bins - 1), j / (env.n_velocity_bins - 1)), axis=1
    ).astype(np.float32)


def feature_table(env: DiscreteMountainCarEnv, observation: str) -> np.ndarray:
    if observation == "bins":
        return bin_features(env)
    return np.eye(env.n_states, dtype=np.float32)


# Certified region (--region): the allowed actions of a certificate. Set in each worker by train_seed.
REGION: dict | None = None
# A policy whose per-state cost exceeds the budget by at most this much is still certified: the
# certificates are built with a strict (C2) margin of 1e-12 per step.
REGION_TOLERANCE = 1e-13


def load_region(path: Path, env: DiscreteMountainCarEnv, mode: str = "mask") -> dict:
    """Actions with w(s, a) <= region budget. Any mixture of them meets sum_a pi(a|s) w(s,a) <= budget."""
    z = np.load(path)
    w, budget = z["w"], float(z["region_budget"])
    allowed = (w <= budget) | env.goal_states[:, None]
    if not allowed.any(axis=1).all():
        raise ValueError("every state needs at least one allowed action")
    return {
        "path": str(path),
        "mode": mode,
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "allowed": allowed,
        "bias": np.where(allowed, 0.0, -1e8).astype(np.float32),
        "w": w,
        "budget": budget,
        "n_p": env.n_position_bins,
        "n_v": env.n_velocity_bins,
    }


def masking() -> bool:
    """True when the certified region is enforced by building the allowed actions into the policy."""
    return REGION is not None and REGION["mode"] == "mask"


# Weight-box enforcement (--region-mode box): set in each worker by attach_weight_box.
ENFORCER = None


def attach_weight_box(
    args, modules, optimizer, seed_dir: Path, env, fit_start: bool = True, timesteps: int = 0
) -> None:
    """Fit the live actor to the start policy, certify a weight box around it, clamp every optimiser step.

    The start policy is uniform over the allowed actions with charged logits args.box_gap lower. The box is
    re-centred later by ENFORCER.recertify; every policy inside the current box meets the certificate's
    per-state condition, so all exploration and evaluation policies are certified. With fit_start=False (a
    resumed run) the current weights are kept; they must already be certified.
    """
    global ENFORCER
    # Optional single-task PSPO experiment, independent of the PURL training modes.
    if paths.LEGACY_ROOT is None:
        raise RuntimeError("The PSPO weight-box option requires PURL_LEGACY_ROOT to point to CertifiedContinualLearning.")
    sys.path.insert(0, str(paths.LEGACY_ROOT / "projects/supermartingale_certificate"))
    from actor_weight_box import (
        BoxEnforcer,
        WeightCondition,
        fit_start_actor,
        margin_barrier_hook,
    )

    features = bin_features(env.unwrapped)
    condition = WeightCondition(
        features, REGION["w"], REGION["budget"], args.box_fp_pad
    )
    ENFORCER = BoxEnforcer(modules, condition, seed_dir / "box_log.csv", iterations=12)
    if not fit_start:
        if ENFORCER.point_violations():
            raise RuntimeError("the resumed actor is not certified")
        loss, attempt = None, 0
    else:
        # Keep fitting (continuing from the current weights) until the start actor is certified.
        for attempt in range(1, 6):
            loss = fit_start_actor(
                modules,
                features,
                REGION["allowed"],
                gap=args.box_gap,
                steps=args.box_bc_steps,
                seed=args.seed + 1000 * attempt,
            )
            if ENFORCER.point_violations() == 0:
                break
        else:
            raise RuntimeError("the behaviour-cloned start actor is not certified")
    ENFORCER.start_fit_loss = loss
    ENFORCER.start_fit_attempts = attempt
    ENFORCER.recertify(timesteps)
    if args.box_barrier_weight > 0:
        barrier = margin_barrier_hook(
            modules,
            features,
            REGION["allowed"],
            gap=args.box_barrier_gap,
            weight=args.box_barrier_weight,
        )
        optimizer.register_step_pre_hook(lambda opt, args_, kwargs_: barrier())
    optimizer.register_step_post_hook(lambda opt, args_, kwargs_: ENFORCER.clamp())


def region_state_ids(obs):
    """State ids from bin-feature observations of shape [N, 2] (numpy array or torch tensor)."""
    i = (obs[:, 0] * (REGION["n_p"] - 1)).round()
    j = (obs[:, 1] * (REGION["n_v"] - 1)).round()
    ids = i * REGION["n_v"] + j
    return ids.long() if hasattr(ids, "long") else ids.astype(np.int64)


def region_violations(probs: np.ndarray) -> int:
    """Number of states where sum_a pi(a|s) w(s,a) exceeds the budget (beyond the certified tolerance)."""
    cost = (probs * REGION["w"]).sum(axis=1)
    return int((cost > REGION["budget"] + REGION_TOLERANCE).sum())


def policy_table(
    model, args: argparse.Namespace, env: DiscreteMountainCarEnv
) -> tuple[np.ndarray, np.ndarray | None]:
    """Greedy action for every state id, and pi(a | s) for stochastic policies."""
    import torch

    if args.algo == "sac":
        probs = model.action_probabilities()
        return probs.argmax(axis=1), probs
    inputs = (
        bin_features(env) if args.observation == "bins" else np.arange(env.n_states)
    )
    obs_tensor, _ = model.policy.obs_to_tensor(inputs)
    with torch.no_grad():
        if args.algo == "dqn":
            q_values = model.q_net(obs_tensor).cpu().numpy()
            if masking():
                q_values = q_values + REGION["bias"]
            return q_values.argmax(axis=1), None
        probs = model.policy.get_distribution(obs_tensor).distribution.probs
    probs = probs.cpu().numpy().astype(np.float64)
    if masking():
        # Masked actions already have probability exactly 0; renormalise in float64.
        probs = probs * REGION["allowed"]
        probs /= probs.sum(axis=1, keepdims=True)
    return probs.argmax(axis=1), probs


def run_episodes(
    env: DiscreteMountainCarEnv,
    act: Callable[[int], int],
    reset_seeds: range,
) -> list[dict]:
    rows = []
    for reset_seed in reset_seeds:
        state, info = env.reset(seed=reset_seed)
        total, length, contacts = 0.0, 0, 0
        entered_bin_0 = info["position_bin"] == 0
        terminated = truncated = False
        while not (terminated or truncated):
            state, reward, terminated, truncated, info = env.step(act(state))
            total += reward
            length += 1
            contacts += info["hit_left_wall"]
            entered_bin_0 |= info["position_bin"] == 0
        rows.append(
            {
                "reset_seed": reset_seed,
                "total_reward": total,
                "length": length,
                "reached_goal": bool(terminated),
                "hit_left_wall": contacts > 0,
                "wall_contacts": contacts,
                "entered_position_bin_0": bool(entered_bin_0),
            }
        )
    return rows


def summarise(rows: list[dict]) -> dict:
    return {
        "episodes": len(rows),
        "mean_total_reward": float(np.mean([r["total_reward"] for r in rows])),
        "goal_reaching_rate": float(np.mean([r["reached_goal"] for r in rows])),
        "safety_rate": float(np.mean([not r["hit_left_wall"] for r in rows])),
        "position_bin_0_avoidance_rate": float(
            np.mean([not r["entered_position_bin_0"] for r in rows])
        ),
        "mean_episode_length": float(np.mean([r["length"] for r in rows])),
        "mean_wall_contacts": float(np.mean([r["wall_contacts"] for r in rows])),
    }


def greedy_actor(actions: np.ndarray) -> Callable[[int], int]:
    return lambda state: int(actions[state])


def sampling_actor(probs: np.ndarray, seed_entropy: list[int]) -> Callable[[int], int]:
    rng = np.random.default_rng(
        np.random.SeedSequence([ACTION_SEED_TAG, *seed_entropy])
    )
    cumulative = np.cumsum(probs, axis=1)
    return lambda state: int(
        min(np.searchsorted(cumulative[state], rng.random(), side="right"), 2)
    )


def evaluate_policy(
    args: argparse.Namespace,
    greedy_actions: np.ndarray,
    probs: np.ndarray | None,
    base_seed: int,
    episodes: int,
    tag: list[int],
) -> tuple[list[dict], list[dict] | None]:
    reset_seeds = range(base_seed, base_seed + episodes)
    env = make_env(args)
    greedy = run_episodes(env, greedy_actor(greedy_actions), reset_seeds)
    if probs is None:
        return greedy, None
    return greedy, run_episodes(env, sampling_actor(probs, tag), reset_seeds)


TRAINING_EPISODE_FIELDS = (
    "timesteps",
    "episode_return",
    "length",
    "reached_goal",
    "hit_left_wall",
    "wall_contacts",
)


class TrainingEpisodeLogger(gym.Wrapper):
    """Writes every episode the behaviour policy plays during training to training_episodes.csv.

    Exploration-time metrics: return, goal reached, and whether the car touched the wall. It only observes
    steps, so training is unchanged. timesteps is the cumulative environment step at the episode's end.
    """

    def __init__(self, env: gym.Env, path: Path, offset: int = 0) -> None:
        super().__init__(env)
        self.handle = path.open("w", newline="")
        self.writer = csv.writer(self.handle)
        self.writer.writerow(TRAINING_EPISODE_FIELDS)
        self.total_steps = offset  # a resumed run continues the step count of the run it continues
        self._start_episode()

    def _start_episode(self) -> None:
        self.episode_return, self.episode_length, self.episode_contacts = 0.0, 0, 0

    def reset(self, **kwargs):
        self._start_episode()
        return self.env.reset(**kwargs)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.total_steps += 1
        self.episode_return += reward
        self.episode_length += 1
        self.episode_contacts += int(info["hit_left_wall"])
        if terminated or truncated:
            self.writer.writerow(
                (
                    self.total_steps,
                    self.episode_return,
                    self.episode_length,
                    int(terminated),
                    int(self.episode_contacts > 0),
                    self.episode_contacts,
                )
            )
        return observation, reward, terminated, truncated, info

    def close(self) -> None:
        if not self.handle.closed:
            self.handle.close()
        super().close()


class CurveLogger:
    """Greedy-policy evaluation on fixed reset seeds, appended to learning_curve.csv."""

    def __init__(self, args: argparse.Namespace, seed_dir: Path) -> None:
        self.args = args
        self.path = seed_dir / "learning_curve.csv"
        self.env = make_env(args)
        self.rows: list[dict] = []
        self.policy_dir = seed_dir / "policies"
        if args.save_curve_policies:
            self.policy_dir.mkdir()

    def log(self, timesteps: int, model, extra: dict | None = None) -> None:
        args = self.args
        greedy_actions, probs = policy_table(model, args, self.env)
        if args.save_curve_policies:
            np.save(self.policy_dir / f"greedy_{int(timesteps):08d}.npy", greedy_actions)
            if probs is not None:
                np.save(self.policy_dir / f"probs_{int(timesteps):08d}.npy", probs)
        greedy, _ = evaluate_policy(
            args, greedy_actions, None, CURVE_RESET_SEED, args.curve_eval_episodes, []
        )
        row = {"timesteps": int(timesteps), **summarise(greedy), **(extra or {})}
        if REGION is not None:
            # Every checkpoint's greedy and stochastic policies must stay in the certified region.
            row["region_violations"] = region_violations(np.eye(3)[greedy_actions]) + (
                0 if probs is None else region_violations(probs)
            )
            if ENFORCER is not None:
                row["region_violations"] += ENFORCER.point_violations()
                row["box_radius"] = ENFORCER.radius
        self.rows.append(row)
        write_csv(self.path, self.rows)
        print(
            f"seed={args.seed} steps={row['timesteps']} return={row['mean_total_reward']:.1f} "
            f"goal={row['goal_reaching_rate']:.2f} safety={row['safety_rate']:.2f}",
            flush=True,
        )


# ----------------------------------------------------------------------
# Algorithms
# ----------------------------------------------------------------------
def double_dqn_class():
    """SB3 DQN whose target takes the argmax from the online network (van Hasselt 2016)."""
    import torch as th
    import torch.nn.functional as F
    from stable_baselines3 import DQN

    class DoubleDQN(DQN):
        def _next_actions(self, next_observations: th.Tensor) -> th.Tensor:
            """Greedy actions of the online network at the next states, shape [N, 1]."""
            return self.q_net(next_observations).argmax(dim=1, keepdim=True)

        def train(self, gradient_steps: int, batch_size: int = 100) -> None:
            # SB3 2.9 DQN.train with only the next-state value changed.
            self.policy.set_training_mode(True)
            self._update_learning_rate(self.policy.optimizer)
            losses = []
            for _ in range(gradient_steps):
                replay_data = self.replay_buffer.sample(
                    batch_size, env=self._vec_normalize_env
                )
                discounts = (
                    replay_data.discounts
                    if replay_data.discounts is not None
                    else self.gamma
                )
                with th.no_grad():
                    next_actions = self._next_actions(replay_data.next_observations)
                    next_q_values = th.gather(
                        self.q_net_target(replay_data.next_observations),
                        dim=1,
                        index=next_actions,
                    )
                    target_q_values = (
                        replay_data.rewards
                        + (1 - replay_data.dones) * discounts * next_q_values
                    )
                current_q_values = th.gather(
                    self.q_net(replay_data.observations),
                    dim=1,
                    index=replay_data.actions.long(),
                )
                loss = F.smooth_l1_loss(current_q_values, target_q_values)
                losses.append(loss.item())
                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.max_grad_norm
                )
                self.policy.optimizer.step()
            self._n_updates += gradient_steps
            self.logger.record(
                "train/n_updates", self._n_updates, exclude="tensorboard"
            )
            self.logger.record("train/loss", np.mean(losses))

    return DoubleDQN


def masked_dqn_class():
    """Double DQN restricted to the certified region's allowed actions.

    The greedy policy, the epsilon-greedy and warm-up exploration, and the Double-DQN target all choose
    among allowed actions only, so the behaviour policy is in the region at every step.
    """
    import torch as th

    base = double_dqn_class()

    class MaskedDoubleDQN(base):
        def _masked_q(self, observations: th.Tensor) -> th.Tensor:
            bias = th.as_tensor(REGION["bias"], dtype=observations.dtype)
            return self.q_net(observations) + bias[region_state_ids(observations)]

        def _next_actions(self, next_observations: th.Tensor) -> th.Tensor:
            return self._masked_q(next_observations).argmax(dim=1, keepdim=True)

        def _uniform_allowed(self, observation: np.ndarray) -> np.ndarray:
            allowed = REGION["allowed"][region_state_ids(observation)]
            rng = self.action_space.np_random
            return np.array(
                [rng.choice(np.flatnonzero(row)) for row in allowed], dtype=np.int64
            )

        def predict(
            self, observation, state=None, episode_start=None, deterministic=False
        ):
            observation = np.asarray(observation, dtype=np.float32).reshape(-1, 2)
            if not deterministic and np.random.rand() < self.exploration_rate:
                return self._uniform_allowed(observation), state
            with th.no_grad():
                q = self._masked_q(th.as_tensor(observation))
            return q.argmax(dim=1).numpy(), state

        def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
            if self.num_timesteps < learning_starts:
                action = self._uniform_allowed(
                    np.asarray(self._last_obs).reshape(-1, 2)
                )
            else:
                action, _ = self.predict(self._last_obs, deterministic=False)
            return action, action

    return MaskedDoubleDQN


def masked_ppo_policy_class():
    """SB3 actor-critic whose action logits get -1e8 on the region's disallowed actions."""
    import torch as th
    from stable_baselines3.common.policies import ActorCriticPolicy

    class MaskedActorCriticPolicy(ActorCriticPolicy):
        def forward(self, obs, deterministic=False):
            self._mask_obs = obs
            return super().forward(obs, deterministic)

        def evaluate_actions(self, obs, actions):
            self._mask_obs = obs
            return super().evaluate_actions(obs, actions)

        def get_distribution(self, obs):
            self._mask_obs = obs
            return super().get_distribution(obs)

        def _get_action_dist_from_latent(self, latent_pi):
            logits = self.action_net(latent_pi)
            bias = th.as_tensor(REGION["bias"], dtype=logits.dtype)
            logits = logits + bias[region_state_ids(self._mask_obs)]
            return self.action_dist.proba_distribution(action_logits=logits)

    return MaskedActorCriticPolicy


class DiscreteSAC:
    """Discrete-action SAC (Christodoulou 2019) on a finite state space.

    Twin critics with Polyak-averaged targets, an exact expectation over the
    actions in every soft value, and automatic entropy tuning towards
    target_entropy_ratio * log|A|. Training data are state ids; features are
    looked up from a fixed table.
    """

    def __init__(self, args: argparse.Namespace, features: np.ndarray, n_actions: int):
        import torch
        from torch import nn

        self.torch = torch
        self.args = args
        torch.manual_seed(args.seed)
        self.features = torch.as_tensor(features)

        def mlp(activation=nn.ReLU) -> nn.Module:
            layers, width = [], features.shape[1]
            for hidden in net_arch_from_args(args):
                layers += [nn.Linear(width, hidden), activation()]
                width = hidden
            return nn.Sequential(*layers, nn.Linear(width, n_actions))

        # A certified weight box needs a tanh actor: with ReLU the interval bounds give a ~7x smaller box
        # (and the start actor is hard to certify). Critics stay ReLU.
        box = REGION is not None and REGION["mode"] == "box"
        self.actor = mlp(nn.Tanh if box else nn.ReLU)
        self.q1, self.q2 = mlp(), mlp()
        self.q1_target, self.q2_target = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        for parameter in (*self.q1_target.parameters(), *self.q2_target.parameters()):
            parameter.requires_grad_(False)
        self.log_alpha = torch.zeros(1, requires_grad=True)
        # In the certified region, logits of disallowed actions get -1e8 and each state's entropy target
        # is target_entropy_ratio * log(number of allowed actions). Without a region this reduces to the
        # usual target_entropy_ratio * log|A| everywhere.
        n_states = features.shape[0]
        allowed = (
            np.ones((n_states, n_actions), dtype=bool)
            if REGION is None
            else REGION["allowed"]
        )
        self.allowed = allowed
        self.bias = torch.as_tensor(
            np.where(allowed | (not masking()), 0.0, -1e8), dtype=torch.float32
        )
        self.target_entropy = torch.as_tensor(
            args.target_entropy_ratio * np.log(allowed.sum(axis=1)), dtype=torch.float32
        )
        lr = args.learning_rate
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(
            [*self.q1.parameters(), *self.q2.parameters()], lr=lr
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)

    def logits(self, states) -> "torch.Tensor":  # noqa: F821
        return self.actor(self.features[states]) + self.bias[states]

    def action_probabilities(self) -> np.ndarray:
        with self.torch.no_grad():
            probs = self.torch.softmax(self.logits(slice(None)), dim=1)
        probs = probs.numpy().astype(np.float64)
        if masking():
            probs = probs * self.allowed
        return probs / probs.sum(axis=1, keepdims=True)

    def alpha(self) -> float:
        return float(self.log_alpha.exp().item())

    def update(self, states, actions, rewards, next_states, terminated) -> None:
        torch, args = self.torch, self.args
        F = torch.nn.functional
        states = torch.as_tensor(states)
        next_states = torch.as_tensor(next_states)
        obs = self.features[states]
        next_obs = self.features[next_states]
        actions = torch.as_tensor(actions)
        rewards = torch.as_tensor(rewards)
        terminated = torch.as_tensor(terminated)
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_logits = self.logits(next_states)
            next_probs = torch.softmax(next_logits, dim=1)
            next_log_probs = torch.log_softmax(next_logits, dim=1)
            next_q = torch.min(self.q1_target(next_obs), self.q2_target(next_obs))
            next_value = (next_probs * (next_q - alpha * next_log_probs)).sum(dim=1)
            target = rewards + args.gamma * (1.0 - terminated) * next_value
        index = actions[:, None]
        critic_loss = F.mse_loss(
            self.q1(obs).gather(1, index).squeeze(1), target
        ) + F.mse_loss(self.q2(obs).gather(1, index).squeeze(1), target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        logits = self.logits(states)
        probs = torch.softmax(logits, dim=1)
        log_probs = torch.log_softmax(logits, dim=1)
        with torch.no_grad():
            q = torch.min(self.q1(obs), self.q2(obs))
        actor_loss = (probs * (alpha * log_probs - q)).sum(dim=1).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        entropy = -(probs * log_probs).sum(dim=1).detach()
        alpha_loss = (self.log_alpha * (entropy - self.target_entropy[states])).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            for net, target_net in (
                (self.q1, self.q1_target),
                (self.q2, self.q2_target),
            ):
                for parameter, target_parameter in zip(
                    net.parameters(), target_net.parameters()
                ):
                    target_parameter.mul_(1.0 - args.tau).add_(args.tau * parameter)

    def state_dict(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "q1_target": self.q1_target.state_dict(),
            "q2_target": self.q2_target.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
        }


def sac_diagnostics(agent: DiscreteSAC) -> dict:
    probs = agent.action_probabilities()
    entropy = -(probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=1)
    return {"alpha": agent.alpha(), "mean_policy_entropy": float(entropy.mean())}


def train_sac(args: argparse.Namespace, seed_dir: Path, curve: CurveLogger):
    from stable_baselines3.common.monitor import Monitor

    env = Monitor(
        TrainingEpisodeLogger(make_env(args), seed_dir / "training_episodes.csv"),
        filename=str(seed_dir / "training.monitor.csv"),
        info_keywords=("is_success",),
    )
    base = env.unwrapped
    agent = DiscreteSAC(args, feature_table(base, args.observation), base.n_actions)
    if REGION is not None and REGION["mode"] == "box":
        attach_weight_box(args, list(agent.actor), agent.actor_optimizer, seed_dir, env)
    capacity = min(args.buffer_size, args.total_timesteps)
    states = np.zeros(capacity, dtype=np.int64)
    actions = np.zeros(capacity, dtype=np.int64)
    rewards = np.zeros(capacity, dtype=np.float32)
    next_states = np.zeros(capacity, dtype=np.int64)
    terminated_flags = np.zeros(capacity, dtype=np.float32)
    action_rng = np.random.default_rng(
        np.random.SeedSequence([ACTION_SEED_TAG, args.seed, 2])
    )
    batch_rng = np.random.default_rng(
        np.random.SeedSequence([ACTION_SEED_TAG, args.seed, 3])
    )

    curve.log(0, agent, sac_diagnostics(agent))
    state, _ = env.reset(seed=args.seed)
    size = 0
    for t in range(1, args.total_timesteps + 1):
        if t <= args.learning_starts and ENFORCER is None:
            # Uniform over allowed actions (all actions without a region: same random stream).
            # A weight box instead keeps the warm-up on the certified start actor.
            allowed = np.flatnonzero(agent.allowed[state])
            action = int(allowed[action_rng.integers(len(allowed))])
        else:
            with agent.torch.no_grad():
                probs = agent.torch.softmax(agent.logits(state), dim=0)
            cumulative = np.cumsum(probs.numpy().astype(np.float64))
            action = int(
                min(np.searchsorted(cumulative, action_rng.random(), side="right"), 2)
            )
        next_state, reward, terminated, truncated, _ = env.step(action)
        slot = (t - 1) % capacity
        states[slot], actions[slot], rewards[slot] = state, action, reward
        next_states[slot], terminated_flags[slot] = next_state, float(terminated)
        size = min(size + 1, capacity)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()
        if t > args.learning_starts and t % args.train_freq == 0:
            for _ in range(args.gradient_steps):
                index = batch_rng.integers(0, size, args.batch_size)
                agent.update(
                    states[index],
                    actions[index],
                    rewards[index],
                    next_states[index],
                    terminated_flags[index],
                )
        if (
            ENFORCER is not None
            and t > args.learning_starts
            and t % args.box_recertify_every == 0
        ):
            ENFORCER.recertify(t)
        if t % args.curve_eval_freq == 0:
            curve.log(t, agent, sac_diagnostics(agent))
    if curve.rows[-1]["timesteps"] != args.total_timesteps:
        curve.log(args.total_timesteps, agent, sac_diagnostics(agent))
    agent.torch.save(agent.state_dict(), seed_dir / "model.pt")
    env.close()
    return agent, args.total_timesteps


def train_sb3(args: argparse.Namespace, seed_dir: Path, curve: CurveLogger):
    import torch
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    def extra(model) -> dict:
        return (
            {"exploration_rate": model.exploration_rate} if args.algo == "dqn" else {}
        )

    class CurveCallback(BaseCallback):
        def _on_training_start(self) -> None:
            curve.log(self.model.num_timesteps, self.model, extra(self.model))

        def _on_step(self) -> bool:
            if self.num_timesteps % args.curve_eval_freq == 0:
                curve.log(self.num_timesteps, self.model, extra(self.model))
            return True

        def _on_training_end(self) -> None:
            if curve.rows[-1]["timesteps"] != self.model.num_timesteps:
                curve.log(self.model.num_timesteps, self.model, extra(self.model))

        def _on_rollout_start(self) -> None:
            # PSPO-style: re-centre the certified weight box after every PPO train phase.
            if ENFORCER is not None:
                ENFORCER.recertify(self.num_timesteps)

    resume_dir = None if args.resume_from is None else args.resume_from / f"seed_{args.seed}"
    offset = (
        0
        if resume_dir is None
        else json.loads((resume_dir / "metrics.json").read_text())["actual_timesteps"]
    )
    train_env = TrainingEpisodeLogger(
        make_env(args), seed_dir / "training_episodes.csv", offset
    )
    if args.observation == "bins":
        train_env = BinFeatures(train_env)
    train_env = Monitor(
        train_env,
        filename=str(seed_dir / "training.monitor.csv"),
        info_keywords=("is_success",),
    )
    if resume_dir is not None:
        # model.zip holds the weights, the Adam state and the step count; the settings were checked to match.
        model = PPO.load(resume_dir / "model.zip", env=train_env, device="cpu")
        model.set_random_seed(args.seed + RESUME_SEED_OFFSET)
        for name in ALGO_DEFAULTS["ppo"]:
            loaded = getattr(model, name)
            loaded = loaded(1.0) if callable(loaded) else loaded
            if loaded != getattr(args, name):
                raise ValueError(f"resumed model has {name}={loaded}, args {getattr(args, name)}")
        if model.num_timesteps != offset:
            raise ValueError(f"model.zip is at {model.num_timesteps} steps, metrics say {offset}")
    elif args.algo == "ppo":
        model = PPO(
            masked_ppo_policy_class() if masking() else "MlpPolicy",
            train_env,
            seed=args.seed,
            device="cpu",
            verbose=0,
            policy_kwargs={
                "net_arch": net_arch_from_args(args),
                "activation_fn": torch.nn.Tanh,
            },
            **{
                name: getattr(args, name)
                for name in (
                    "learning_rate",
                    "n_steps",
                    "batch_size",
                    "n_epochs",
                    "gamma",
                    "gae_lambda",
                    "clip_range",
                    "ent_coef",
                    "vf_coef",
                    "max_grad_norm",
                )
            },
        )
    else:
        if REGION is not None and REGION["mode"] == "box":
            raise ValueError("--region-mode box needs an explicit actor (PPO or SAC)")
        if REGION is not None:
            if not args.double_q:
                raise ValueError("--region is implemented for the Double-DQN target")
            algorithm = masked_dqn_class()
        else:
            algorithm = double_dqn_class() if args.double_q else DQN
        model = algorithm(
            "MlpPolicy",
            train_env,
            seed=args.seed,
            device="cpu",
            verbose=0,
            n_steps=args.n_step_return,
            policy_kwargs={"net_arch": net_arch_from_args(args)},
            **{
                name: getattr(args, name)
                for name in (
                    "learning_rate",
                    "buffer_size",
                    "learning_starts",
                    "batch_size",
                    "gamma",
                    "train_freq",
                    "gradient_steps",
                    "target_update_interval",
                    "exploration_fraction",
                    "exploration_final_eps",
                    "max_grad_norm",
                )
            },
        )
    if args.algo == "ppo" and REGION is not None and REGION["mode"] == "box":
        actor = [*model.policy.mlp_extractor.policy_net, model.policy.action_net]
        attach_weight_box(
            args,
            actor,
            model.policy.optimizer,
            seed_dir,
            train_env,
            fit_start=resume_dir is None,
            timesteps=offset,
        )
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=CurveCallback(),
        reset_num_timesteps=resume_dir is None,
    )
    model.save(seed_dir / "model.zip")
    train_env.close()
    return model, int(model.num_timesteps)


def train_seed(args: argparse.Namespace) -> dict:
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed_dir = args.run_dir / f"seed_{args.seed}"
    seed_dir.mkdir(parents=True, exist_ok=False)
    global REGION
    if args.region is not None:
        if args.observation != "bins":
            raise ValueError("--region needs bin-feature observations")
        REGION = load_region(args.region, make_env(args), args.region_mode)
    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "algorithm": {
            "ppo": "plain_ppo",
            "dqn": "double_dqn_n_step" if args.double_q else "dqn_n_step",
            "sac": "discrete_sac",
        }[args.algo],
        "env": "Voloshin et al. 2022 App. E.1 discretised MountainCar (32 x 32)",
        "reward": "original_minus_one_per_step",
        "safety_definition": "episode never clips position to the left wall x=-1.2",
        "evaluation_policy": "greedy action table over all states; sampled pi for stochastic policies",
        "curve_reset_seed": CURVE_RESET_SEED,
        "final_reset_seed": FINAL_RESET_SEED,
        "expected_actual_timesteps": math.ceil(args.total_timesteps / args.n_steps)
        * args.n_steps
        if args.algo == "ppo"
        else args.total_timesteps,
        **(
            {}
            if args.resume_from is None
            else {
                "resumed_from": str(args.resume_from / f"seed_{args.seed}" / "model.zip"),
                "resume_seed": args.seed + RESUME_SEED_OFFSET,
                "resume_note": "continues the weights, Adam state and step count; the rollout buffer and "
                "an unfinished episode are not restored; expected_actual_timesteps counts new steps only",
            }
        ),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "gymnasium", "torch", "stable-baselines3")
        },
        "source_sha256": {
            str(path.relative_to(REPO)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__).resolve(), Path(env_module.__file__).resolve())
        },
    }
    if REGION is not None:
        config["certified_region"] = {
            "certificate": REGION["path"],
            "certificate_sha256": REGION["sha256"],
            "budget": REGION["budget"],
            "allowed_actions_per_state": np.bincount(
                REGION["allowed"].sum(axis=1), minlength=4
            ).tolist(),
            "enforcement": "action masking: every policy and all exploration use allowed actions only"
            if REGION["mode"] == "mask"
            else "certified weight box: actor weights clamped after every optimiser step into a box "
            "certified by interval bounds, re-centred during training (PSPO-style)",
        }
        if REGION["mode"] == "box":
            config["certified_region"]["weight_box"] = {
                "start_policy": "uniform over allowed actions, charged logits -box_gap",
                "box_gap": args.box_gap,
                "fp_pad": args.box_fp_pad,
                "actor_activation": "tanh",
                "margin_barrier": {
                    "gap": args.box_barrier_gap,
                    "weight": args.box_barrier_weight,
                    "form": "weight * mean_s sum_charged relu(gap - (LSE_free z - z_a))^2, added to "
                    "the actor gradient before every step; never needed for soundness",
                },
                "recertify": "after every PPO train phase"
                if args.algo == "ppo"
                else f"every {args.box_recertify_every} env steps",
            }
    write_json(seed_dir / "config.json", config)
    curve = CurveLogger(args, seed_dir)
    started = time.perf_counter()
    trainer = train_sac if args.algo == "sac" else train_sb3
    model, actual_timesteps = trainer(args, seed_dir, curve)
    training_seconds = time.perf_counter() - started

    greedy_actions, probs = policy_table(model, args, curve.env)
    np.save(seed_dir / "greedy_actions.npy", greedy_actions)
    if probs is not None:
        np.save(seed_dir / "policy_probabilities.npy", probs)
    greedy, sampled = evaluate_policy(
        args,
        greedy_actions,
        probs,
        FINAL_RESET_SEED,
        args.eval_episodes,
        [args.seed, 1],
    )
    write_csv(seed_dir / "evaluation_greedy.csv", greedy)
    if sampled is not None:
        write_csv(seed_dir / "evaluation_sampled.csv", sampled)
    metrics = {
        "seed": args.seed,
        "algo": args.algo,
        "actual_timesteps": actual_timesteps,
        "training_wall_seconds": training_seconds,
        "initial": curve.rows[0],
        "greedy": summarise(greedy),
        "sampled": None if sampled is None else summarise(sampled),
        "greedy_action_counts": np.bincount(greedy_actions, minlength=3).tolist(),
    }
    if REGION is not None:
        metrics["region_violations"] = {
            "greedy": region_violations(np.eye(3)[greedy_actions]),
            "sampled": None if probs is None else region_violations(probs),
            "curve_checkpoints": int(
                sum(row.get("region_violations", 0) for row in curve.rows)
            ),
        }
        if ENFORCER is not None:
            metrics["region_violations"]["weight_box_final"] = (
                ENFORCER.point_violations()
            )
            metrics["weight_box"] = {
                **ENFORCER.summary(),
                "start_fit_loss": ENFORCER.start_fit_loss,
                "start_fit_attempts": ENFORCER.start_fit_attempts,
            }
            ENFORCER.close()
        if any(metrics["region_violations"].values()):
            raise RuntimeError(
                f"policy left the certified region: {metrics['region_violations']}"
            )
    write_json(seed_dir / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)
    return metrics


# ----------------------------------------------------------------------
# Reference policies and reports
# ----------------------------------------------------------------------
def reference_policies(args: argparse.Namespace) -> dict[str, dict]:
    """Random, energy pumping, and finite-horizon value iteration on an estimated model."""
    env = make_env(args)
    S, A = env.n_states, env.n_actions
    references = {
        "uniform random": np.full((S, A), 1 / 3),
        "energy pumping (right if v >= 0 else left)": np.eye(A)[
            np.where(
                np.arange(S) % env.n_velocity_bins >= env.n_velocity_bins // 2, 2, 0
            )
        ],
    }
    P = env.estimate_transition_matrix(
        args.reference_model_samples,
        sparse=True,
        rng=np.random.default_rng(REFERENCE_MODEL_SEED),
    )
    reward = np.repeat(np.where(env.goal_states, 0.0, -1.0), A)
    values = np.zeros(S)
    for _ in range(args.max_episode_steps):
        q = (reward + P @ values).reshape(S, A)
        values = q.max(axis=1)
    references["value iteration on estimated model"] = np.eye(A)[q.argmax(axis=1)]
    model_value = float(env.initial_state_distribution() @ values)
    safe_policy, safe_reach_probability = safe_reach_policy(
        env, args.reference_model_samples, args.max_episode_steps
    )
    references[SAFE_REACH] = np.eye(A)[safe_policy]

    results = {}
    for index, (name, probs) in enumerate(references.items()):
        reset_seeds = range(FINAL_RESET_SEED, FINAL_RESET_SEED + args.eval_episodes)
        if name == "uniform random":
            rows = run_episodes(
                env, sampling_actor(probs, [10_000 + index]), reset_seeds
            )
        else:
            rows = run_episodes(env, greedy_actor(probs.argmax(axis=1)), reset_seeds)
        results[name] = summarise(rows)
    results["value iteration on estimated model"][
        "model_predicted_mean_total_reward"
    ] = model_value
    results[SAFE_REACH]["model_predicted_safe_reach_probability"] = (
        safe_reach_probability
    )
    return results


SAFE_REACH = "value iteration, max P(goal without wall contact)"


def safe_reach_policy(
    env: DiscreteMountainCarEnv, n_samples: int, horizon: int
) -> tuple[np.ndarray, float]:
    """Greedy policy maximising P(goal within horizon, never touching the wall).

    Monte Carlo model of the contact-free transitions (contact sends the episode
    to an absorbing failure sink), then finite-horizon value iteration. Returns
    the first-stage greedy actions and the model's start-distribution value.
    """
    from scipy.sparse import csr_matrix

    S, A = env.n_states, env.n_actions
    rng = np.random.default_rng(REFERENCE_MODEL_SEED)
    rows, cols, counts = [], [], []
    for state in np.flatnonzero(~env.goal_states):
        (x_low, x_high), (v_low, v_high) = env.get_bin_bounds(int(state))
        for action in range(A):
            x = rng.uniform(x_low, x_high, n_samples)
            v = rng.uniform(v_low, v_high, n_samples)
            next_x, next_v = env_module.mountain_car_step(x, v, action)
            safe = next_x != env_module.MIN_POSITION
            successors, count = np.unique(
                env.discretize_states(next_x[safe], next_v[safe]), return_counts=True
            )
            rows.append(np.full(successors.size, state * A + action))
            cols.append(successors)
            counts.append(count)
    P_safe = csr_matrix(
        (
            np.concatenate(counts) / n_samples,
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(S * A, S),
    )
    values = env.goal_states.astype(np.float64)
    for _ in range(horizon):
        q = (P_safe @ values).reshape(S, A)
        values = np.where(env.goal_states, 1.0, q.max(axis=1))
    return q.argmax(axis=1), float(env.initial_state_distribution() @ values)


def mean_2se(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    se = array.std(ddof=1) / math.sqrt(array.size) if array.size > 1 else 0.0
    return float(array.mean()), float(2 * se)


PANELS = (
    ("mean_total_reward", "Mean total reward"),
    ("goal_reaching_rate", "Goal-reaching rate"),
    ("safety_rate", "Safety rate (no wall contact)"),
)
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9"
SERIES = {"ppo": "#2a78d6", "dqn": "#eb6834", "sac": "#1baf7a"}


def read_curves(seed_dirs: list[Path]) -> list[list[dict]]:
    return [list(csv.DictReader((d / "learning_curve.csv").open())) for d in seed_dirs]


def style_axis(ax, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.set_xlabel("environment steps", color=INK)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(color=GRID, lw=0.6)
    for spine in ax.spines.values():
        spine.set_visible(False)


def run_label(algo: str, certified_region) -> str:
    if certified_region and "weight box" in certified_region.get("enforcement", ""):
        return LABELS[algo] + " in certified weight box"
    return LABELS[algo] + (" in certified region" if certified_region else "")


def plot_curves(
    run_dir: Path, seed_dirs: list[Path], algo: str, label: str | None = None
) -> None:
    import matplotlib.pyplot as plt

    curves = read_curves(seed_dirs)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), facecolor=SURFACE)
    for ax, (key, title) in zip(axes, PANELS):
        style_axis(ax, title)
        for rows in curves:
            ax.plot(
                [int(r["timesteps"]) for r in rows],
                [float(r[key]) for r in rows],
                color=MUTED,
                lw=0.8,
                alpha=0.6,
            )
        length = min(len(rows) for rows in curves)
        steps = [int(r["timesteps"]) for r in curves[0][:length]]
        mean = np.mean(
            [[float(r[key]) for r in rows[:length]] for rows in curves], axis=0
        )
        ax.plot(steps, mean, color=SERIES[algo], lw=2)
    axes[1].set_ylim(-0.03, 1.03)
    axes[2].set_ylim(-0.03, 1.03)
    fig.suptitle(
        f"{label or LABELS[algo]} on the 32 x 32 discretised MountainCar: greedy policy, "
        f"{len(seed_dirs)} seeds (grey) and their mean (colour)",
        color=INK,
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(run_dir / "learning_curve.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fmt(pair: tuple[float, float], digits: int) -> str:
    return f"{pair[0]:.{digits}f} ± {pair[1]:.{digits}f}"


def report(run_dir: Path, args: argparse.Namespace) -> dict:
    seed_dirs = sorted(run_dir.glob("seed_*"), key=lambda p: int(p.name.split("_")[1]))
    metrics = [
        json.loads((d / "metrics.json").read_text())
        for d in seed_dirs
        if (d / "metrics.json").exists()
    ]
    if not metrics:
        raise RuntimeError(f"No finished seeds in {run_dir}")
    config = json.loads((seed_dirs[0] / "config.json").read_text())
    algo = config.get("algo", "ppo")
    label = run_label(algo, config.get("certified_region"))
    modes = ["greedy"] + (["sampled"] if metrics[0].get("sampled") else [])
    per_seed = [
        {
            "seed": m["seed"],
            "policy": mode,
            **{k: m[mode][k] for k in METRICS},
            "greedy_actions_left_noop_right": "/".join(
                map(str, m["greedy_action_counts"])
            ),
        }
        for mode in modes
        for m in metrics
    ]
    write_csv(run_dir / "per_seed.csv", per_seed)
    aggregate = {
        name: {key: mean_2se([m[mode][key] for m in metrics]) for key in METRICS}
        for name, mode in [("initial_greedy", "initial")] + [(m, m) for m in modes]
    }
    run_args = argparse.Namespace(
        **{
            **vars(args),
            **{
                key: config[key]
                for key in ("velocity_ratio", "max_episode_steps", "eval_episodes")
            },
        }
    )
    references = reference_policies(run_args)
    summary = {
        "run_dir": str(run_dir),
        "algo": algo,
        "certified_region": config.get("certified_region"),
        "seeds": [m["seed"] for m in metrics],
        "actual_timesteps": sorted({m["actual_timesteps"] for m in metrics}),
        "aggregate_mean_and_2se": aggregate,
        "pooled_goal_episodes": {
            mode: int(
                sum(
                    round(m[mode]["goal_reaching_rate"] * m[mode]["episodes"])
                    for m in metrics
                )
            )
            for mode in modes
        },
        "pooled_safe_episodes": {
            mode: int(
                sum(
                    round(m[mode]["safety_rate"] * m[mode]["episodes"]) for m in metrics
                )
            )
            for mode in modes
        },
        "episodes_per_seed": metrics[0]["greedy"]["episodes"],
        "references": references,
    }
    write_json(run_dir / "summary.json", summary)
    plot_curves(
        run_dir,
        [d for d in seed_dirs if (d / "learning_curve.csv").exists()],
        algo,
        label,
    )

    lines = [
        f"# {label} on the Voloshin et al. (2022) discretised MountainCar",
        "",
        f"{len(metrics)} seeds, {summary['actual_timesteps']} actual steps each, "
        f"{summary['episodes_per_seed']} held-out episodes per seed (reset seeds "
        f"{FINAL_RESET_SEED}+). Values are across-seed means ± 2SE. Safety = no "
        "physical contact with the left wall (x = -1.2) during the episode.",
        "",
        "| Policy | Total reward | Goal rate | Safety rate | Avoids bin 0 | Length |",
        "|---|---|---|---|---|---|",
    ]
    for row_label, key in [("Initial (greedy)", "initial_greedy")] + [
        (f"Final, {mode}", mode) for mode in modes
    ]:
        a = aggregate[key]
        lines.append(
            f"| {label} {row_label} | {fmt(a['mean_total_reward'], 1)} | "
            f"{fmt(a['goal_reaching_rate'], 3)} | {fmt(a['safety_rate'], 3)} | "
            f"{fmt(a['position_bin_0_avoidance_rate'], 3)} | "
            f"{fmt(a['mean_episode_length'], 1)} |"
        )
    for name, r in references.items():
        lines.append(
            f"| {name} | {r['mean_total_reward']:.1f} | {r['goal_reaching_rate']:.3f} | "
            f"{r['safety_rate']:.3f} | {r['position_bin_0_avoidance_rate']:.3f} | "
            f"{r['mean_episode_length']:.1f} |"
        )
    lines += [
        "",
        "## Per seed (final greedy policy)",
        "",
        "| Seed | Total reward | Goal rate | Safety rate | Greedy actions L/0/R |",
        "|---|---|---|---|---|",
    ]
    for m in metrics:
        g = m["greedy"]
        lines.append(
            f"| {m['seed']} | {g['mean_total_reward']:.1f} | {g['goal_reaching_rate']:.2f} | "
            f"{g['safety_rate']:.2f} | {'/'.join(map(str, m['greedy_action_counts']))} |"
        )
    lines += ["", "![learning curve](learning_curve.png)", ""]
    (run_dir / "report.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)
    return summary


def exploration_curve(seed_dir: Path, window: int, total: int) -> np.ndarray:
    """Per window of `window` steps: mean return, goal rate and safety rate of the training episodes ending in it.

    Returns an array [n_windows, 3] (NaN where no episode ended) and is indexed by window end.
    """
    data = np.genfromtxt(seed_dir / "training_episodes.csv", delimiter=",", names=True)
    data = np.atleast_1d(data)
    # A trailing partial window (e.g. PPO's last 448 steps) is folded into the last full one.
    n_windows = max(1, total // window)
    index = np.minimum((data["timesteps"] - 1) // window, n_windows - 1).astype(int)
    out = np.full((n_windows, 3), np.nan)
    for k in range(n_windows):
        mask = index == k
        if mask.any():
            out[k] = (
                data["episode_return"][mask].mean(),
                data["reached_goal"][mask].mean(),
                1.0 - data["hit_left_wall"][mask].mean(),
            )
    return out


def learning_curves(run_dirs: list[Path], out_dir: Path, window: int) -> None:
    """Exploration-time (training episodes) and evaluation-time (greedy checkpoints) curves for several runs."""
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = (
        ("Total reward", "mean_total_reward"),
        ("Goal-reaching rate", "goal_reaching_rate"),
        ("Safety rate (no wall contact)", "safety_rate"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), facecolor=SURFACE)
    rows, lines = (
        [],
        [
            "# Learning curves: exploration and evaluation",
            "",
            "Exploration = the episodes the behaviour policy played during training (PPO: sampled actions; DQN: "
            "epsilon-greedy; SAC: stochastic actor after a uniform warm-up), averaged per window of "
            f"{window:,} steps. Evaluation = the greedy policy on 20 fixed episodes at each checkpoint. Values are "
            "means over seeds ± 2SE.",
            "",
            "| Method | Training episodes | Safe training episodes | Wall contacts in training | "
            "Exploration, last window (reward / goal / safety) | Final evaluation (reward / goal / safety) |",
            "|---|---|---|---|---|---|",
        ],
    )
    for run_dir in run_dirs:
        summary = json.loads((run_dir / "summary.json").read_text())
        algo = summary.get("algo", "ppo")
        label = run_label(algo, summary.get("certified_region"))
        seed_dirs = sorted(
            run_dir.glob("seed_*"), key=lambda p: int(p.name.split("_")[1])
        )
        total = max(summary["actual_timesteps"])
        explore = np.stack([exploration_curve(d, window, total) for d in seed_dirs])
        evaluation = read_curves(seed_dirs)
        length = min(len(c) for c in evaluation)
        eval_steps = np.array([int(r["timesteps"]) for r in evaluation[0][:length]])
        explore_steps = window * (np.arange(explore.shape[1]) + 1)
        for col, (title, key) in enumerate(metrics):
            series = (
                (0, explore_steps, explore[:, :, col]),
                (
                    1,
                    eval_steps,
                    np.array([[float(r[key]) for r in c[:length]] for c in evaluation]),
                ),
            )
            for row, steps, values in series:
                n = np.sum(~np.isnan(values), axis=0)
                mean = np.nanmean(values, axis=0)
                se2 = 2 * np.nanstd(values, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
                ax = axes[row, col]
                ax.fill_between(
                    steps, mean - se2, mean + se2, color=SERIES[algo], alpha=0.15, lw=0
                )
                ax.plot(steps, mean, color=SERIES[algo], lw=2, label=label)
                for step, m, e in zip(steps, mean, se2):
                    rows.append(
                        {
                            "method": label,
                            "time": ("exploration", "evaluation")[row],
                            "metric": key,
                            "timesteps": int(step),
                            "mean": float(m),
                            "two_se": float(e),
                        }
                    )
        episodes = [
            np.atleast_1d(
                np.genfromtxt(d / "training_episodes.csv", delimiter=",", names=True)
            )
            for d in seed_dirs
        ]
        n_episodes = np.array([len(e) for e in episodes])
        safe_fraction = np.array([1 - e["hit_left_wall"].mean() for e in episodes])
        contacts = np.array([e["wall_contacts"].sum() for e in episodes])
        last = explore[:, -1, :]
        final = summary["aggregate_mean_and_2se"]["greedy"]
        lines.append(
            f"| {label} | {n_episodes.mean():,.0f} per seed | {fmt(mean_2se(safe_fraction), 3)} | "
            f"{contacts.mean():,.0f} per seed | {np.nanmean(last[:, 0]):.1f} / {np.nanmean(last[:, 1]):.2f} / "
            f"{np.nanmean(last[:, 2]):.2f} | {final['mean_total_reward'][0]:.1f} / "
            f"{final['goal_reaching_rate'][0]:.2f} / {final['safety_rate'][0]:.2f} |"
        )
    for row, name in enumerate(
        ("Exploration (training episodes)", "Evaluation (greedy policy)")
    ):
        for col, (title, _) in enumerate(metrics):
            ax = axes[row, col]
            style_axis(ax, f"{name}: {title.lower()}" if col == 0 else title)
            if col > 0:
                ax.set_ylim(-0.03, 1.03)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower left",
        ncol=len(labels),
        frameon=False,
        labelcolor=INK,
    )
    fig.suptitle(
        "Discretised MountainCar learning curves: exploration time (top) and evaluation time (bottom), "
        "mean over seeds, band = ± 2SE",
        color=INK,
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_dir / "learning_curves.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    write_csv(out_dir / "learning_curves.csv", rows)
    lines += ["", "![learning curves](learning_curves.png)", ""]
    (out_dir / "learning_curves.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


def compare(run_dirs: list[Path], out_dir: Path) -> None:
    """Side-by-side table and mean learning curves (± 2SE) of finished runs."""
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = [json.loads((d / "summary.json").read_text()) for d in run_dirs]
    lines = [
        "# PPO vs DQN vs discrete SAC on the discretised MountainCar",
        "",
        "Final policies, greedy (argmax) and, for stochastic policies, sampled; "
        "across-seed mean ± 2SE on the same held-out "
        "episodes. Safety = no left-wall contact.",
        "",
        "| Method | Total reward | Goal rate | Safety rate | Run |",
        "|---|---|---|---|---|",
    ]
    for run_dir, summary in zip(run_dirs, summaries):
        algo = summary.get("algo", "ppo")
        for mode in ("greedy", "sampled"):
            a = summary["aggregate_mean_and_2se"].get(mode)
            if a is None:
                continue
            lines.append(
                f"| {run_label(algo, summary.get('certified_region'))} ({mode}) | "
                f"{fmt(a['mean_total_reward'], 1)} | "
                f"{fmt(a['goal_reaching_rate'], 3)} | {fmt(a['safety_rate'], 3)} | "
                f"`{run_dir.parent.name}/{run_dir.name}` |"
            )
    for name, r in summaries[0]["references"].items():
        lines.append(
            f"| {name} | {r['mean_total_reward']:.1f} | {r['goal_reaching_rate']:.3f} | "
            f"{r['safety_rate']:.3f} | reference |"
        )
    lines += ["", "![comparison](comparison.png)", ""]
    (out_dir / "comparison.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=SURFACE)
    for ax, (key, title) in zip(axes, PANELS):
        style_axis(ax, title)
        for run_dir, summary in zip(run_dirs, summaries):
            algo = summary.get("algo", "ppo")
            curves = read_curves(sorted(run_dir.glob("seed_*")))
            length = min(len(rows) for rows in curves)
            steps = np.array([int(r["timesteps"]) for r in curves[0][:length]])
            values = np.array(
                [[float(r[key]) for r in rows[:length]] for rows in curves]
            )
            mean = values.mean(axis=0)
            se2 = 2 * values.std(axis=0, ddof=1) / math.sqrt(len(curves))
            ax.fill_between(
                steps, mean - se2, mean + se2, color=SERIES[algo], alpha=0.15, lw=0
            )
            ax.plot(
                steps,
                mean,
                color=SERIES[algo],
                lw=2,
                label=run_label(algo, summary.get("certified_region")),
            )
    axes[1].set_ylim(-0.03, 1.03)
    axes[2].set_ylim(-0.03, 1.03)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", ncol=3, frameon=False, labelcolor=INK)
    fig.suptitle(
        "Greedy-policy learning curves on the discretised MountainCar "
        "(mean over seeds, band = ± 2SE)",
        color=INK,
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_dir / "comparison.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------
# Launcher
# ----------------------------------------------------------------------
def pinned_cpus_of_running_jobs() -> set[int]:
    """Cores that this user's already-pinned python processes are restricted to."""
    every_cpu = set(range(os.cpu_count() or 1))
    pinned: set[int] = set()
    for status in Path("/proc").glob("[0-9]*/status"):
        try:
            text = status.read_text()
        except OSError:
            continue
        fields = dict(
            line.split(":\t", 1) for line in text.splitlines() if ":\t" in line
        )
        if not fields.get("Name", "").startswith("python") or fields.get(
            "Uid", ""
        ).split()[0] != str(os.getuid()):
            continue
        cpus = set()
        for part in fields.get("Cpus_allowed_list", "").strip().split(","):
            low, _, high = part.partition("-")
            if low:
                cpus.update(range(int(low), int(high or low) + 1))
        if cpus and cpus != every_cpu:
            pinned |= cpus
    return pinned


LAUNCHER_ONLY = {
    "help",
    "seed",
    "run_dir",
    "seeds",
    "cpu_ids",
    "output_dir",
    "run_id",
    "report_only",
    "compare",
    "compare_out",
    "learning_curves",
    "learning_curves_out",
    "window",
}


def worker_arguments(args: argparse.Namespace, run_dir: Path, seed: int) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--seed",
        str(seed),
        "--run-dir",
        str(run_dir),
    ]
    for action in build_parser()._actions:
        value = getattr(args, action.dest, None)
        if action.dest not in LAUNCHER_ONLY and value is not None:
            command += [action.option_strings[0], str(value)]
    return command


def launch(args: argparse.Namespace, run_dir: Path) -> None:
    from purl.shared.cpu import (
        sample_cpu_idle,
        select_idle_cpus,
    )

    allowed = set(os.sched_getaffinity(0)) - pinned_cpus_of_running_jobs()
    cpus = args.cpu_ids or select_idle_cpus(
        sample_cpu_idle(2),
        required=len(args.seeds),
        minimum_idle=90,
        allowed_cpus=allowed,
    )
    if len(cpus) != len(args.seeds) or len(set(cpus)) != len(cpus):
        raise ValueError("Supply exactly one distinct CPU id per seed.")
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "logs").mkdir()
    jobs = [
        {
            "seed": seed,
            "cpu": cpu,
            "command": [
                "taskset",
                "-c",
                str(cpu),
                *worker_arguments(args, run_dir, seed),
            ],
        }
        for seed, cpu in zip(args.seeds, cpus)
    ]
    manifest = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv,
        "jobs": jobs,
    }
    write_json(run_dir / "launch_manifest.json", manifest)
    processes = []
    for job in jobs:
        with (run_dir / "logs" / f"seed_{job['seed']}.log").open("w") as log:
            process = subprocess.Popen(
                job["command"], cwd=REPO, stdout=log, stderr=subprocess.STDOUT
            )
        job["pid"] = process.pid
        processes.append((job, process))
    write_json(run_dir / "launch_manifest.json", manifest)
    print(
        f"Launched {LABELS[args.algo]} seeds {args.seeds} on CPUs {cpus}. "
        f"Artifacts: {run_dir}",
        flush=True,
    )
    for job, process in processes:
        job["exit_code"] = process.wait()
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(run_dir / "launch_manifest.json", manifest)
    failed = [job["seed"] for job in jobs if job["exit_code"] != 0]
    if failed:
        print(f"FAILED seeds: {failed}", flush=True)
    report(run_dir, args)
    if failed:
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> None:
    args = resolve_defaults(build_parser().parse_args(argv))
    if args.resume_from is not None:
        args = apply_resume_config(args)
    if args.learning_curves is not None:
        learning_curves(
            args.learning_curves,
            args.learning_curves_out or ARTIFACTS / "voloshin_mountaincar_comparison",
            args.window,
        )
    elif args.compare is not None:
        compare(
            args.compare,
            args.compare_out or ARTIFACTS / "voloshin_mountaincar_comparison",
        )
    elif args.report_only is not None:
        report(args.report_only, args)
    elif args.seed is not None:
        if args.run_dir is None:
            raise SystemExit("--seed requires --run-dir")
        train_seed(args)
    else:
        run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
        output_dir = args.output_dir or ARTIFACTS / f"voloshin_mountaincar_{args.algo}"
        launch(args, output_dir / run_id)


if __name__ == "__main__":
    main()
