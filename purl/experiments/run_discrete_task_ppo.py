#!/usr/bin/env python3
"""Single-task PPO on one task of the finite-MDP CartPole / Acrobot sequences: a learnability check.

    python run_discrete_task_ppo.py --suite acrobot --task up_left --seed 0 --out <dir>

PPO is SB3's, with the rl-baselines3-zoo ``ppo.yml`` settings that ``run_discrete_state_ppo.py`` uses for the
tile-coded Acrobot (there PPO solved every seed): 16 environments, n_steps 256, batch 64, 4 epochs, gamma 0.99, GAE
0.94, clip 0.2, lr 3e-4, no entropy bonus, rewards normalised (VecNormalize(norm_obs=False, norm_reward=True)), SB3's
default 2 x 64 tanh actor and critic. The observation is the suite's feature vector of the cell (for Acrobot the
Acrobot-v1 observation at the cell centre); no task id, since only one task is trained.

The training environment is the task's ``TaskEnv`` with ``failure_discount`` = gamma, as in run_discrete_continual_rl.py:
entering a failure state ends the episode with the discounted cost of staying there. Every ``--eval-every`` steps the
policy is evaluated exactly on the task's model (``finite_mdp.TaskModel.evaluate``): 200-step return and goal
probability of the greedy and of the sampled policy. Writes <out>/curve.csv and <out>/result.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

from purl.experiments import run_discrete_continual_rl as runner  # noqa: E402

ZOO_SETTINGS = {"n_steps": 256, "batch_size": 64, "gae_lambda": 0.94, "gamma": 0.99, "n_epochs": 4, "ent_coef": 0.0,
                "learning_rate": 3e-4, "clip_range": 0.2}
N_ENVS = 16


class Features(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, table: np.ndarray) -> None:
        super().__init__(env)
        self.table = table
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (table.shape[1],), np.float32)

    def observation(self, observation: int) -> np.ndarray:
        return self.table[observation]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--suite", choices=("cartpole", "acrobot"), required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--eval-every", type=int, default=32_768)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    suite = runner.load_suite(args.suite)
    k = [t.name for t in suite.tasks].index(args.task)
    table = suite.features().astype(np.float32)
    model_k = suite.model(k)

    def make(i: int):
        def build():
            env = Features(suite.env(k, ZOO_SETTINGS["gamma"]), table)
            env.reset(seed=args.seed * 1000 + i)
            return env
        return build

    vec = VecNormalize(VecMonitor(DummyVecEnv([make(i) for i in range(N_ENVS)])), norm_obs=False, norm_reward=True,
                       gamma=ZOO_SETTINGS["gamma"])
    vec.seed(args.seed)
    model = PPO("MlpPolicy", vec, seed=args.seed, device="cpu", verbose=0, **ZOO_SETTINGS)
    obs_all = torch.as_tensor(table)
    curve, start = [], time.time()

    def evaluate(t: int) -> None:
        with torch.no_grad():
            probs = model.policy.get_distribution(obs_all).distribution.probs.numpy().astype(np.float64)
        greedy = np.eye(probs.shape[1])[probs.argmax(1)]
        r_s, g_s = model_k.evaluate(probs)
        r_g, g_g = model_k.evaluate(greedy)
        curve.append({"timesteps": t, "return_greedy": r_g, "goal_greedy": g_g, "return_sampled": r_s,
                      "goal_sampled": g_s, "wall_seconds": round(time.time() - start, 1)})
        with (args.out / "curve.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(curve[0]))
            writer.writeheader()
            writer.writerows(curve)

    class Curve(BaseCallback):
        def _on_step(self) -> bool:
            return True

        def _on_rollout_start(self) -> None:
            if self.num_timesteps - curve[-1]["timesteps"] >= args.eval_every:
                evaluate(self.num_timesteps)

    evaluate(0)
    model.learn(args.timesteps, callback=Curve(), progress_bar=False)
    evaluate(model.num_timesteps)
    best = max(curve, key=lambda r: r["goal_greedy"])
    result = {"suite": args.suite, "task": args.task, "seed": args.seed, "settings": ZOO_SETTINGS, "n_envs": N_ENVS,
              "final": curve[-1], "best_greedy_checkpoint": best, "seconds": round(time.time() - start, 1)}
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    model.save(args.out / "model.zip")
    print(f"{args.suite} {args.task} seed {args.seed}: final greedy goal {curve[-1]['goal_greedy']:.3f} "
          f"(return {curve[-1]['return_greedy']:.1f}), sampled {curve[-1]['goal_sampled']:.3f}; "
          f"best greedy {best['goal_greedy']:.3f} at {best['timesteps']}; {result['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
