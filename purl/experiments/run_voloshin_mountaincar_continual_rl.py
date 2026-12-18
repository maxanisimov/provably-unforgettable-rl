#!/usr/bin/env python3
"""Vanilla PPO or discrete SAC fine-tuned sequentially on the continual MountainCar FORGETTING_SEQUENCE.

    python run_voloshin_mountaincar_continual_rl.py --algo sac --setup --run-dir <dir>   # create a run
    python run_voloshin_mountaincar_continual_rl.py --algo sac --seed 0 --run-dir <dir>  # one worker
    python run_voloshin_mountaincar_continual_rl.py --report <dir>                       # aggregate a run
    python run_voloshin_mountaincar_continual_rl.py --compare <dir> <dir> --compare-out <dir>

One agent trains on right_flag, then left_hill, then valley_park
(purl/discrete_state_envs/mountain_car/continual_tasks.py), keeping its
weights and optimiser state between tasks. Nothing restrains it: no penalty,
replay or constraint. The observation is the (position bin, velocity bin) pair
scaled to [0, 1], followed by a one-hot task id (``--task-input onehot``, the
default) or nothing (``none``).

Both algorithms use the settings of run_voloshin_mountaincar_rl.py, the
repository's earlier single-task Voloshin MountainCar runs:

- ``ppo``: SB3 PPO, lr 1e-3, n_steps 1024, batch 128, 10 epochs, gamma 0.99,
  GAE 0.95, clip 0.2, no entropy bonus, 2 x 64 tanh actor and critic.
- ``sac``: that runner's ``DiscreteSAC`` (Christodoulou 2019), imported unchanged:
  lr 3e-4, batch 256, tau 0.005, gamma 0.99, one gradient step per environment
  step, target entropy 0.89 log 3, 2 x 64 ReLU actor and twin critics. The
  replay buffer is emptied at every task switch, because replaying old tasks
  would itself counter forgetting. Each task then starts like a fresh SAC run:
  10,000 uniform-random steps before updates resume. The weights, the entropy
  temperature and the Adam states carry over.

``--method certified`` (SAC only) adds certified performance retention
(``mountaincar_certified_retention.py``, the FrozenLake pipeline's PPO-PGD method on
MountainCar's exact kernels). After task j a box B_j of actor parameters is
certified around theta_j, inside C_{j-1}: every greedy policy in it keeps task j's
return >= -H + rho (J_j(theta_j) + H). Later tasks train exactly as the baseline,
except that the actor is clamped into C_j = B_1 ∩ ... ∩ B_j after every SAC update
(projected gradient descent). The critics are not constrained. With ``--certificate-model confidence``
nothing uses the exact kernels (as run_discrete_continual_rl.py): after task j the actor's softmax at
``--cert-temperature`` is rolled out in task j for ``--cert-transitions`` transitions (saved as
``data_<task>.npz``), a confidence set of the transitions, reward, goal set and start distribution is learned
from them (``certified_crl.confidence.ConfidenceModel``, delta 0.01 per task), the guarantee is rho times the
certified lower value of the actor under that set, and the box is grown on the data's count-based estimate and
certified against the set (``certify_task_confidence``). The exact kernels then only report achieved returns.
With ``--certificate-model data`` (``mountaincar_data_only_retention.py``) neither a model nor a confidence set is
used: the deployed policy softmax(f / ``--data-temperature``) is rolled out for ``--data-episodes`` episodes in task j,
and a box-uniform importance-weight bound with empirical Bernstein (delta ``--data-delta`` per task, union bound over a
fixed scale grid) certifies a relative box B_j around theta_j; the guarantee covers the deployed stochastic policy.

``--method lwf`` and ``--method clear`` (SAC only) are the LwF and CLEAR baselines of
``mountaincar_continual_baselines.py``: distillation of the previous actor on
current-task states under old task ids, and reservoir replay of earlier tasks with
behavioural cloning. ``--method ewc|si|mas|pc|pnc|gem|agem`` (SAC only) are the EWC, SI, MAS,
Policy Consolidation (adapted to SAC) and Progress & Compress baselines of
``control_crl_baselines.py``; ``--method single|pnn|packnet`` (SAC only) give each task its own parameters
(single-task networks, Progressive Neural Networks, PackNet; ``isolation_baselines.py``).

Training budget (``--steps-per-task``): one value for every task, or one per task. The SAC default is the
per-task budget SAC_STEPS_PER_TASK (300k / 200k / 640k steps): from the 10-seed, 1M-step SAC runs of every method
(2026-11-12), the smoothed mean learning curve of each task's own stage stays within 5% of the task's return range
(optimum minus worst) of its final plateau from about 125k steps on right_flag (310k with Policy Consolidation),
125k on left_hill and 310-620k on valley_park; the budgets round the slowest method up to a multiple of 20,480
(the evaluation interval) and 1,024. PPO keeps 1,000,448 steps per task (it learns far more slowly).

Every checkpoint is evaluated exactly, with no sampling noise. The policy's action
probabilities in all 1,024 states, given each task's id, are pushed through that
task's exact kernel (exact_transitions.py) for the 200-step return and the goal
probability. This is done for the sampled policy and for its greedy version.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ccl-voloshin-mountaincar-matplotlib")
os.environ.setdefault("MPLBACKEND", "Agg")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

from purl.discrete_state_envs.mountain_car import continual_tasks  # noqa: E402
from purl.discrete_state_envs.mountain_car.exact_transitions import (  # noqa: E402
    exact_transition_matrix,
)

from purl.experiments import run_voloshin_mountaincar_rl as single_task  # noqa: E402  (DiscreteSAC and its settings)
from purl.experiments import mountaincar_certified_retention as certified_retention  # noqa: E402
from purl.experiments import mountaincar_data_only_retention as data_retention  # noqa: E402
from purl.experiments import mountaincar_continual_baselines as baselines  # noqa: E402
from purl.experiments import control_crl_baselines as control  # noqa: E402
from purl.experiments import isolation_baselines as isolation  # noqa: E402
from purl.experiments import multitask_joint as multitask  # noqa: E402

ENV_DIR = REPO / "purl/discrete_state_envs/mountain_car"
SOURCE_FILES = (
    Path(__file__).resolve(),
    Path(single_task.__file__).resolve(),
    Path(certified_retention.__file__).resolve(),
    Path(data_retention.__file__).resolve(),
    Path(baselines.__file__).resolve(),
    Path(control.__file__).resolve(),
    Path(isolation.__file__).resolve(),
    Path(multitask.__file__).resolve(),
    Path(__file__).resolve().parent / "ppo_continual_baselines.py",  # gem_project, used by control.GemSAC
    REPO / "purl/frozenlake/core/methods/adapt_certified.py",
    *(f for f in sorted((REPO / "purl/certified_crl").glob("*.py")) if not f.name.startswith("test_")),  # the method (purl/certified_crl)
    ENV_DIR / "continual_tasks.py",
    ENV_DIR / "discrete_mountain_car.py",
    ENV_DIR / "exact_transitions.py",
)
# run_voloshin_mountaincar_rl.py ALGO_DEFAULTS["ppo"], with its 2 x 64 tanh architecture.
PPO_SETTINGS = {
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
}
SAC_SETTINGS = dict(single_task.ALGO_DEFAULTS["sac"])
NET_ARCH = [64, 64]
SEQUENCE = continual_tasks.FORGETTING_SEQUENCE
TASK_NAMES = [task.name for task in SEQUENCE]
HORIZON = 200
# Default SAC steps per task (right_flag, left_hill, valley_park): where every method's learning curve has flattened
# (see the module docstring). PPO keeps PPO_STEPS_PER_TASK.
SAC_STEPS_PER_TASK = (307_200, 204_800, 655_360)
PPO_STEPS_PER_TASK = 1_000_448
# Each task's environment seed is drawn from SeedSequence([seed, ENV_SEED_TAG, k]),
# so it never equals the agent's seed.
ENV_SEED_TAG = 4_194_301


def stage_steps(args: argparse.Namespace, k: int) -> int:
    """Training steps of task k: --steps-per-task is one int for every task or a list with one per task."""
    steps = args.steps_per_task
    return steps if isinstance(steps, int) else steps[k]


def steps_text(steps) -> str:
    return f"{steps:,}" if isinstance(steps, int) else " / ".join(f"{s:,}" for s in steps)


def env_seed(seed: int, task_index: int) -> int:
    return int(np.random.SeedSequence([seed, ENV_SEED_TAG, task_index]).generate_state(1)[0])


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------
def feature_table(env, task_index: int, task_input: str) -> np.ndarray:
    """Observation of every state of task ``task_index``, shape (n_states, 2 [+ n_tasks])."""
    i, j = np.divmod(np.arange(env.n_states), env.n_velocity_bins)
    bins = np.stack((i / (env.n_position_bins - 1), j / (env.n_velocity_bins - 1)), axis=1)
    if task_input == "none":
        return bins.astype(np.float32)
    one_hot = np.zeros((env.n_states, len(SEQUENCE)))
    one_hot[:, task_index] = 1.0
    return np.concatenate([bins, one_hot], axis=1).astype(np.float32)


class TaskFeatures(gym.ObservationWrapper):
    """State id -> scaled (position bin, velocity bin), plus the task's one-hot id."""

    def __init__(self, env, task_index: int, task_input: str) -> None:
        super().__init__(env)
        self.table = feature_table(env.unwrapped, task_index, task_input)
        self.observation_space = gym.spaces.Box(0.0, 1.0, (self.table.shape[1],), np.float32)

    def observation(self, observation: int) -> np.ndarray:
        return self.table[observation]


# ---------------------------------------------------------------------------
# Exact evaluation
# ---------------------------------------------------------------------------
class ExactTask:
    def __init__(self, env) -> None:
        self.P = exact_transition_matrix(env)
        self.r = np.where(env.goal_states, 0.0, -1.0)
        self.mu = env.initial_state_distribution()
        self.goal = env.goal_states.copy()

    def evaluate(self, probs: np.ndarray) -> tuple[float, float]:
        """Exact expected 200-step return and goal probability of the stationary ``probs[s, a]``."""
        P_pi = np.einsum("sa,sat->st", probs, self.P)
        V = np.zeros_like(self.r)
        d = self.mu.copy()
        for _ in range(HORIZON):
            V = self.r + P_pi @ V
            d = d @ P_pi
        return float(self.mu @ V), float(d[self.goal].sum())


def ppo_action_probabilities(model, features: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        obs, _ = model.policy.obs_to_tensor(features)
        probs = model.policy.get_distribution(obs).distribution.probs
    return probs.cpu().numpy().astype(np.float64)


def checkpoint_row(policy, exact, timesteps, stage) -> tuple[dict, list[np.ndarray]]:
    """Exact metrics on every task; ``policy(k)`` gives the action probabilities under task k's id."""
    row = {"timesteps": int(timesteps), "stage": stage}
    tables = []
    for k, task in enumerate(exact):
        probs = policy(k)
        tables.append(probs)
        greedy = np.eye(probs.shape[1])[probs.argmax(axis=1)]
        name = TASK_NAMES[k]
        row[f"{name}_return"], row[f"{name}_goal"] = task.evaluate(probs)
        row[f"{name}_return_greedy"], row[f"{name}_goal_greedy"] = task.evaluate(greedy)
    return row, tables


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Recorder:
    """Curve rows, stage-end policy tables and the progress line of one worker."""

    def __init__(self, args: argparse.Namespace, seed_dir: Path, exact: list[ExactTask]) -> None:
        self.args, self.seed_dir, self.exact = args, seed_dir, exact
        self.start = time.time()
        self.curve: list[dict] = []
        self.stages: dict = {}

    def log(self, policy, timesteps: int, stage: str, extra: dict | None = None) -> list[np.ndarray]:
        row, tables = checkpoint_row(policy, self.exact, timesteps, stage)
        row.update(extra or {})
        row["wall_seconds"] = round(time.time() - self.start, 1)
        self.curve.append(row)
        write_csv(self.seed_dir / "curve.csv", self.curve)
        return tables

    def end_stage(self, name: str, tables: list[np.ndarray]) -> None:
        last = self.curve[-1]
        self.stages[name] = {key: value for key, value in last.items() if key != "stage"}
        np.save(self.seed_dir / f"probs_after_{name}.npy", np.stack(tables))
        print(f"seed {self.args.seed} after {name} ({time.time() - self.start:.0f} s): "
              + "  ".join(f"{n} {last[n + '_return']:.1f} ({last[n + '_goal']:.3f})" for n in TASK_NAMES),
              flush=True)

    def finish(self) -> None:
        (self.seed_dir / "stages.json").write_text(json.dumps(self.stages, indent=1))
        (self.seed_dir / "done").write_text(f"{time.time() - self.start:.0f} s\n")


def train_seed(args: argparse.Namespace) -> None:
    import torch

    torch.set_num_threads(1)
    seed_dir = args.run_dir / f"seed_{args.seed}"
    seed_dir.mkdir(parents=True, exist_ok=False)
    envs = continual_tasks.make_task_sequence(SEQUENCE)
    recorder = Recorder(args, seed_dir, [ExactTask(env) for env in envs])
    (train_ppo if args.algo == "ppo" else train_sac)(args, seed_dir, envs, recorder)
    recorder.finish()


def train_ppo(args: argparse.Namespace, seed_dir: Path, envs, recorder: Recorder) -> None:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    def vec_env(k: int) -> DummyVecEnv:
        def build():
            env = continual_tasks.ContinualMountainCarEnv(SEQUENCE[k])
            env = TaskFeatures(env, k, args.task_input)
            return Monitor(env, str(seed_dir / f"training_{TASK_NAMES[k]}.monitor.csv"), info_keywords=("is_success",))

        vec = DummyVecEnv([build])
        vec.seed(env_seed(args.seed, k))
        return vec

    model = PPO(
        "MlpPolicy",
        vec_env(0),
        seed=args.seed,
        device="cpu",
        verbose=0,
        policy_kwargs={"net_arch": NET_ARCH, "activation_fn": torch.nn.Tanh},
        **PPO_SETTINGS,
    )
    features = [feature_table(env, k, args.task_input) for k, env in enumerate(envs)]

    def log(stage: str) -> list[np.ndarray]:
        policy = lambda k: ppo_action_probabilities(model, features[k])  # noqa: E731
        return recorder.log(policy, model.num_timesteps, stage)

    class CurveCallback(BaseCallback):
        def __init__(self, stage: str) -> None:
            super().__init__()
            self.stage = stage

        def _on_step(self) -> bool:
            return True

        def _on_rollout_start(self) -> None:
            # The policy changes only in train(), between rollouts.
            if self.num_timesteps - recorder.curve[-1]["timesteps"] >= args.eval_every:
                log(self.stage)

    log("init")
    for k, name in enumerate(TASK_NAMES):
        if k:
            model.set_env(vec_env(k))  # force_reset: the next task starts a fresh episode
        model.learn(stage_steps(args, k), callback=CurveCallback(name), reset_num_timesteps=False, progress_bar=False)
        tables = log(f"end_{name}")
        model.save(seed_dir / f"model_after_{name}.zip")
        recorder.end_stage(name, tables)


def train_sac(args: argparse.Namespace, seed_dir: Path, envs, recorder: Recorder) -> None:
    """run_voloshin_mountaincar_rl.train_sac, task after task, with the buffer emptied at each switch."""
    import torch
    from stable_baselines3.common.monitor import Monitor

    cfg = SAC_SETTINGS
    agent_args = argparse.Namespace(seed=args.seed, n_hidden=len(NET_ARCH), hidden_dim=NET_ARCH[0], **cfg)
    n_states = envs[0].n_states
    # The agent indexes a fixed feature table; row k * n_states + s is state s under task k's id.
    features = np.concatenate([feature_table(env, k, args.task_input) for k, env in enumerate(envs)])
    agent = single_task.DiscreteSAC(agent_args, features, envs[0].n_actions)

    def policy(k: int) -> np.ndarray:
        return agent.action_probabilities()[k * n_states:(k + 1) * n_states]

    def diagnostics() -> dict:
        return {"alpha": agent.alpha()}

    if args.method == "multitask":  # one SAC learner on all tasks at once (multitask_joint.py)
        return multitask.train_sac_joint(
            agent=agent, names=TASK_NAMES, n_states=n_states, n_actions=envs[0].n_actions,
            make_env=lambda k: Monitor(continual_tasks.ContinualMountainCarEnv(SEQUENCE[k]),
                                       filename=str(seed_dir / f"training_{TASK_NAMES[k]}.monitor.csv"),
                                       info_keywords=("is_success",)),
            steps=[stage_steps(args, k) for k in range(len(TASK_NAMES))], cfg=cfg, seed=args.seed,
            env_seed=lambda k: env_seed(args.seed, k), recorder=recorder, policy=policy, diagnostics=diagnostics,
            eval_every=args.eval_every, seed_dir=seed_dir)

    capacity = min(cfg["buffer_size"], max(stage_steps(args, k) for k in range(len(TASK_NAMES))))
    states = np.zeros(capacity, dtype=np.int64)
    actions = np.zeros(capacity, dtype=np.int64)
    rewards = np.zeros(capacity, dtype=np.float32)
    next_states = np.zeros(capacity, dtype=np.int64)
    terminated_flags = np.zeros(capacity, dtype=np.float32)
    action_rng = np.random.default_rng(np.random.SeedSequence([single_task.ACTION_SEED_TAG, args.seed, 2]))
    batch_rng = np.random.default_rng(np.random.SeedSequence([single_task.ACTION_SEED_TAG, args.seed, 3]))

    certify = args.method == "certified"
    region32 = None  # C_j as float32 (lower, upper) lists; None = unconstrained
    certificates: list[dict] = []  # per certified task: its index, guarantee and the region after it
    if certify and args.certificate_model != "data":
        task_models = [certified_retention.mountain_car_task_model(env, HORIZON) for env in envs]
        task_inputs = [torch.as_tensor(features[k * n_states:(k + 1) * n_states]).double()[m.live]
                       for k, m in enumerate(task_models)]
        conf_models: dict = {}

    def clamp_actor() -> None:
        with torch.no_grad():
            for parameter, lower, upper in zip(agent.actor.parameters(), *region32):
                parameter.clamp_(lower, upper)

    lwf = clear = None
    method = control.make_sac_method(  # P&C's progress length is reset per task below
        argparse.Namespace(**{**vars(args), "steps_per_task": stage_steps(args, 0)}), agent,
        seed_dir / "continual_method.json") or isolation.make_sac_method(
        args, agent, len(TASK_NAMES), seed_dir / "continual_method.json")
    if args.method == "pnc" or args.method in isolation.METHODS:
        def policy(k: int) -> np.ndarray:  # noqa: F811  (the knowledge base, or the active column while it progresses)
            probs = method.probs(agent.features[k * n_states:(k + 1) * n_states], k)
            if args.method in isolation.METHODS:  # renormalised as DiscreteSAC.action_probabilities (plain SAC)
                probs = probs / probs.sum(axis=1, keepdims=True)
            return probs
    if args.method == "lwf":
        lwf = baselines.LwF(agent, n_states, args.lwf_lambda, args.lwf_temperature)
    if args.method == "clear":
        clear = baselines.ClearMemory(
            args.clear_memory, envs[0].n_actions,
            np.random.default_rng(np.random.SeedSequence([single_task.ACTION_SEED_TAG, args.seed, 4])))
        recorded = {key: np.zeros((capacity, envs[0].n_actions), dtype=np.float32) for key in ("probs", "q1", "q2")}
        n_current = int(round(cfg["batch_size"] * (1.0 - args.clear_replay_fraction)))

    recorder.log(policy, 0, "init", diagnostics())
    total = 0
    for k, name in enumerate(TASK_NAMES):
        env = Monitor(
            continual_tasks.ContinualMountainCarEnv(SEQUENCE[k]),
            filename=str(seed_dir / f"training_{name}.monitor.csv"),
            info_keywords=("is_success",),
        )
        offset = k * n_states
        state, _ = env.reset(seed=env_seed(args.seed, k))
        size = 0  # the replay buffer starts empty on every task
        if lwf is not None:
            lwf.start_task(k)
        steps = stage_steps(args, k)
        cap = min(cfg["buffer_size"], steps)  # this task's replay ring (equals `capacity` with one budget)
        if method is not None:
            if hasattr(method, "task_steps"):
                method.task_steps = steps
            if args.method == "pnc":
                method.n_progress = int(round(args.pnc_progress_fraction * steps))
            method.start_task(k)
        for t in range(1, steps + 1):
            if t <= cfg["learning_starts"]:
                action = int(action_rng.integers(env.action_space.n))
            else:
                with torch.no_grad():
                    probs = torch.softmax(agent.logits(offset + state), dim=0)
                cumulative = np.cumsum(probs.numpy().astype(np.float64))
                action = int(min(np.searchsorted(cumulative, action_rng.random(), side="right"), 2))
            if clear is not None:  # CLEAR records the network's outputs at collection time (no random draws)
                with torch.no_grad():
                    obs = agent.features[offset + state]
                    recorded["probs"][(t - 1) % cap] = torch.softmax(agent.logits(offset + state), dim=0).numpy()
                    recorded["q1"][(t - 1) % cap] = agent.q1(obs).numpy()
                    recorded["q2"][(t - 1) % cap] = agent.q2(obs).numpy()
            next_state, reward, terminated, truncated, _ = env.step(action)
            slot = (t - 1) % cap
            states[slot], actions[slot], rewards[slot] = offset + state, action, reward
            next_states[slot], terminated_flags[slot] = offset + next_state, float(terminated)
            size = min(size + 1, cap)
            state = next_state
            if terminated or truncated:
                state, _ = env.reset()
            if t > cfg["learning_starts"] and t % cfg["train_freq"] == 0:
                for _ in range(cfg["gradient_steps"]):
                    if clear is not None and clear.size:  # half new, half replayed from earlier tasks
                        index = batch_rng.integers(0, size, n_current)
                        mem = clear.sample(batch_rng, cfg["batch_size"] - n_current)
                        critic_extra, actor_extra = baselines.clear_extras(
                            n_current, mem, args.clear_policy_cloning, args.clear_value_cloning)
                        baselines.sac_update(
                            agent, np.concatenate([states[index], mem["states"]]),
                            np.concatenate([actions[index], mem["actions"]]),
                            np.concatenate([rewards[index], mem["rewards"]]),
                            np.concatenate([next_states[index], mem["next_states"]]),
                            np.concatenate([terminated_flags[index], mem["terminated"]]),
                            critic_extra=critic_extra, actor_extra=actor_extra)
                        continue
                    index = batch_rng.integers(0, size, cfg["batch_size"])
                    if lwf is not None and lwf.old_tasks:
                        baselines.sac_update(agent, states[index], actions[index], rewards[index],
                                             next_states[index], terminated_flags[index],
                                             actor_extra=lwf.actor_extra(states[index]))
                    elif method is not None:
                        method.update(t, states[index], actions[index], rewards[index], next_states[index],
                                      terminated_flags[index])
                    else:
                        agent.update(states[index], actions[index], rewards[index], next_states[index],
                                     terminated_flags[index])
                    if region32 is not None:
                        clamp_actor()  # PGD: project the actor onto the certified region
            total += 1
            if total % args.eval_every == 0 and t < steps:
                recorder.log(policy, total, name, diagnostics())
        env.close()
        if method is not None:
            method.end_task(k, states[:size])
        if clear is not None and k < len(TASK_NAMES) - 1:  # the finished task's transitions join the memory
            order = (np.arange(size) + (steps % cap if steps > cap else 0)) % cap
            clear.add_stream({"states": states[order], "actions": actions[order], "rewards": rewards[order],
                              "next_states": next_states[order], "terminated": terminated_flags[order],
                              **{key: value[order] for key, value in recorded.items()}})
            counts = np.bincount(clear.fields["states"][:clear.size] // n_states, minlength=len(TASK_NAMES))
            print(f"seed {args.seed}: CLEAR memory {clear.size:,} transitions, per task {counts.tolist()}", flush=True)
        tables = recorder.log(policy, total, f"end_{name}", diagnostics())
        torch.save(agent.state_dict(), seed_dir / f"model_after_{name}.pt")
        recorder.end_stage(name, tables)
        if certify and args.certificate_model == "data":
            data_retention.certify_stage(k, agent.actor, region32, certificates, recorder.exact, features, n_states,
                                         TASK_NAMES, HORIZON, seed_dir, args)
            region32 = certificates[-1]["region32"] if certificates else region32
        elif certify:
            certify_stage(k, agent.actor, region32, certificates, task_models, task_inputs, seed_dir, args,
                          features=features, conf_models=conf_models)
            region32 = certificates[-1]["region32"] if certificates else region32


def confidence_model(k, actor, model, table, seed_dir, name, args):
    """Roll out the actor's softmax at --cert-temperature in task k (the exact kernel only samples transitions, as the
    environment would), save the counts and episode starts, and learn the task's confidence model from them."""
    import torch
    from purl.certified_crl.confidence import ConfidenceModel, Kernel

    start = time.time()
    with torch.no_grad():
        logits = actor(torch.as_tensor(table, dtype=torch.float32)).double()
    probs = torch.softmax(logits / args.cert_temperature, dim=1).numpy()
    kernel = Kernel(model)
    [(counts, starts)] = kernel.collect(probs, [args.cert_transitions], seed=1000 * args.seed + k,
                                        streams=args.cert_streams, with_starts=True)
    np.savez_compressed(seed_dir / f"data_{name}.npz", counts=counts, starts=starts)
    conf = ConfidenceModel(model, kernel, counts, starts, args.cert_window)
    print(f"seed {args.seed}: {args.cert_transitions:,} transitions in {name} at temperature {args.cert_temperature:g} "
          f"({conf.stats['n_starts']:,} episodes, {conf.stats['visited_pairs']:,} pairs visited, "
          f"{conf.stats['goals_seen']} goal states seen; {time.time() - start:.0f} s)", flush=True)
    return conf


def certify_stage(k, actor, region32, certificates, task_models, task_inputs, seed_dir, args, features=None,
                  conf_models=None) -> None:
    """After task k: check every earlier guarantee at the actor, then certify task k inside C_{k-1} (except after the
    last task) and re-certify every task so far on the new region C_k. Appends to `certificates`; writes
    certificates.json. With --certificate-model confidence, `features` (all states of every task) and the dict
    `conf_models` (filled here, one ConfidenceModel per finished task) are required; the exact models then only report
    achieved returns."""
    import torch

    stage = {"after_task": TASK_NAMES[k], "earlier_tasks": []}
    confidence = args.certificate_model == "confidence"
    if confidence:
        n = task_models[k].n_states
        conf_models[k] = confidence_model(k, actor, task_models[k], features[k * n:(k + 1) * n], seed_dir,
                                          TASK_NAMES[k], args)
        stage["data"] = conf_models[k].stats

        def conf_inputs(c):
            n_c = task_models[c].n_states
            return torch.as_tensor(features[c * n_c:(c + 1) * n_c]).double()[conf_models[c].live]
    if region32 is not None:
        stage["actor_inside_region"] = certified_retention.inside(actor, region32)
        if not stage["actor_inside_region"]:
            raise RuntimeError("The actor left the certified region.")
    with torch.no_grad():
        for c in certificates:  # every earlier guarantee, at the deployed float32 greedy policy
            m, x = task_models[c["task"]], task_inputs[c["task"]]
            greedy = torch.nn.functional.one_hot(actor(x.float()).argmax(-1), m.n_actions)
            achieved = m.policy_return(greedy)
            allowed = certified_retention.greedy_allowed(*([t.double() for t in b] for b in region32), x)
            stage["earlier_tasks"].append({
                "task": TASK_NAMES[c["task"]], "guaranteed": c["guaranteed"], "achieved_greedy_return": achieved,
                "holds": achieved >= c["guaranteed"] - 1e-9,
                "deployment": certified_retention.float32_deployment_check(actor, allowed, x)})
    if k < len(TASK_NAMES) - 1:
        outer = None if region32 is None else tuple([t.double() for t in b] for b in region32)
        cfg = {"box_growth": "icn"} if args.box_growth == "icn" else None
        if confidence:
            out = certified_retention.certify_task_confidence(actor, conf_models[k], conf_inputs(k),
                                                              args.retain_fraction, outer=outer, cfg=cfg)
        else:
            out = certified_retention.certify_task(actor, task_models[k], task_inputs[k], args.retain_fraction,
                                                   outer=outer, cfg=cfg)
        new_region = certified_retention.intersect(region32, (out["lower32"], out["upper32"]))
        stage["certificate"] = out["record"]
        stage["region_certificates"] = []
        for c in [*certificates, {"task": k, "guaranteed": out["guaranteed"]}]:
            t = c["task"]
            if confidence:
                value = certified_retention.region_certificate(new_region, conf_models[t], conf_inputs(t))
            else:
                value = certified_retention.region_certificate(new_region, task_models[t], task_inputs[t])
            if value < c["guaranteed"] - 1e-9:
                raise RuntimeError(f"Region C_{k + 1} fails the certificate of task {TASK_NAMES[t]}.")
            entry = {"task": TASK_NAMES[t], "guaranteed": c["guaranteed"], "certified": value}
            if confidence:  # reporting only: the region's value on the exact model
                entry["exact_model_value"] = certified_retention.region_certificate(new_region, task_models[t],
                                                                                    task_inputs[t])
            stage["region_certificates"].append(entry)
        widths = torch.cat([(u - l).flatten().double() for l, u in zip(*new_region)])
        finite = widths[torch.isfinite(widths)]
        stage["region"] = {"geometric_mean_width": float(finite.clamp_min(1e-300).log().mean().exp()),
                           "median_width": float(finite.median()), "unbounded": int((~torch.isfinite(widths)).sum())}
        certificates.append({"task": k, "guaranteed": out["guaranteed"], "region32": new_region})
        torch.save({"lower": new_region[0], "upper": new_region[1]}, seed_dir / f"region_after_{TASK_NAMES[k]}.pt")
        print(f"seed {args.seed}: region C_{k + 1} certified for "
              + ", ".join(f"{r['task']} >= {r['guaranteed']:.2f} ({r['certified']:.2f})"
                          for r in stage["region_certificates"]), flush=True)
    path = seed_dir / "certificates.json"
    history = json.loads(path.read_text()) if path.exists() else []
    path.write_text(json.dumps([*history, stage], indent=1, default=float))


# ---------------------------------------------------------------------------
# Run setup and report
# ---------------------------------------------------------------------------
def method_settings(args: argparse.Namespace) -> dict | None:
    if args.method == "certified" and args.certificate_model == "data":
        return {"certificate_model": "data", "data_episodes": args.data_episodes,
                "data_temperature": args.data_temperature, "data_delta": args.data_delta,
                "scales": "1e-5 * 2^(i/4), i = 0..80", "box": "relative, r = max(|theta|, 1e-3)"}
    if args.method == "certified" and args.certificate_model == "confidence":
        from purl.certified_crl.confidence import DELTA_SPLIT
        from purl.certified_crl.retention import CONFIDENCE_SHRINK_STEPS

        return {**({"box_growth": "icn"} if args.box_growth == "icn" else {}), "certificate_model": "confidence",
                "cert_transitions": args.cert_transitions, "cert_temperature": args.cert_temperature,
                "cert_streams": args.cert_streams, "cert_window": args.cert_window, "delta_split": DELTA_SPLIT,
                "shrink_steps": CONFIDENCE_SHRINK_STEPS}
    if args.method == "certified" and args.box_growth == "icn":  # exact-model runs keep their earlier settings
        return {"box_growth": "icn"}
    if args.method == "lwf":
        return {key: getattr(args, key) for key in baselines.LWF_DEFAULTS}
    if args.method == "clear":
        return {key: getattr(args, key) for key in baselines.CLEAR_DEFAULTS}
    if args.method in control.METHODS:
        return control.method_settings(args, args.algo)
    if args.method in isolation.METHODS:
        return isolation.method_settings(args)
    if args.method == "multitask":
        return multitask.method_settings()
    return None


def write_config(args: argparse.Namespace) -> None:
    args.run_dir.mkdir(parents=True, exist_ok=False)
    source = args.run_dir / "source"
    source.mkdir()
    for path in SOURCE_FILES:
        shutil.copy2(path, source / path.name)
    packages = ("stable_baselines3", "torch", "gymnasium", "numpy")
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv,
        "sequence": TASK_NAMES,
        "tasks": [{k: v for k, v in vars(task).items()} for task in SEQUENCE],
        "task_input": args.task_input,
        "steps_per_task": args.steps_per_task,
        "eval_every": args.eval_every,
        "seeds": args.seeds,
        "algo": args.algo,
        "method": args.method,
        "retain_fraction": args.retain_fraction,
        "method_settings": method_settings(args),
        "certificate_box_settings": certified_retention.BOX_SETTINGS if args.method == "certified" else None,
        "hyperparameters": PPO_SETTINGS if args.algo == "ppo" else SAC_SETTINGS,
        "net_arch": NET_ARCH,
        "activation": "tanh" if args.algo == "ppo" else "relu",
        "replay_buffer": None if args.algo == "ppo" else "emptied at every task switch; 10k random warm-up per task",
        "horizon": HORIZON,
        "env_seed": "SeedSequence([seed, %d, task_index]).generate_state(1)[0]" % ENV_SEED_TAG,
        "sha256": {path.name: sha256(path) for path in SOURCE_FILES},
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
    }
    (args.run_dir / "config.json").write_text(json.dumps(config, indent=1, default=str))


def read_curve(path: Path) -> list[dict]:
    with path.open() as handle:
        return [
            {key: (value if key == "stage" else float(value)) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def mean_2se(values) -> str:
    values = np.asarray(values, dtype=np.float64)
    se = values.std(ddof=1) / np.sqrt(values.size) if values.size > 1 else 0.0
    return f"{values.mean():.2f} ± {2 * se:.2f}"


# Categorical slots 1-3 of the dataviz reference palette (validated all-pairs, light surface).
TASK_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
INK, MUTED, DIVIDER, GRID, SURFACE = "#0b0b0b", "#52514e", "#a9a8a3", "#e4e3df", "#fcfcfb"


def plot(run_dir: Path, curves: dict[int, list[dict]], names: list[str], optimum: dict, greedy: bool) -> None:
    """Exact goal probability and return on every task over training, sampled or greedy policy."""
    import matplotlib.pyplot as plt

    config = json.loads((run_dir / "config.json").read_text())
    algo = config.get("algo", "ppo")
    suffix = "_greedy" if greedy else ""

    seeds = sorted(curves)
    steps = np.array([r["timesteps"] for r in curves[seeds[0]]]) / 1e6
    boundaries = [r["timesteps"] / 1e6 for r in curves[seeds[0]] if r["stage"].startswith("end_")]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, facecolor=SURFACE)
    for ax, metric, label in ((axes[0], "goal", "Goal probability"), (axes[1], "return", "Return (200 steps)")):
        ax.set_facecolor(SURFACE)
        for k, name in enumerate(names):
            values = np.array([[r[f"{name}_{metric}{suffix}"] for r in curves[s]] for s in seeds])
            for row in values:
                ax.plot(steps, row, color=TASK_COLORS[k], lw=0.8, alpha=0.22, solid_capstyle="round")
            ax.plot(steps, values.mean(axis=0), color=TASK_COLORS[k], lw=2, solid_capstyle="round",
                    solid_joinstyle="round", label=name)
            if metric == "return":
                ax.axhline(optimum[name], color=TASK_COLORS[k], lw=1, ls=(0, (2, 3)), alpha=0.8)
        for x in boundaries[:-1]:
            ax.axvline(x, color=DIVIDER, lw=1)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.set_ylabel(label, color=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED)
    axes[0].set_ylim(-0.02, 1.02)
    axes[1].set_ylim(-202, -55)
    starts = [0.0] + boundaries[:-1]
    for k, (a, b) in enumerate(zip(starts, boundaries)):
        axes[0].text((a + b) / 2, 1.06, f"training on {names[k]}", ha="center", va="bottom",
                     color=INK, fontsize=10, transform=axes[0].get_xaxis_transform())
    axes[1].set_xlabel(f"{algo.upper()} environment steps (millions)", color=INK)
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, title="evaluated on",
                   labelcolor=INK)
    (optimum_key,) = axes[1].plot([], [], color=MUTED, lw=1, ls=(0, (2, 3)), label="planning optimum\n(task's colour)")
    axes[1].legend(handles=[optimum_key], loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, labelcolor=INK)
    fig.suptitle(
        f"Sequential {algo.upper()}, task input {config['task_input']}: exact evaluation, "
        f"{'greedy' if greedy else 'sampled'} policy, {len(seeds)} seeds (thin) and mean (thick)",
        color=INK, fontsize=11, y=0.995,
    )
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(run_dir / f"forgetting_curves{suffix}.{extension}", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def report(run_dir: Path) -> None:
    config = json.loads((run_dir / "config.json").read_text())
    seeds = sorted(int(p.name.split("_")[1]) for p in run_dir.glob("seed_*") if (p / "done").exists())
    curves = {s: read_curve(run_dir / f"seed_{s}" / "curve.csv") for s in seeds}
    names = config["sequence"]
    optimum = {}
    envs = continual_tasks.make_task_sequence(SEQUENCE)
    M = continual_tasks.transfer_matrix(envs)
    for k, name in enumerate(names):
        optimum[name] = M[k, k]
    algo = config.get("algo", "ppo").upper()
    if config.get("method") == "certified":
        algo += f" + certified retention (rho {config['retain_fraction']:g})"
    elif config.get("method") in ("lwf", "clear"):
        algo += f" + {config['method'].upper() if config['method'] == 'clear' else 'LwF'} {config['method_settings']}"
    elif config.get("method") in control.METHODS:
        algo = control.label(config["method"], config["method_settings"], algo)
    elif config.get("method") in isolation.METHODS:
        algo = isolation.label(config["method"], algo)
    elif config.get("method") == "multitask":
        algo = multitask.label(algo)
    lines = [
        f"# Sequential {algo} on the continual MountainCar forgetting sequence",
        "",
        f"Run `{run_dir.name}`: {len(seeds)} seeds; task input `{config['task_input']}`; "
        f"{steps_text(config['steps_per_task'])} {algo} steps per task, in the order {' → '.join(names)}. "
        "Exact evaluation on every task, mean ± 2 SE over seeds.",
        "",
    ]
    for suffix, label in (("", "sampled policy (τ = 1)"), ("_greedy", "greedy policy")):
        lines += [f"## Return (goal probability), {label}", "",
                  "| After training on ↓ | " + " | ".join(names) + " |",
                  "| --- |" + " ---: |" * len(names)]
        for stage in ["init"] + [f"end_{n}" for n in names]:
            rows = [next(r for r in curves[s] if r["stage"] == stage) for s in seeds]
            cells = [
                f"{mean_2se([r[f'{n}_return{suffix}'] for r in rows])} "
                f"({np.mean([r[f'{n}_goal{suffix}'] for r in rows]):.3f})"
                for n in names
            ]
            lines.append(f"| {stage.removeprefix('end_')} | " + " | ".join(cells) + " |")
        lines.append("| planning optimum | " + " | ".join(f"{optimum[n]:.2f}" for n in names) + " |")
        lines.append("")
    # Forgetting of task j: its goal probability at the end of its own stage against the end of the run.
    summary = {"seeds": seeds, "per_seed": {}}
    ends = {s: {r["stage"].removeprefix("end_"): r for r in curves[s] if r["stage"].startswith("end_")} for s in seeds}
    for suffix, label in (("", "sampled"), ("_greedy", "greedy")):
        lines += [f"## Per seed: goal probability of the {label} policy at the end of each stage", "",
                  "| Seed | " + " | ".join(f"{n} after {m}" for i, n in enumerate(names) for m in names[i:]) + " |",
                  "| --- |" + " ---: |" * sum(len(names) - i for i in range(len(names)))]
        for s in seeds:
            cells = [f"{ends[s][m][f'{n}_goal{suffix}']:.3f}" for i, n in enumerate(names) for m in names[i:]]
            lines.append(f"| {s} | " + " | ".join(cells) + " |")
        lines.append("")
    for s in seeds:
        end = ends[s]
        summary["per_seed"][s] = {m: {n: {"return": end[m][f"{n}_return"], "goal": end[m][f"{n}_goal"],
                                          "return_greedy": end[m][f"{n}_return_greedy"],
                                          "goal_greedy": end[m][f"{n}_goal_greedy"]} for n in names}
                                  for m in names}
    lines += ["![Forgetting curves, sampled policy](forgetting_curves.png)", "",
              "![Forgetting curves, greedy policy](forgetting_curves_greedy.png)", ""]
    g = guarantee_lines(run_dir)
    if g:
        lines += [f"## Certified retention (rho {config['retain_fraction']:g}): guarantees at the final actor", "", *g]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    for greedy in (False, True):
        plot(run_dir, curves, names, optimum, greedy)
    print("\n".join(lines))


def continual_metrics(run_dir: Path, suffix: str) -> dict[str, np.ndarray]:
    """Goal probabilities at the stage ends, shape (seeds, stage, task), and the usual summaries."""
    per_seed = json.loads((run_dir / "summary.json").read_text())["per_seed"]
    names = TASK_NAMES
    G = np.array([[[per_seed[s][m][n][f"goal{suffix}"] for n in names] for m in names] for s in per_seed])
    own = np.stack([G[:, k, k] for k in range(len(names))], axis=1)
    final = G[:, -1, :]
    return {
        "own": own,  # each task at the end of its own stage
        "first_after_second": G[:, 1, 0],
        "final": final,
        "final_average": final.mean(axis=1),
        "forgetting": own[:, :-1] - final[:, :-1],  # earlier tasks: own stage minus end of run
    }


def guarantee_lines(run_dir: Path) -> list[str]:
    """Certified runs: each task's guaranteed return against its greedy return at the end of the run, per seed."""
    seeds = sorted(int(p.name.split("_")[1]) for p in run_dir.glob("seed_*") if (p / "certificates.json").exists()
                   and (p / "done").exists())
    if not seeds:
        return []
    rows = {}
    for s in seeds:
        stages = json.loads((run_dir / f"seed_{s}" / "certificates.json").read_text())
        for e in stages[-1].get("earlier_tasks", []):  # checked at the final actor (data-only runs: see certificates.json)
            rows.setdefault(e["task"], []).append((e["guaranteed"], e["achieved_greedy_return"], e["holds"],
                                                   e["deployment"]["float32_greedy_certified"]))
    widths = [[st["region"]["geometric_mean_width"] for st in json.loads(
        (run_dir / f"seed_{s}" / "certificates.json").read_text()) if "region" in st] for s in seeds]
    lines = ["| Task | guaranteed return (mean, range) | greedy return at the end of the run | holds | "
             "float32 greedy action certified |", "| --- | ---: | ---: | ---: | ---: |"]
    for task, values in rows.items():
        g, a, h, d = (np.array(v) for v in zip(*values))
        lines.append(f"| {task} | {g.mean():.1f} ({g.min():.1f} to {g.max():.1f}) | {a.mean():.1f} "
                     f"({a.min():.1f} to {a.max():.1f}) | {int(h.sum())}/{len(h)} | {int(d.sum())}/{len(d)} |")
    lines += ["", "Region geometric-mean width after each certified task (mean over seeds): "
              + ", ".join(f"C_{k + 1} {np.mean([w[k] for w in widths]):.3f}" for k in range(min(map(len, widths)))), ""]
    return lines


def compare(run_dirs: list[Path], out_dir: Path) -> None:
    """Side-by-side table and greedy forgetting curves of finished runs."""
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    def run_label(d: Path) -> str:
        config = json.loads((d / "config.json").read_text())
        label = config.get("algo", "ppo").upper()
        if config.get("method") == "certified":
            label += f" + certified retention (rho {config['retain_fraction']:g})"
        elif config.get("method") == "lwf":
            label += f" + LwF (lambda {config['method_settings']['lwf_lambda']:g})"
        elif config.get("method") == "clear":
            label += " + CLEAR"
        elif config.get("method") in control.METHODS:
            label = control.label(config["method"], config["method_settings"], label)
        elif config.get("method") in isolation.METHODS:
            label = isolation.label(config["method"], label)
        elif config.get("method") == "multitask":
            label = multitask.label(label)
        return label

    labels = [run_label(d) for d in run_dirs]
    names = TASK_NAMES

    def cell(x: np.ndarray) -> str:
        se = x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else 0.0
        return f"{x.mean():.2f} ± {2 * se:.2f}"

    lines = ["# Sequential RL on the continual MountainCar forgetting sequence", "",
             "Goal probability, exact, mean ± 2 SE over seeds. Forgetting = goal at the end of the task's own "
             "stage minus goal at the end of the run.", ""]
    for suffix, label in (("_greedy", "greedy policy"), ("", "sampled policy (τ = 1)")):
        lines += [f"## {label.capitalize()}", "",
                  "| Run | " + " | ".join(f"{n}, own stage" for n in names)
                  + f" | {names[0]} after {names[1]} | " + " | ".join(f"{n}, end of run" for n in names)
                  + " | final average | " + " | ".join(f"forgetting {n}" for n in names[:-1]) + " |",
                  "| --- |" + " ---: |" * (2 * len(names) + len(names) + 1)]
        for label_, d in zip(labels, run_dirs):
            m = continual_metrics(d, suffix)
            cells = [cell(m["own"][:, k]) for k in range(len(names))] + [cell(m["first_after_second"])]
            cells += [cell(m["final"][:, k]) for k in range(len(names))] + [cell(m["final_average"])]
            cells += [cell(m["forgetting"][:, k]) for k in range(len(names) - 1)]
            lines.append(f"| {label_} (`{d.name}`) | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Greedy return at the end of the run", "",
              "| Run | " + " | ".join(names) + " | mean over tasks |", "| --- |" + " ---: |" * (len(names) + 1)]
    for label_, d in zip(labels, run_dirs):
        per_seed = json.loads((d / "summary.json").read_text())["per_seed"]
        R = np.array([[per_seed[s][names[-1]][n]["return_greedy"] for n in names] for s in per_seed])
        lines.append(f"| {label_} | " + " | ".join(cell(R[:, k]) for k in range(len(names))) + f" | {cell(R.mean(1))} |")
    lines.append("")
    for label_, d in zip(labels, run_dirs):
        g = guarantee_lines(d)
        if g:
            lines += [f"## Guarantees: {label_}", "", *g]
    lines += ["![Greedy forgetting curves](comparison_greedy.png)", ""]
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(len(run_dirs), 1, figsize=(9, 3.0 * len(run_dirs) + 0.6), sharex=True,
                             facecolor=SURFACE, squeeze=False)
    for ax, label_, d in zip(axes[:, 0], labels, run_dirs):
        seeds = sorted(int(p.name.split("_")[1]) for p in d.glob("seed_*") if (p / "done").exists())
        curves = {s: read_curve(d / f"seed_{s}" / "curve.csv") for s in seeds}
        steps = np.array([r["timesteps"] for r in curves[seeds[0]]]) / 1e6
        boundaries = [r["timesteps"] / 1e6 for r in curves[seeds[0]] if r["stage"].startswith("end_")]
        ax.set_facecolor(SURFACE)
        for k, name in enumerate(names):
            values = np.array([[r[f"{name}_goal_greedy"] for r in curves[s]] for s in seeds])
            for row in values:
                ax.plot(steps, row, color=TASK_COLORS[k], lw=0.8, alpha=0.18, solid_capstyle="round")
            ax.plot(steps, values.mean(axis=0), color=TASK_COLORS[k], lw=2, solid_capstyle="round",
                    solid_joinstyle="round", label=name)
        for x in boundaries[:-1]:
            ax.axvline(x, color=DIVIDER, lw=1)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel(label_.replace(" + ", "\n+ ") + "\ngoal probability (greedy)", color=INK, fontsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED)
    starts = [0.0] + boundaries[:-1]
    for k, (a, b) in enumerate(zip(starts, boundaries)):
        axes[0, 0].text((a + b) / 2, 1.06, f"training on {names[k]}", ha="center", va="bottom", color=INK,
                        fontsize=10, transform=axes[0, 0].get_xaxis_transform())
    axes[0, 0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, title="evaluated on",
                      labelcolor=INK)
    axes[-1, 0].set_xlabel("environment steps (millions)", color=INK)
    fig.suptitle("Sequential fine-tuning with a one-hot task id: exact greedy goal probability, "
                 "seeds (thin) and mean (thick)", color=INK, fontsize=11, y=0.995)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(out_dir / f"comparison_greedy.{extension}", dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)), help="recorded by --setup")
    parser.add_argument("--setup", action="store_true", help="create --run-dir with config.json and sources")
    parser.add_argument("--report", type=Path, help="aggregate the finished seeds of this run directory")
    parser.add_argument("--compare", type=Path, nargs="+", help="tabulate and plot these finished runs side by side")
    parser.add_argument("--compare-out", type=Path, help="output directory for --compare")
    parser.add_argument("--algo", choices=("ppo", "sac"), default="ppo")
    parser.add_argument("--method", choices=("plain", "certified", "lwf", "clear", *control.METHODS, *isolation.METHODS,
                                             "multitask"),
                        default="plain",
                        help="certified: certified performance retention; others: baselines (SAC only)")
    for key, value in {**baselines.LWF_DEFAULTS, **baselines.CLEAR_DEFAULTS}.items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    control.add_arguments(parser)
    isolation.add_arguments(parser)
    parser.add_argument("--retain-fraction", type=float, default=0.9,
                        help="certified: guaranteed fraction of each task's steps saved, J >= -H + rho (J + H)")
    parser.add_argument("--box-growth", choices=("volume", "icn"), default="volume",
                        help="certified: log-volume box growth (default) or InterContiNet's radii search")
    parser.add_argument("--certificate-model", choices=("exact", "confidence", "data"), default="exact",
                        help="certified: certify on the exact kernels, or on a confidence set learned from rollout "
                             "data (the unknown-MDP setting)")
    parser.add_argument("--cert-transitions", type=int, default=1_000_000_000,
                        help="confidence: transitions collected per task for its confidence set")
    parser.add_argument("--cert-temperature", type=float, default=64.0,
                        help="confidence: the data come from the actor's softmax at this temperature")
    parser.add_argument("--cert-streams", type=int, default=32_000, help="confidence: parallel rollout streams")
    parser.add_argument("--cert-window", type=int, default=None,
                        help="confidence: lowest-valued states the worst expectation pours into (a sound window); "
                             "default every state (exact; MountainCar has 1,024)")
    parser.add_argument("--data-episodes", type=int, default=20_000, help="data: episodes of the deployed policy per task")
    parser.add_argument("--data-temperature", type=float, default=0.1,
                        help="data: the certified (deployed) policy is softmax(logits / this)")
    parser.add_argument("--data-delta", type=float, default=0.01, help="data: failure probability per task")
    parser.add_argument("--task-input", choices=("onehot", "none"), default="onehot")
    parser.add_argument("--steps-per-task", type=int, nargs="+", default=None,
                        help="one value for every task or one per task; default: SAC_STEPS_PER_TASK for SAC, "
                             "PPO_STEPS_PER_TASK for PPO; PPO: multiples of n_steps = 1024")
    parser.add_argument("--eval-every", type=int, default=20_480)
    args = parser.parse_args()
    if args.steps_per_task is None:
        args.steps_per_task = list(SAC_STEPS_PER_TASK) if args.algo == "sac" else PPO_STEPS_PER_TASK
    elif len(args.steps_per_task) == 1:
        args.steps_per_task = args.steps_per_task[0]  # one budget: stored as an int, as in earlier runs
    elif len(args.steps_per_task) != len(TASK_NAMES):
        parser.error(f"--steps-per-task takes one value or {len(TASK_NAMES)} (one per task)")
    if args.method != "certified":
        args.retain_fraction = None
    if args.report is not None:
        return report(args.report)
    if args.compare:
        if args.compare_out is None:
            parser.error("--compare needs --compare-out")
        return compare(args.compare, args.compare_out)
    if args.method != "plain" and args.algo != "sac":
        parser.error(f"--method {args.method} is implemented for --algo sac")
    if args.certificate_model != "exact" and args.method != "certified":
        parser.error(f"--certificate-model {args.certificate_model} needs --method certified")
    control.validate(args, parser)
    if args.algo == "ppo" and any(stage_steps(args, k) % PPO_SETTINGS["n_steps"] for k in range(len(TASK_NAMES))):
        parser.error("--steps-per-task must be a multiple of n_steps = 1024")
    if args.setup:
        return write_config(args)
    if args.seed is None or args.run_dir is None:
        parser.error("a worker needs --seed and --run-dir (create the run with --setup first)")
    config = json.loads((args.run_dir / "config.json").read_text())
    defaults = {"algo": "ppo", "method": "plain", "retain_fraction": None}
    if config.get("method_settings") != method_settings(args):
        raise ValueError(f"method settings {method_settings(args)} differ from config.json ({config.get('method_settings')})")
    for key in ("algo", "method", "retain_fraction", "task_input", "steps_per_task", "eval_every"):
        if config.get(key, defaults.get(key)) != getattr(args, key):
            raise ValueError(f"--{key.replace('_', '-')} {getattr(args, key)} differs from config.json ({config[key]})")
    for path in SOURCE_FILES:
        if sha256(path) != config["sha256"][path.name]:
            raise RuntimeError(f"{path.name} changed since the run was set up")
    train_seed(args)


if __name__ == "__main__":
    main()
