#!/usr/bin/env python3
"""Sequential discrete SAC (plain, LwF, CLEAR or certified retention) on the finite-MDP CartPole and Acrobot sequences.

    python run_discrete_continual_rl.py --suite cartpole --method certified --setup --run-dir <dir>   # create a run
    python run_discrete_continual_rl.py --suite cartpole --method certified --seed 0 --run-dir <dir>  # one worker
    python run_discrete_continual_rl.py --report <dir>
    python run_discrete_continual_rl.py --compare <dir> <dir> ... --compare-out <dir>

This is run_voloshin_mountaincar_continual_rl.py's SAC path for the sequences of
``purl/discrete_state_envs/{cartpole,acrobot}/continual_mdp.py``: three goal-reaching tasks on a finite MDP whose
kernel table is its exact model.

- One ``DiscreteSAC`` (run_voloshin_mountaincar_rl.py, unchanged, its settings) trains on the tasks in turn. The
  observation is the cell's scaled bin indices plus a one-hot task id. The replay buffer is emptied at every task
  switch; each task starts with SAC's 10,000 uniform-random steps; weights, entropy temperature and Adam states carry
  over.
- ``--method lwf`` / ``clear``: the baselines of ``mountaincar_continual_baselines.py``.
- ``--method certified``: certified performance retention (``mountaincar_certified_retention.py``): after task j a box
  of actor weights is certified on task j's exact model (every greedy policy in it keeps task j's 200-step return
  >= -H + rho (J_j + H)) inside the earlier region, and later tasks clamp the actor into the intersection after every
  SAC update. With ``--certificate-model confidence`` nothing uses the exact model: after task j the actor's softmax
  at ``--cert-temperature`` is rolled out in task j for ``--cert-transitions`` transitions (saved as
  ``data_<task>.npz``), a confidence set of the transitions, reward, goal set and start distribution is learned from
  them (``certified_crl.confidence.ConfidenceModel``, delta 0.01 per task), the guarantee is rho times the certified
  lower value of the actor under that set, and the box is grown on the data's count-based estimate and certified
  against the set (``certify_task_confidence``). The exact model then only reports achieved returns.
- ``--method ewc`` / ``si`` / ``mas`` / ``pc`` / ``pnc`` (SAC and PPO): the baselines of ``control_crl_baselines.py``
  (EWC, SI, MAS, Policy Consolidation (on SAC an adaptation), Progress & Compress).
- ``--method single`` / ``pnn`` / ``packnet`` (SAC and PPO): task-specific parameters selected by the task id
  (single-task networks, Progressive Neural Networks, PackNet) from ``isolation_baselines.py``.
- ``--method gem`` / ``agem``: GEM and A-GEM; on PPO ``ppo_continual_baselines.GemPPO``, on SAC
  ``control_crl_baselines.GemSAC`` (an adaptation: reference losses at the soft-Q targets stored with the memory).
- ``--algo ppo`` (methods plain, certified, lwf, clear, gem, agem and the five above; the baselines are in
  ppo_continual_baselines.py and control_crl_baselines.py): SB3 PPO with the rl-zoo Acrobot settings of run_discrete_task_ppo.py
  (16 environments, n_steps 256, batch 64, 4 epochs, GAE 0.94, lr 3e-4, clip 0.2, no entropy bonus, rewards
  normalised by a fresh VecNormalize per task), ReLU 2 x 64 actor and critic (the certificate bounds ReLU networks).
  One model trains on the tasks in turn, keeping weights and Adam state; the certified run clamps the actor
  (policy_net + action_net) into the region after every optimiser step (a post-step hook). The critic is free.
- Every checkpoint is evaluated exactly on every task (``finite_mdp.TaskModel.evaluate``): return and goal
  probability of the sampled policy and of its greedy version.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import re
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

import numpy as np  # noqa: E402

from purl.experiments import mountaincar_certified_retention as certified_retention  # noqa: E402
from purl.experiments import mountaincar_continual_baselines as baselines  # noqa: E402
from purl.experiments import ppo_continual_baselines as ppo_baselines  # noqa: E402
from purl.experiments import control_crl_baselines as control  # noqa: E402
from purl.experiments import isolation_baselines as isolation  # noqa: E402
from purl.experiments import multitask_joint as multitask  # noqa: E402
from purl.experiments import run_voloshin_mountaincar_rl as single_task  # noqa: E402  (DiscreteSAC and its settings)
from purl.discrete_state_envs import finite_mdp  # noqa: E402

ENVS = REPO / "purl/discrete_state_envs"
SUITE_FILES = {"cartpole": ENVS / "cartpole/continual_mdp.py", "acrobot": ENVS / "acrobot/continual_mdp.py"}
SOURCE_FILES = (
    Path(__file__).resolve(),
    Path(single_task.__file__).resolve(),
    Path(certified_retention.__file__).resolve(),
    Path(baselines.__file__).resolve(),
    Path(ppo_baselines.__file__).resolve(),
    Path(control.__file__).resolve(),
    Path(isolation.__file__).resolve(),
    Path(multitask.__file__).resolve(),
    REPO / "purl/frozenlake/core/methods/adapt_certified.py",
    *(f for f in sorted((REPO / "purl/certified_crl").glob("*.py")) if not f.name.startswith("test_")),  # the method (purl/certified_crl)
    ENVS / "finite_mdp.py",
    *SUITE_FILES.values(),
)
SAC_SETTINGS = dict(single_task.ALGO_DEFAULTS["sac"])
NET_ARCH = [64, 64]
ENV_SEED_TAG = 4_194_301
# The finite-MDP suites are larger than MountainCar: evaluate the box-search surrogate on constrained states only.
CERT_SETTINGS = {"restrict_surrogate": True}


def cert_settings(args) -> dict:
    """CERT_SETTINGS, plus box_growth "icn" (InterContiNet's radii search) when --box-growth icn is given."""
    return {**CERT_SETTINGS, "box_growth": "icn"} if args.box_growth == "icn" else CERT_SETTINGS


ACROBOT_VARIANT = re.compile(r"^acrobot_(?P<kernel>[mr])(?P<angle>\d+)v(?P<vel>\d+)(?:n(?P<samples>\d+))?$")


def load_suite(name: str):
    """``cartpole``, ``acrobot`` (the paper's 16x16x14x14 midpoint grid) or an Acrobot variant ``acrobot_<k><A>v<V>[n<N>]``:
    k = m (midpoint kernel) or r (bin resampling with N samples per cell and action, default 50), A angle bins per
    joint, V velocity bins per joint, e.g. acrobot_r32v20n50."""
    if name == "cartpole":
        from purl.discrete_state_envs.cartpole.continual_mdp import CartPoleSequence

        return CartPoleSequence()
    if name == "acrobot":
        from purl.discrete_state_envs.acrobot.continual_mdp import AcrobotSequence

        return AcrobotSequence()
    m = ACROBOT_VARIANT.match(name)
    if m:
        from purl.discrete_state_envs.acrobot.continual_mdp import AcrobotSequence

        return AcrobotSequence(int(m["angle"]), int(m["vel"]), {"m": "midpoint", "r": "resampling"}[m["kernel"]],
                               int(m["samples"] or 50))
    raise ValueError(name)


def env_seed(seed: int, task_index: int) -> int:
    return int(np.random.SeedSequence([seed, ENV_SEED_TAG, task_index]).generate_state(1)[0])


def feature_table(suite, task_input: str) -> np.ndarray:
    """Rows k * n_states + s: state s's scaled bin indices under task k's one-hot id (``none``: no id)."""
    base = suite.features()
    K = len(suite.tasks)
    if task_input == "none":
        return np.concatenate([base] * K).astype(np.float32)
    blocks = []
    for k in range(K):
        one_hot = np.zeros((base.shape[0], K), dtype=np.float32)
        one_hot[:, k] = 1.0
        blocks.append(np.concatenate([base, one_hot], 1))
    return np.concatenate(blocks).astype(np.float32)


def source_key(path: Path) -> str:
    return str(path.resolve().relative_to(REPO))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Recorder:
    def __init__(self, args, seed_dir: Path, models, names) -> None:
        self.args, self.seed_dir, self.models, self.names = args, seed_dir, models, names
        self.start = time.time()
        self.curve: list[dict] = []
        self.stages: dict = {}

    def log(self, policy, timesteps: int, stage: str, extra: dict | None = None) -> list[np.ndarray]:
        row = {"timesteps": int(timesteps), "stage": stage}
        tables = []
        for k, (model, name) in enumerate(zip(self.models, self.names)):
            probs = policy(k)
            tables.append(probs)
            greedy = np.eye(probs.shape[1])[probs.argmax(1)]
            row[f"{name}_return"], row[f"{name}_goal"] = model.evaluate(probs)
            row[f"{name}_return_greedy"], row[f"{name}_goal_greedy"] = model.evaluate(greedy)
        row.update(extra or {})
        row["wall_seconds"] = round(time.time() - self.start, 1)
        self.curve.append(row)
        write_csv(self.seed_dir / "curve.csv", self.curve)
        return tables

    def end_stage(self, name: str, tables) -> None:
        last = self.curve[-1]
        self.stages[name] = {k: v for k, v in last.items() if k != "stage"}
        np.save(self.seed_dir / f"probs_after_{name}.npy", np.stack(tables).astype(np.float32))
        print(f"seed {self.args.seed} after {name} ({time.time() - self.start:.0f} s): "
              + "  ".join(f"{n} {last[n + '_return_greedy']:.1f} ({last[n + '_goal_greedy']:.3f})" for n in self.names),
              flush=True)

    def finish(self) -> None:
        (self.seed_dir / "stages.json").write_text(json.dumps(self.stages, indent=1))
        (self.seed_dir / "done").write_text(f"{time.time() - self.start:.0f} s\n")


PPO_SETTINGS = {"n_steps": 256, "batch_size": 64, "gae_lambda": 0.94, "gamma": 0.99, "n_epochs": 4, "ent_coef": 0.0,
                "learning_rate": 3e-4, "clip_range": 0.2}
PPO_ENVS = 16


def train_ppo(args, seed_dir: Path, suite, recorder) -> None:
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

    names = [t.name for t in suite.tasks]
    K, n_states = len(names), suite.n_states
    features = feature_table(suite, args.task_input)
    gamma = PPO_SETTINGS["gamma"]
    if args.method == "multitask":  # one PPO learner on all tasks at once (multitask_joint.py)
        return multitask.train_ppo_joint(
            suite=suite, features=features, names=names, n_states=n_states, steps_per_task=args.steps_per_task,
            ppo_settings=PPO_SETTINGS, net_arch=NET_ARCH, n_envs=PPO_ENVS, seed=args.seed,
            vec_seed=env_seed(args.seed, 0), recorder=recorder, eval_every=args.eval_every, seed_dir=seed_dir)

    class TaskFeatures(gym.ObservationWrapper):
        def __init__(self, env, k):
            super().__init__(env)
            self.table = features[k * n_states:(k + 1) * n_states]
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (features.shape[1],), np.float32)

        def observation(self, observation):
            return self.table[observation]

    def vec_env(k: int):
        def factory(i):
            return lambda: TaskFeatures(suite.env(k, gamma), k)
        vec = VecMonitor(DummyVecEnv([factory(i) for i in range(PPO_ENVS)]),
                         filename=str(seed_dir / f"training_{names[k]}.monitor.csv"), info_keywords=("is_success",))
        vec = VecNormalize(vec, norm_obs=False, norm_reward=True, gamma=gamma)
        vec.seed(env_seed(args.seed, k))
        return vec

    algorithm = PPO if args.method in ("plain", "certified") else ppo_baselines.ContinualPPO
    # parameter-matched PNN: narrower actor columns (column 1 is this model's policy_net), critic unchanged
    actor_width = {"pnn": getattr(args, "pnn_actor_hidden", 0),
                   "single": getattr(args, "single_actor_hidden", 0)}.get(args.method, 0)
    arch = {"pi": [actor_width] * len(NET_ARCH), "vf": NET_ARCH} if actor_width else NET_ARCH
    model = algorithm("MlpPolicy", vec_env(0), seed=args.seed, device="cpu", verbose=0,
                      policy_kwargs={"net_arch": arch, "activation_fn": torch.nn.ReLU}, **PPO_SETTINGS)
    # The actor as a Linear/ReLU stack sharing the policy's parameters (what the certificate bounds).
    actor = torch.nn.Sequential(*model.policy.mlp_extractor.policy_net, model.policy.action_net)
    if args.method == "pnc":
        return train_ppo_pnc(args, seed_dir, suite, recorder, vec_env, features, actor)
    if args.method in isolation.METHODS:
        def make_plain_model(k: int):  # a fresh model built exactly as task 1's (same seed and settings)
            return algorithm("MlpPolicy", vec_env(k), seed=args.seed, device="cpu", verbose=0,
                             policy_kwargs={"net_arch": arch, "activation_fn": torch.nn.ReLU}, **PPO_SETTINGS)

        return isolation.train_ppo(args, seed_dir, names, n_states, features, recorder, vec_env, model, actor,
                                   PPO_SETTINGS, PPO_ENVS, make_plain_model)
    rngs = [np.random.default_rng(np.random.SeedSequence([single_task.ACTION_SEED_TAG, args.seed, i])) for i in (5, 6)]
    baseline = None
    if args.method == "lwf":
        baseline = ppo_baselines.LwFPPO(model, K, suite.features().shape[1], args.lwf_lambda, args.lwf_temperature)
    elif args.method == "clear":
        baseline = ppo_baselines.ClearPPO(model, args.clear_memory, args.clear_policy_cloning,
                                          args.clear_value_cloning, *rngs)
    elif args.method in ("gem", "agem"):
        baseline = ppo_baselines.GemPPO(model, args.method, args.gem_memory, args.agem_batch, rngs[0])
    elif args.method in control.METHODS:
        baseline = control.make_ppo_method(args, model, actor, seed_dir / "continual_method.json")
    tables = [torch.as_tensor(features[k * n_states:(k + 1) * n_states]) for k in range(K)]

    def policy(k: int) -> np.ndarray:
        with torch.no_grad():
            return model.policy.get_distribution(tables[k]).distribution.probs.numpy().astype(np.float64)

    region = {"box": None}
    certificates: list[dict] = []
    if args.method == "certified":
        cert_models = [certified_retention.ExactTaskModel.from_task_model(suite.model(k)) for k in range(K)]
        cert_inputs = [torch.as_tensor(features[k * n_states:(k + 1) * n_states]).double()[m.live]
                       for k, m in enumerate(cert_models)]
        conf_models: dict = {}

        def clamp(*_):
            if region["box"] is not None:
                with torch.no_grad():
                    for parameter, lower, upper in zip(actor.parameters(), *region["box"]):
                        parameter.clamp_(lower, upper)

        model.policy.optimizer.register_step_post_hook(clamp)

    class Curve(BaseCallback):
        def __init__(self, stage: str):
            super().__init__()
            self.stage = stage

        def _on_step(self) -> bool:
            return True

        def _on_rollout_start(self) -> None:
            if self.num_timesteps - recorder.curve[-1]["timesteps"] >= args.eval_every:
                recorder.log(policy, self.num_timesteps, self.stage)

    recorder.log(policy, 0, "init")
    for k, name in enumerate(names):
        if k:
            model.set_env(vec_env(k))
        callbacks = [Curve(name)]
        if baseline is not None:
            baseline.start_task(k)
            if hasattr(baseline, "on_rollout_end"):
                callbacks.append(ppo_baselines.RolloutHook(baseline))
        model.learn(args.steps_per_task, callback=callbacks, reset_num_timesteps=False, progress_bar=False)
        if baseline is not None and hasattr(baseline, "end_task") and k < K - 1:
            baseline.end_task()
        if isinstance(baseline, ppo_baselines.GemPPO) and baseline.steps:
            print(f"seed {args.seed}: {args.method} projected {baseline.projections}/{baseline.steps} gradients "
                  f"during {name}", flush=True)
            baseline.projections = baseline.steps = 0
        tables_k = recorder.log(policy, model.num_timesteps, f"end_{name}")
        model.save(seed_dir / f"model_after_{name}.zip")
        torch.save({"actor": actor.state_dict()}, seed_dir / f"model_after_{name}.pt")
        recorder.end_stage(name, tables_k)
        if args.method == "certified":
            region["box"] = certify_stage(k, actor, region["box"], certificates, cert_models, cert_inputs, names,
                                          seed_dir, args, features=features, conf_models=conf_models)


def train_ppo_pnc(args, seed_dir: Path, suite, recorder, vec_env, features, initial_actor) -> None:
    """Progress & Compress on PPO (control_crl_baselines.py): per task a fresh PPO model whose actor is an active column
    reading the knowledge base (KB) trains for the progress steps; then the frozen column keeps acting while the KB is
    distilled from it. The KB, initialised as plain PPO's actor, is the evaluated policy."""
    import copy

    import torch
    import torch.nn.functional as F
    from stable_baselines3.common.callbacks import BaseCallback

    names = [t.name for t in suite.tasks]
    K, n_states = len(names), suite.n_states
    kb = copy.deepcopy(initial_actor)
    tables = [torch.as_tensor(features[k * n_states:(k + 1) * n_states]) for k in range(K)]
    records = control.Records(seed_dir / "continual_method.json")
    rollout = PPO_SETTINGS["n_steps"] * PPO_ENVS
    n_progress = int(round(args.pnc_progress_fraction * args.steps_per_task / rollout)) * rollout
    kb_steps_per_rollout = PPO_SETTINGS["n_epochs"] * (rollout // PPO_SETTINGS["batch_size"])
    gen = torch.Generator().manual_seed(control.derived_seed(args.seed, 0, control.TAG_COMPRESS))
    batch_rng = control.private_rng(args.seed, control.TAG_COMPRESS)
    importance_rng = control.private_rng(args.seed, control.TAG_IMPORTANCE)
    state = {"model": None, "task": None, "phase": None}
    fisher_star = anchor = None

    def policy(k: int) -> np.ndarray:
        with torch.no_grad():
            if state["phase"] == "progress" and k == state["task"]:
                return state["model"].policy.get_distribution(tables[k]).distribution.probs.numpy().astype(np.float64)
            return torch.softmax(kb(tables[k]), dim=1).numpy().astype(np.float64)

    class Progress(BaseCallback):
        def __init__(self, stage: str, store: list):
            super().__init__()
            self.stage, self.store = stage, store

        def _on_step(self) -> bool:
            return True

        def _on_rollout_start(self) -> None:
            if self.num_timesteps - recorder.curve[-1]["timesteps"] >= args.eval_every:
                recorder.log(policy, self.num_timesteps, self.stage)

        def _on_rollout_end(self) -> None:
            self.store.append(control.rollout_observations(self.model))

    recorder.log(policy, 0, "init")
    total = 0
    for k, name in enumerate(names):
        model = ppo_baselines.ContinualPPO(
            control.pnc_policy_class(), vec_env(k), seed=control.derived_seed(args.seed, k, control.TAG_COLUMN),
            device="cpu", verbose=0, policy_kwargs={"kb_ref": [kb], "activation_fn": torch.nn.ReLU}, **PPO_SETTINGS)
        model.num_timesteps = total
        state.update(model=model, task=k, phase="progress")
        store: list[np.ndarray] = []
        model.learn(n_progress, callback=Progress(name, store), reset_num_timesteps=False, progress_bar=False)
        total = model.num_timesteps
        # Compress: the active column acts (sampled); the KB is distilled from it on the task's states.
        state["phase"] = "compress"
        env, obs = model.get_env(), model._last_obs
        opt = torch.optim.Adam(kb.parameters(), lr=args.pnc_compress_lr)
        compress_steps, kb_steps, kl = args.steps_per_task - n_progress, 0, float("nan")
        done = 0
        while done < compress_steps:
            batch = []
            for _ in range(PPO_SETTINGS["n_steps"]):
                obs_t = torch.as_tensor(obs)
                batch.append(np.asarray(obs, dtype=np.float32).copy())
                with torch.no_grad():
                    probs = torch.softmax(ppo_baselines.actor_logits(model.policy, obs_t), dim=1)
                actions = torch.multinomial(probs, 1, generator=gen).squeeze(1).numpy()
                obs, _, _, _ = env.step(actions)
                done += PPO_ENVS
                total += PPO_ENVS
                if total - recorder.curve[-1]["timesteps"] >= args.eval_every:
                    recorder.log(policy, total, name)
            store.append(np.concatenate(batch))
            states = np.concatenate(store)
            for _ in range(kb_steps_per_rollout):
                x = torch.as_tensor(states[batch_rng.integers(0, len(states), PPO_SETTINGS["batch_size"])])
                with torch.no_grad():
                    log_ac = F.log_softmax(ppo_baselines.actor_logits(model.policy, x), dim=-1)
                log_kb = F.log_softmax(kb(x), dim=-1)
                kl_t = (log_ac.exp() * (log_ac - log_kb)).sum(-1).mean()  # KL(AC || KB)
                loss = kl_t if fisher_star is None else kl_t + control.online_ewc_penalty(
                    kb, fisher_star, anchor, args.pnc_lambda, args.pnc_gamma)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(kb.parameters()), model.max_grad_norm)
                opt.step()
                kb_steps += 1
                kl = float(kl_t)
        states = np.concatenate(store)
        x = torch.as_tensor(states[importance_rng.choice(len(states), min(args.importance_samples, len(states)),
                                                         replace=False)])
        fisher_star, anchor = control.consolidate_kb(kb, x, fisher_star, args.pnc_gamma)
        records.add({"task": k, "progress_steps": n_progress, "compress_steps": done, "kb_steps": kb_steps,
                     "final_compress_kl": kl})
        state["phase"] = "done"
        tables_k = recorder.log(policy, total, f"end_{name}")
        torch.save({"kb": kb.state_dict(), "active_column": model.policy.state_dict()},
                   seed_dir / f"model_after_{name}.pt")
        recorder.end_stage(name, tables_k)
        env.close()


def train_seed(args) -> None:
    import torch
    from stable_baselines3.common.monitor import Monitor

    torch.set_num_threads(1)
    seed_dir = args.run_dir / f"seed_{args.seed}"
    seed_dir.mkdir(parents=True, exist_ok=False)
    suite = load_suite(args.suite)
    names = [t.name for t in suite.tasks]
    K, n_states = len(suite.tasks), suite.n_states
    models = [suite.model(k) for k in range(K)]
    recorder = Recorder(args, seed_dir, models, names)
    if args.algo == "ppo":
        train_ppo(args, seed_dir, suite, recorder)
        recorder.finish()
        return

    cfg = {**SAC_SETTINGS, "target_entropy_ratio": args.target_entropy_ratio}
    agent_args = argparse.Namespace(seed=args.seed, n_hidden=len(NET_ARCH), hidden_dim=args.hidden_dim, **cfg)
    features = feature_table(suite, args.task_input)
    agent = single_task.DiscreteSAC(agent_args, features, suite.n_actions)

    def policy(k: int) -> np.ndarray:
        with torch.no_grad():
            probs = torch.softmax(agent.logits(slice(k * n_states, (k + 1) * n_states)), dim=1)
        return probs.numpy().astype(np.float64)

    def diagnostics() -> dict:
        return {"alpha": agent.alpha()}

    capacity = min(cfg["buffer_size"], args.steps_per_task)
    states = np.zeros(capacity, dtype=np.int64)
    actions = np.zeros(capacity, dtype=np.int64)
    rewards = np.zeros(capacity, dtype=np.float32)
    next_states = np.zeros(capacity, dtype=np.int64)
    terminated_flags = np.zeros(capacity, dtype=np.float32)
    action_rng = np.random.default_rng(np.random.SeedSequence([single_task.ACTION_SEED_TAG, args.seed, 2]))
    batch_rng = np.random.default_rng(np.random.SeedSequence([single_task.ACTION_SEED_TAG, args.seed, 3]))

    region32, certificates = None, []
    if args.method == "certified":
        cert_models = [certified_retention.ExactTaskModel.from_task_model(m) for m in models]
        cert_inputs = [torch.as_tensor(features[k * n_states:(k + 1) * n_states]).double()[m.live]
                       for k, m in enumerate(cert_models)]
        conf_models: dict = {}

    def clamp_actor() -> None:
        with torch.no_grad():
            for parameter, lower, upper in zip(agent.actor.parameters(), *region32):
                parameter.clamp_(lower, upper)

    log_alpha_max = None if args.alpha_max is None else float(np.log(args.alpha_max))

    def cap_alpha() -> None:  # SAC's entropy temperature can run away (seen on Acrobot's rest task); cap it
        if log_alpha_max is not None:
            with torch.no_grad():
                agent.log_alpha.clamp_(max=log_alpha_max)

    if args.method == "multitask":  # one SAC learner on all tasks at once (multitask_joint.py)
        multitask.train_sac_joint(
            agent=agent, names=names, n_states=n_states, n_actions=suite.n_actions,
            make_env=lambda k: Monitor(suite.env(k, cfg["gamma"]), filename=str(seed_dir / f"training_{names[k]}.monitor.csv"),
                                       info_keywords=("is_success",)),
            steps=[args.steps_per_task] * K, cfg=cfg, seed=args.seed, env_seed=lambda k: env_seed(args.seed, k),
            recorder=recorder, policy=policy, diagnostics=diagnostics, eval_every=args.eval_every, seed_dir=seed_dir,
            after_update=cap_alpha)
        recorder.finish()
        return

    lwf = clear = None
    method = (control.make_sac_method(args, agent, seed_dir / "continual_method.json")
              or isolation.make_sac_method(args, agent, K, seed_dir / "continual_method.json"))
    if args.method == "pnc" or args.method in isolation.METHODS:
        def policy(k: int) -> np.ndarray:  # noqa: F811  (the knowledge base, or the active column while it progresses)
            return method.probs(agent.features[k * n_states:(k + 1) * n_states], k)
    if args.method == "lwf":
        lwf = baselines.LwF(agent, n_states, args.lwf_lambda, args.lwf_temperature)
    if args.method == "clear":
        clear = baselines.ClearMemory(args.clear_memory, suite.n_actions, np.random.default_rng(
            np.random.SeedSequence([single_task.ACTION_SEED_TAG, args.seed, 4])))
        recorded = {key: np.zeros((capacity, suite.n_actions), dtype=np.float32) for key in ("probs", "q1", "q2")}
        n_current = int(round(cfg["batch_size"] * (1.0 - args.clear_replay_fraction)))

    recorder.log(policy, 0, "init", diagnostics())
    total = 0
    for k, name in enumerate(names):
        env = Monitor(suite.env(k, cfg["gamma"]), filename=str(seed_dir / f"training_{name}.monitor.csv"),
                      info_keywords=("is_success",))
        offset = k * n_states
        state, _ = env.reset(seed=env_seed(args.seed, k))
        size = 0
        if lwf is not None:
            lwf.start_task(k)
        if method is not None:
            if hasattr(method, "task_steps"):
                method.task_steps = args.steps_per_task
            method.start_task(k)
        for t in range(1, args.steps_per_task + 1):
            if t <= cfg["learning_starts"]:
                action = int(action_rng.integers(suite.n_actions))
            else:
                with torch.no_grad():
                    probs = torch.softmax(agent.logits(offset + state), dim=0)
                cumulative = np.cumsum(probs.numpy().astype(np.float64))
                action = int(min(np.searchsorted(cumulative, action_rng.random(), side="right"),
                                 suite.n_actions - 1))
            if clear is not None:
                with torch.no_grad():
                    obs = agent.features[offset + state]
                    slot_r = (t - 1) % capacity
                    recorded["probs"][slot_r] = torch.softmax(agent.logits(offset + state), dim=0).numpy()
                    recorded["q1"][slot_r] = agent.q1(obs).numpy()
                    recorded["q2"][slot_r] = agent.q2(obs).numpy()
            next_state, reward, terminated, truncated, _ = env.step(action)
            slot = (t - 1) % capacity
            states[slot], actions[slot], rewards[slot] = offset + state, action, reward
            next_states[slot], terminated_flags[slot] = offset + next_state, float(terminated)
            size = min(size + 1, capacity)
            state = next_state
            if terminated or truncated:
                state, _ = env.reset()
            if t > cfg["learning_starts"] and t % cfg["train_freq"] == 0:
                for _ in range(cfg["gradient_steps"]):
                    if clear is not None and clear.size:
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
                        cap_alpha()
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
                    cap_alpha()
                    if region32 is not None:
                        clamp_actor()
            total += 1
            if total % args.eval_every == 0 and t < args.steps_per_task:
                recorder.log(policy, total, name, diagnostics())
        env.close()
        if method is not None:
            method.end_task(k, states[:size])
        if clear is not None and k < K - 1:
            order = (np.arange(size) + (args.steps_per_task % capacity if args.steps_per_task > capacity else 0)) % capacity
            clear.add_stream({"states": states[order], "actions": actions[order], "rewards": rewards[order],
                              "next_states": next_states[order], "terminated": terminated_flags[order],
                              **{key: value[order] for key, value in recorded.items()}})
        tables = recorder.log(policy, total, f"end_{name}", diagnostics())
        torch.save(agent.state_dict(), seed_dir / f"model_after_{name}.pt")
        recorder.end_stage(name, tables)
        if args.method == "certified":
            region32 = certify_stage(k, agent.actor, region32, certificates, cert_models, cert_inputs, names,
                                     seed_dir, args, features=features, conf_models=conf_models)
    recorder.finish()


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


def certify_stage(k, actor, region32, certificates, cert_models, cert_inputs, names, seed_dir, args, features=None,
                  conf_models=None):
    """Check every earlier guarantee at the actor; certify task k inside the region (not after the last task).
    With --certificate-model confidence, `features` (all states of every task) and the dict `conf_models` (filled here,
    one ConfidenceModel per finished task) are required; the exact models then only report achieved returns."""
    import torch

    stage = {"after_task": names[k], "earlier_tasks": []}
    confidence = getattr(args, "certificate_model", "exact") == "confidence"
    if confidence:
        n = cert_models[k].n_states
        conf_models[k] = confidence_model(k, actor, cert_models[k], features[k * n:(k + 1) * n], seed_dir, names[k],
                                          args)
        stage["data"] = conf_models[k].stats

        def conf_inputs(c):
            n_c = cert_models[c].n_states
            return torch.as_tensor(features[c * n_c:(c + 1) * n_c]).double()[conf_models[c].live]
    if region32 is not None:
        stage["actor_inside_region"] = certified_retention.inside(actor, region32)
        if not stage["actor_inside_region"]:
            raise RuntimeError("The actor left the certified region.")
    with torch.no_grad():
        for c in certificates:
            m, x = cert_models[c["task"]], cert_inputs[c["task"]]
            greedy = torch.nn.functional.one_hot(actor(x.float()).argmax(-1), m.n_actions)
            achieved = m.policy_return(greedy)
            allowed = certified_retention.greedy_allowed(*([t.double() for t in b] for b in region32), x)
            stage["earlier_tasks"].append({
                "task": names[c["task"]], "guaranteed": c["guaranteed"], "achieved_greedy_return": achieved,
                "holds": achieved >= c["guaranteed"] - 1e-9,
                "deployment": certified_retention.float32_deployment_check(actor, allowed, x)})
    if k < len(names) - 1:
        outer = None if region32 is None else tuple([t.double() for t in b] for b in region32)
        if confidence:
            out = certified_retention.certify_task_confidence(actor, conf_models[k], conf_inputs(k),
                                                              args.retain_fraction, outer=outer, cfg=cert_settings(args))
        else:
            out = certified_retention.certify_task(actor, cert_models[k], cert_inputs[k], args.retain_fraction,
                                                   outer=outer, cfg=cert_settings(args))
        new_region = certified_retention.intersect(region32, (out["lower32"], out["upper32"]))
        stage["certificate"] = out["record"]
        stage["region_certificates"] = []
        for c in [*certificates, {"task": k, "guaranteed": out["guaranteed"]}]:
            t = c["task"]
            if confidence:
                value = certified_retention.region_certificate(new_region, conf_models[t], conf_inputs(t))
            else:
                value = certified_retention.region_certificate(new_region, cert_models[t], cert_inputs[t])
            if value < c["guaranteed"] - 1e-9:
                raise RuntimeError(f"Region C_{k + 1} fails the certificate of task {names[t]}.")
            entry = {"task": names[t], "guaranteed": c["guaranteed"], "certified": value}
            if confidence:  # reporting only: the region's value on the exact model
                entry["exact_model_value"] = certified_retention.region_certificate(new_region, cert_models[t],
                                                                                    cert_inputs[t])
            stage["region_certificates"].append(entry)
        widths = torch.cat([(u - l).flatten().double() for l, u in zip(*new_region)])
        finite = widths[torch.isfinite(widths)]
        stage["region"] = {"geometric_mean_width": float(finite.clamp_min(1e-300).log().mean().exp()),
                           "median_width": float(finite.median()), "unbounded": int((~torch.isfinite(widths)).sum())}
        certificates.append({"task": k, "guaranteed": out["guaranteed"]})
        torch.save({"lower": new_region[0], "upper": new_region[1]}, seed_dir / f"region_after_{names[k]}.pt")
        print(f"seed {args.seed}: region C_{k + 1} certified for "
              + ", ".join(f"{r['task']} >= {r['guaranteed']:.2f} ({r['certified']:.2f})"
                          for r in stage["region_certificates"]), flush=True)
        region32 = new_region
    path = seed_dir / "certificates.json"
    history = json.loads(path.read_text()) if path.exists() else []
    path.write_text(json.dumps([*history, stage], indent=1, default=float))
    return region32


# ---------------------------------------------------------------------------
# Setup, report, compare
# ---------------------------------------------------------------------------
def method_settings(args) -> dict | None:
    if args.method == "lwf":
        return {key: getattr(args, key) for key in baselines.LWF_DEFAULTS}
    if args.method == "clear":
        return {key: getattr(args, key) for key in baselines.CLEAR_DEFAULTS}
    if args.method in ("gem", "agem"):
        return {"gem_memory": args.gem_memory, "agem_batch": args.agem_batch}
    if args.method == "certified":
        settings = {"retain_fraction": args.retain_fraction, **certified_retention.BOX_SETTINGS, **cert_settings(args)}
        if args.certificate_model == "confidence":  # exact-model runs keep their earlier settings unchanged
            from purl.certified_crl.confidence import DELTA_SPLIT
            from purl.certified_crl.retention import CONFIDENCE_SHRINK_STEPS

            settings.update(certificate_model="confidence", cert_transitions=args.cert_transitions,
                            cert_temperature=args.cert_temperature, cert_streams=args.cert_streams,
                            cert_window=args.cert_window, delta_split=DELTA_SPLIT,
                            shrink_steps=CONFIDENCE_SHRINK_STEPS)
        return settings
    if args.method in control.METHODS:
        return control.method_settings(args, args.algo)
    if args.method in isolation.METHODS:
        return isolation.method_settings(args)
    if args.method == "multitask":
        return multitask.method_settings()
    return None


def write_config(args) -> None:
    suite = load_suite(args.suite)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    source = args.run_dir / "source"
    source.mkdir()
    for path in SOURCE_FILES:
        shutil.copy2(path, source / source_key(path).replace("/", "__"))
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "argv": sys.argv, "suite": args.suite,
        "sequence": [t.name for t in suite.tasks], "task_descriptions": [t.description for t in suite.tasks],
        "n_states": suite.n_states, "n_actions": suite.n_actions, "horizon": suite.horizon,
        "kernel_sha256": finite_mdp.kernel_digest(suite.P), "algo": args.algo, "method": args.method,
        "method_settings": method_settings(args), "task_input": args.task_input,
        "steps_per_task": args.steps_per_task, "eval_every": args.eval_every, "seeds": args.seeds,
        "hyperparameters": ({**SAC_SETTINGS, "target_entropy_ratio": args.target_entropy_ratio} if args.algo == "sac"
                            else {**PPO_SETTINGS, "n_envs": PPO_ENVS, "normalize_reward": True}),
        "net_arch": [args.hidden_dim] * len(NET_ARCH), "activation": "relu", "alpha_max": args.alpha_max,
        "replay_buffer": "emptied at every task switch; 10k random warm-up per task",
        "training_env": "failure ends the episode with reward -1 - gamma * fail_cost / (1 - gamma) "
                        "(TaskEnv failure_discount = SAC gamma); evaluation uses the absorbing-failure task",
        "sha256": {source_key(path): sha256(path) for path in SOURCE_FILES}, "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name)
                     for name in ("stable_baselines3", "torch", "gymnasium", "numpy", "scipy")},
    }
    (args.run_dir / "config.json").write_text(json.dumps(config, indent=1, default=str))


def read_curve(path: Path) -> list[dict]:
    with path.open() as handle:
        return [{k: (v if k == "stage" else float(v)) for k, v in row.items()} for row in csv.DictReader(handle)]


def cell(values) -> str:
    x = np.asarray(values, dtype=np.float64)
    se = x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else 0.0
    return f"{x.mean():.2f} ± {2 * se:.2f}"


def run_label(run_dir: Path) -> str:
    c = json.loads((run_dir / "config.json").read_text())
    method, algo = c["method"], c.get("algo", "sac").upper()
    if method == "certified":
        return f"{algo} + certified retention (rho {c['method_settings']['retain_fraction']:g})"
    if method == "lwf":
        return f"{algo} + LwF (lambda {c['method_settings']['lwf_lambda']:g})"
    if method in control.METHODS:
        return control.label(method, c["method_settings"], algo)
    if method in isolation.METHODS:
        return isolation.label(method, algo, c.get("method_settings"))
    if method == "multitask":
        return multitask.label(algo)
    return {"plain": algo, "clear": f"{algo} + CLEAR", "gem": f"{algo} + GEM", "agem": f"{algo} + A-GEM"}[method]


def finished_seeds(run_dir: Path) -> list[int]:
    return sorted(int(p.name.split("_")[1]) for p in run_dir.glob("seed_*")
                  if p.name.split("_")[1].isdigit() and (p / "done").exists())


def stage_ends(run_dir: Path, names) -> dict:
    """seed -> stage name -> curve row at the end of that stage."""
    out = {}
    for s in finished_seeds(run_dir):
        rows = read_curve(run_dir / f"seed_{s}" / "curve.csv")
        out[s] = {r["stage"].removeprefix("end_"): r for r in rows if r["stage"].startswith("end_")}
    return out


def guarantee_lines(run_dir: Path) -> list[str]:
    seeds = [s for s in finished_seeds(run_dir) if (run_dir / f"seed_{s}" / "certificates.json").exists()]
    if not seeds:
        return []
    rows: dict = {}
    for s in seeds:
        stages = json.loads((run_dir / f"seed_{s}" / "certificates.json").read_text())
        for e in stages[-1]["earlier_tasks"]:
            rows.setdefault(e["task"], []).append((e["guaranteed"], e["achieved_greedy_return"], e["holds"],
                                                   e["deployment"]["float32_greedy_certified"]))
    lines = ["| Task | guaranteed return (mean, range) | greedy return at the end | holds | float32 greedy certified |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for task, values in rows.items():
        g, a, h, d = (np.array(v) for v in zip(*values))
        lines.append(f"| {task} | {g.mean():.1f} ({g.min():.1f} to {g.max():.1f}) | {a.mean():.1f} "
                     f"({a.min():.1f} to {a.max():.1f}) | {int(h.sum())}/{len(h)} | {int(d.sum())}/{len(d)} |")
    return lines + [""]


def report(run_dir: Path) -> None:
    config = json.loads((run_dir / "config.json").read_text())
    names = config["sequence"]
    ends = stage_ends(run_dir, names)
    lines = [f"# {run_label(run_dir)} on the {config['suite']} sequence", "",
             f"Run `{run_dir.name}`: {len(ends)} seeds, {config['steps_per_task']:,} steps per task, "
             f"{' → '.join(names)}. Exact evaluation; mean ± 2 SE over seeds.", ""]
    for suffix, label in (("_greedy", "greedy policy"), ("", "sampled policy")):
        lines += [f"## Return (goal probability), {label}", "", "| After ↓ | " + " | ".join(names) + " |",
                  "| --- |" + " ---: |" * len(names)]
        for m in names:
            cells = [f"{cell([ends[s][m][f'{n}_return{suffix}'] for s in ends])} "
                     f"({np.mean([ends[s][m][f'{n}_goal{suffix}'] for s in ends]):.3f})" for n in names]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    g = guarantee_lines(run_dir)
    if g:
        lines += ["## Guarantees at the final actor", "", *g]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def compare(run_dirs: list[Path], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((run_dirs[0] / "config.json").read_text())
    names = config["sequence"]
    algo = config.get("algo", "sac").upper()
    lines = [f"# Sequential {algo} on the {config['suite']} sequence ({' → '.join(names)})", "",
             "Exact goal probability, greedy policy, mean ± 2 SE over seeds; final average over the three tasks at the "
             "end of the run; forgetting = own-stage goal minus end-of-run goal.", "",
             "| Run | seeds | " + " | ".join(f"{n}, own stage" for n in names) + " | "
             + " | ".join(f"{n}, end" for n in names) + " | final average | mean return | "
             + " | ".join(f"forgetting {n}" for n in names[:-1]) + " |",
             "| --- | ---: |" + " ---: |" * (3 * len(names) + 1)]
    for d in run_dirs:
        ends = stage_ends(d, names)
        seeds = list(ends)
        own = np.array([[ends[s][n][f"{n}_goal_greedy"] for n in names] for s in seeds])
        final = np.array([[ends[s][names[-1]][f"{n}_goal_greedy"] for n in names] for s in seeds])
        ret = np.array([[ends[s][names[-1]][f"{n}_return_greedy"] for n in names] for s in seeds])
        cells = [cell(own[:, k]) for k in range(len(names))] + [cell(final[:, k]) for k in range(len(names))]
        cells += [cell(final.mean(1)), cell(ret.mean(1))]
        cells += [cell(own[:, k] - final[:, k]) for k in range(len(names) - 1)]
        lines.append(f"| {run_label(d)} | {len(seeds)} | " + " | ".join(cells) + " |")
    lines.append("")
    for d in run_dirs:
        g = guarantee_lines(d)
        if g:
            lines += [f"## Guarantees: {run_label(d)}", "", *g]
    lines += ["![Greedy forgetting curves](comparison_greedy.png)", ""]
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n")

    colors, ink, muted, divider, grid_c, surface = (("#2a78d6", "#eb6834", "#1baf7a"), "#0b0b0b", "#52514e",
                                                     "#a9a8a3", "#e4e3df", "#fcfcfb")
    fig, axes = plt.subplots(len(run_dirs), 1, figsize=(9, 2.6 * len(run_dirs) + 0.6), sharex=True,
                             facecolor=surface, squeeze=False)
    for ax, d in zip(axes[:, 0], run_dirs):
        seeds = finished_seeds(d)
        curves = {s: read_curve(d / f"seed_{s}" / "curve.csv") for s in seeds}
        steps = np.array([r["timesteps"] for r in curves[seeds[0]]]) / 1e6
        boundaries = [r["timesteps"] / 1e6 for r in curves[seeds[0]] if r["stage"].startswith("end_")]
        ax.set_facecolor(surface)
        for k, name in enumerate(names):
            values = np.array([[r[f"{name}_goal_greedy"] for r in curves[s]] for s in seeds])
            for row in values:
                ax.plot(steps, row, color=colors[k], lw=0.8, alpha=0.18)
            ax.plot(steps, values.mean(0), color=colors[k], lw=2, label=name)
        for x in boundaries[:-1]:
            ax.axvline(x, color=divider, lw=1)
        ax.grid(axis="y", color=grid_c, lw=1)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel(run_label(d).replace(" + ", "\n+ ") + "\ngoal probability", color=ink, fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
        ax.tick_params(colors=muted)
    starts = [0.0] + boundaries[:-1]
    for k, (a, b) in enumerate(zip(starts, boundaries)):
        axes[0, 0].text((a + b) / 2, 1.06, f"training on {names[k]}", ha="center", va="bottom", color=ink,
                        fontsize=10, transform=axes[0, 0].get_xaxis_transform())
    axes[0, 0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, title="evaluated on",
                      labelcolor=ink)
    axes[-1, 0].set_xlabel("environment steps (millions)", color=ink)
    fig.suptitle(f"Sequential {algo} on the {config['suite']} sequence: exact greedy goal probability, seeds (thin) "
                 "and mean (thick)", color=ink, fontsize=11, y=0.997)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(out_dir / f"comparison_greedy.{extension}", dpi=160, facecolor=surface)
    plt.close(fig)
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--suite", help="cartpole, acrobot, or an Acrobot variant acrobot_<m|r><A>v<V>[n<N>] (see load_suite)")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--compare", type=Path, nargs="+")
    parser.add_argument("--compare-out", type=Path)
    parser.add_argument("--algo", choices=("sac", "ppo"), default="sac")
    parser.add_argument("--method", choices=("plain", "lwf", "clear", "certified", *control.METHODS,
                                             *isolation.METHODS, "multitask"), default="plain")
    parser.add_argument("--retain-fraction", type=float, default=0.9)
    parser.add_argument("--certificate-model", choices=("exact", "confidence"), default="exact",
                        help="certify on the exact model, or on a confidence set learned from rollout data (the "
                             "unknown-MDP setting)")
    parser.add_argument("--cert-transitions", type=int, default=1_000_000_000,
                        help="confidence: transitions collected per task for its confidence set")
    parser.add_argument("--cert-temperature", type=float, default=64.0,
                        help="confidence: the data come from the actor's softmax at this temperature")
    parser.add_argument("--cert-streams", type=int, default=32_000, help="confidence: parallel rollout streams")
    parser.add_argument("--cert-window", type=int, default=64,
                        help="confidence: lowest-valued states the worst expectation pours into (a sound window)")
    parser.add_argument("--box-growth", choices=("volume", "icn"), default="volume",
                        help="certified: log-volume box growth (default) or InterContiNet's radii search")
    for key, value in {**baselines.LWF_DEFAULTS, **baselines.CLEAR_DEFAULTS}.items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    control.add_arguments(parser)
    isolation.add_arguments(parser)
    parser.add_argument("--task-input", choices=("onehot", "none"), default="onehot")
    parser.add_argument("--hidden-dim", type=int, default=NET_ARCH[0], help="width of the 2 hidden layers")
    parser.add_argument("--target-entropy-ratio", type=float, default=SAC_SETTINGS["target_entropy_ratio"])
    parser.add_argument("--alpha-max", type=float, default=None, help="cap on SAC's entropy temperature")
    parser.add_argument("--steps-per-task", type=int, default=1_000_448)
    parser.add_argument("--eval-every", type=int, default=20_480)
    args = parser.parse_args()
    if args.report is not None:
        return report(args.report)
    if args.compare:
        return compare(args.compare, args.compare_out)
    if args.suite is None or args.run_dir is None:
        parser.error("--suite and --run-dir are required")
    control.validate(args, parser)
    if args.certificate_model == "confidence" and args.method != "certified":
        parser.error("--certificate-model confidence needs --method certified")
    if args.setup:
        return write_config(args)
    config = json.loads((args.run_dir / "config.json").read_text())
    if config.get("algo", "sac") != args.algo:
        raise ValueError("--algo differs from config.json")
    if config["net_arch"] != [args.hidden_dim] * len(NET_ARCH) or (
            args.algo == "sac" and config["hyperparameters"]["target_entropy_ratio"] != args.target_entropy_ratio):
        raise ValueError("--hidden-dim / --target-entropy-ratio differ from config.json")
    if config.get("alpha_max") != args.alpha_max:
        raise ValueError("--alpha-max differs from config.json")
    for key in ("suite", "method", "task_input", "steps_per_task", "eval_every"):
        if config[key] != getattr(args, key):
            raise ValueError(f"--{key.replace('_', '-')} {getattr(args, key)} differs from config.json ({config[key]})")
    if config["method_settings"] != method_settings(args):
        raise ValueError(f"method settings {method_settings(args)} differ from config.json")
    for path in SOURCE_FILES:
        if sha256(path) != config["sha256"][source_key(path)]:
            raise RuntimeError(f"{source_key(path)} changed since the run was set up")
    suite = load_suite(args.suite)
    if finite_mdp.kernel_digest(suite.P) != config["kernel_sha256"]:
        raise RuntimeError("The kernel differs from the one recorded at setup.")
    train_seed(args)


if __name__ == "__main__":
    main()
