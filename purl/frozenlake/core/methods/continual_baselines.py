"""Continual-RL baselines on a FrozenLake task sequence (``settings/continual/sequences.yaml``).

Runs one baseline (``crl_baselines.registry.METHODS``; per-method settings in ``settings/continual/baselines.yaml``)
over the sequence under exactly the protocol of ``continual_certified.run_sequence``: the same seeded initial actor
(``torch.manual_seed(seed)``), the same environments, a fresh critic per task built under ``torch.manual_seed(1000 *
seed + j)``, ``ppo_first`` for task 1 and ``ppo_later`` for later tasks, 1M PPO steps per task, and the same exact
evaluation. Sequential fine-tuning reproduces ``continual_certified --mode unconstrained`` bit for bit, and EWC
reproduces ``--mode ewc``.

After every task j the policy each method would deploy for task i (``method.policy_for_task(i, j)``: the shared policy,
or for PackNet / PNN / single-task nets the task-specific one) is evaluated on every task i. Returns are the exact
expected discounted returns (gamma = 1 - 1/T) of its greedy policy and of the policy sampled at temperature 1, computed
on the true models, which are used as evaluators only. Monte Carlo estimates (``crl_baselines.evaluation``) cross-check
them for every seen task (i <= j). Learning curves record the exact returns on all tasks every 10 rollouts.

``result.json`` keeps ``continual_certified``'s schema (``returns`` = greedy, ``returns_greedy``, ``returns_sampled``
[i][j] = task i after task j, ``guaranteed`` = None: no baseline has a guarantee) and adds the method, its settings, its
inference protocol, per-task interactions / gradient steps / replayed samples / seconds / storage, the random-init and
optimal returns, Monte Carlo estimates, curves, the source hash of the code and the host. Checkpoints:
``task{j}/method_state.pt`` (everything ``policy_for_task`` needs) and, for shared-policy methods, ``task{j}/actor.pt``.

The multitask oracle trains once on all tasks (``run_multitask``) for K times the per-task budget.

    .venv/bin/python -m purl.frozenlake.core.methods.continual_baselines \\
        --method si --set si_c=1.0 --seed 0 --run-name crl_si
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from purl.shared.adaptation_utils import load_yaml as _load_yaml
from purl.frozenlake.core.methods.continual_certified import (
    default_sequences_file,
    policy_returns,
    ppo_config,
    training_start_distribution,
    true_task,
)
from purl.frozenlake.core.methods.crl_baselines.base import RunContext
from purl.frozenlake.core.methods.crl_baselines.evaluation import (
    monte_carlo_return,
    optimal_return,
)
from purl.frozenlake.core.methods.crl_baselines.multitask import (
    MultiTaskEnv,
)
from purl.frozenlake.core.methods.crl_baselines.registry import (
    PRIORITY,
    make_method,
)
from purl.frozenlake.core.methods.crl_baselines.trainer import (
    continual_ppo_train,
)
from purl.frozenlake.core.methods.source_train import (
    build_actor_critic,
    make_env_from_layout,
    task_discount,
)
from purl.frozenlake.core.orchestration.run_paths import runs_root, purl_settings_root

TEMPERATURE = 1.0  # the sampled policy's temperature in returns_sampled
_PKG = Path(__file__).resolve().parent
_REPO = _PKG.parents[3]
SOURCE_FILES = sorted((_PKG / "crl_baselines").glob("*.py")) + [
    Path(__file__).resolve(), _PKG / "continual_certified.py", _PKG / "source_train.py", _PKG / "adapt_certified.py",
    _REPO / "purl/shared/ppo_utils.py", _REPO / "purl/shared/ewc_ppo.py",
    _PKG.parent / "env/wrappers.py", *(f for f in sorted((_REPO / "purl/certified_crl").glob("*.py")) if not f.name.startswith("test_")),
]


def default_baselines_file() -> Path:
    return purl_settings_root() / "continual" / "baselines.yaml"


def source_hash() -> str:
    h = hashlib.sha256()
    for path in SOURCE_FILES:
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def host_info() -> dict:
    cpu = ""
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"node": platform.node(), "cpu": cpu, "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "torch_threads": torch.get_num_threads()}


def _record_curve(curves: dict, method, true: list[dict], horizon: int, j: int, step: int) -> None:
    greedy, sampled = [], []
    for i, task in enumerate(true):
        g, s = policy_returns(method.policy_for_task(i, j), task, horizon, TEMPERATURE)
        greedy.append(g)
        sampled.append(s)
    curves["task"].append(j + 1)
    curves["step"].append(int(step))
    curves["greedy"].append(greedy)
    curves["sampled"].append(sampled)


def _monte_carlo(method, tasks: list[dict], dyn: dict, horizon: int, gamma: float, seed: int, i: int, j: int,
                 episodes: int) -> dict:
    out = {}
    for flag, name in ((False, "greedy"), (True, "sampled")):
        mean, se = monte_carlo_return(method.policy_for_task(i, j), tasks[i]["map"], tasks[i]["task_num"], dyn,
                                      horizon, gamma, episodes, [seed, i, j, int(flag), 2026], sampled=flag,
                                      temperature=TEMPERATURE)
        out[name] = {"mean": mean, "se": se}
    return out


def _method_counters(method) -> dict:
    return {k: getattr(method, k) for k in ("replayed_samples", "extra_gradient_steps", "projections",
                                             "constrained_steps") if hasattr(method, k)}


def run_sequence(seq_name: str, seq: dict, method_name: str, method_cfg: dict, seed: int, out_dir: Path,
                 mc_episodes: int = 1000, actor_hidden: int | None = None, critic_protocol: str | None = None) -> dict:
    """`actor_hidden` sets the actor's hidden width alone (default: the sequence's `hidden`); critics keep the
    sequence's width. Used to match a method's total actor parameters to another's, e.g. PNN's growing columns."""
    torch.set_num_threads(1)
    horizon = int(seq["max_episode_steps"])
    gamma = task_discount(seq, horizon)
    dyn = {"is_slippery": bool(seq.get("is_slippery", False)), "success_rate": float(seq.get("success_rate", 1 / 3))}
    tasks = seq["tasks"]
    K = len(tasks)
    hidden, activation = int(seq["hidden"]), str(seq["activation"])
    true = [true_task(t, seq, gamma) for t in tasks]
    run = RunContext(seed=seed, task_nums=[float(t["task_num"]) for t in tasks], hidden=hidden, activation=activation,
                     horizon=horizon, gamma=gamma)

    torch.manual_seed(seed)
    actor_width = hidden if actor_hidden is None else int(actor_hidden)
    actor, _ = build_actor_critic(obs_dim=3, hidden=actor_width, activation=activation)
    method = make_method(method_name, method_cfg, run, actor)
    if critic_protocol is not None:  # override the method's own protocol ("fresh": critic0 per task; "persistent": one)
        method.critic_protocol = critic_protocol
    initial = [policy_returns(actor, t, horizon, TEMPERATURE) for t in true]
    optimal = [optimal_return(t["model"], horizon) for t in true]
    if getattr(method, "joint", False):
        return run_multitask(seq_name, seq, method, method_name, method_cfg, run, true, dyn, out_dir, mc_episodes,
                             initial, optimal)

    returns_greedy, returns_sampled = np.full((K, K), np.nan), np.full((K, K), np.nan)
    curves: dict = {"task": [], "step": [], "greedy": [], "sampled": []}
    monte_carlo: list[dict] = []
    per_task: list[dict] = []
    t_start = time.time()
    for j, task in enumerate(tasks):
        task_dir = out_dir / f"task{j + 1}"
        task_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n===== {seq_name} seed {seed} [{method_name}]: task {j + 1}/{K} ({task['name']}, id {task['task_num']})"
              " =====", flush=True)
        env_kw = dict(task_num=float(task["task_num"]), **dyn)
        start_dist = training_start_distribution(seq, j)  # None unless the sequence mixes training starts
        train_kw = env_kw if start_dist is None else dict(env_kw, start_dist=start_dist)

        def make_envs(task=task, env_kw=env_kw, train_kw=train_kw):
            return (make_env_from_layout(task["map"], horizon, shaped=bool(seq["train_shaped"]), **train_kw),
                    make_env_from_layout(task["map"], horizon, shaped=False, **env_kw))

        torch.manual_seed(1000 * seed + j)
        _, critic0 = build_actor_critic(obs_dim=3, hidden=hidden, activation=activation)
        cfg_first = ppo_config(seq["ppo_first"], seq, horizon, seed=1000 * seed + j)
        cfg_later = ppo_config(seq["ppo_later"], seq, horizon, seed=1000 * seed + j)
        counters_before = _method_counters(method)
        t0 = time.time()
        info = method.train_task(j, make_envs, critic0, cfg_first, cfg_later,
                                 curve_cb=lambda step, j=j: _record_curve(curves, method, true, horizon, j, step))
        seconds = time.time() - t0
        counters = {k: v - counters_before.get(k, 0) for k, v in _method_counters(method).items()}

        torch.save(method.state_dict(), task_dir / "method_state.pt")
        if method.shared_policy:
            torch.save(method.policy_for_task(j, j).state_dict(), task_dir / "actor.pt")
        for i in range(K):
            returns_greedy[i, j], returns_sampled[i, j] = policy_returns(method.policy_for_task(i, j), true[i],
                                                                         horizon, TEMPERATURE)
        for name, R in (("greedy", returns_greedy), (f"sampled (tau {TEMPERATURE:g})", returns_sampled)):
            print("Exact {} returns after task {}: {}".format(
                name, j + 1, ", ".join(f"T{i + 1} {R[i, j]:.4f}" for i in range(K))), flush=True)
        for i in range(j + 1):
            if mc_episodes > 0:
                monte_carlo.append({"task": i + 1, "after_task": j + 1,
                                    **_monte_carlo(method, tasks, dyn, horizon, gamma, seed, i, j, mc_episodes)})
        per_task.append({"task": j + 1, "name": task["name"], "task_num": float(task["task_num"]),
                         "ppo_steps": int(info["interactions"]), **info, **counters, "seconds": seconds,
                         "storage": method.storage()})

    result = _result(seq_name, seq, method, method_name, method_cfg, seed, gamma, horizon, dyn, returns_greedy,
                     returns_sampled, initial, optimal, monte_carlo, mc_episodes, curves, per_task, t_start)
    result["actor_hidden"] = actor_width
    (out_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nSaved {out_dir / 'result.json'}")
    return result


def run_multitask(seq_name, seq, method, method_name, method_cfg, run, true, dyn, out_dir, mc_episodes, initial,
                  optimal) -> dict:
    """The multitask oracle: one PPO run on all tasks at once for K x the per-task budget (``ppo_first``)."""
    tasks, horizon, gamma, seed, K = seq["tasks"], run.horizon, run.gamma, run.seed, run.n_tasks

    def envs(shaped: bool, train: bool) -> MultiTaskEnv:  # training envs get the sequence's start mixing, if any
        return MultiTaskEnv([make_env_from_layout(t["map"], horizon, task_num=float(t["task_num"]), shaped=shaped,
                                                  **dyn, **({"start_dist": d} if train and d is not None else {}))
                             for i, t in enumerate(tasks) for d in [training_start_distribution(seq, i)]])

    torch.manual_seed(1000 * seed)
    _, critic = build_actor_critic(obs_dim=3, hidden=run.hidden, activation=run.activation)
    cfg = ppo_config(seq["ppo_first"], seq, horizon, seed=1000 * seed)
    budget = int(cfg.total_timesteps)
    cfg = dataclasses.replace(cfg, total_timesteps=K * budget)
    returns_greedy, returns_sampled = np.full((K, K), np.nan), np.full((K, K), np.nan)
    curves: dict = {"task": [], "step": [], "greedy": [], "sampled": []}
    snapshot_steps: list[int | None] = [None] * K

    def curve_cb(step: int) -> None:
        _record_curve(curves, method, true, horizon, K - 1, step)
        for j in range(K - 1):
            if snapshot_steps[j] is None and step >= (j + 1) * budget:
                returns_greedy[:, j], returns_sampled[:, j] = curves["greedy"][-1], curves["sampled"][-1]
                snapshot_steps[j] = step

    t_start = time.time()
    train_env, eval_env = envs(bool(seq["train_shaped"]), True), envs(False, False)
    stats = continual_ppo_train(train_env, cfg, method.actor, critic, hooks=method, early_stop_eval_env=eval_env,
                                curve_callback=curve_cb)
    snapshot_steps[K - 1] = stats.interactions
    for i in range(K):
        returns_greedy[i, K - 1], returns_sampled[i, K - 1] = policy_returns(method.actor, true[i], horizon,
                                                                             TEMPERATURE)
    task_dir = out_dir / f"task{K}"
    task_dir.mkdir(parents=True, exist_ok=True)
    torch.save(method.state_dict(), task_dir / "method_state.pt")
    torch.save(method.actor.state_dict(), task_dir / "actor.pt")
    monte_carlo = [] if mc_episodes <= 0 else [
        {"task": i + 1, "after_task": K, **_monte_carlo(method, tasks, dyn, horizon, gamma, seed, i, K - 1,
                                                        mc_episodes)} for i in range(K)]
    per_task = [{"task": "all", "ppo_steps": int(stats.interactions), "interactions": int(stats.interactions),
                 "gradient_steps": int(stats.gradient_steps), "ppo_seconds": stats.seconds,
                 "episodes_per_task": train_env.episodes_per_task.tolist(), "snapshot_steps": snapshot_steps,
                 "seconds": time.time() - t_start, "storage": method.storage()}]
    result = _result(seq_name, seq, method, method_name, method_cfg, seed, gamma, horizon, dyn, returns_greedy,
                     returns_sampled, initial, optimal, monte_carlo, mc_episodes, curves, per_task, t_start)
    result["joint_training"] = {"note": "multitask oracle: column j < K-1 is the joint policy after about (j+1) x the "
                                        "per-task budget of joint training, not after sequential training",
                                "snapshot_steps": snapshot_steps}
    (out_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nSaved {out_dir / 'result.json'}")
    return result


def _result(seq_name, seq, method, method_name, method_cfg, seed, gamma, horizon, dyn, returns_greedy, returns_sampled,
            initial, optimal, monte_carlo, mc_episodes, curves, per_task, t_start) -> dict:
    K = len(seq["tasks"])
    return {
        "sequence": seq_name, "seed": seed, "mode": method_name, "method": method_name,
        "priority": PRIORITY.get(method_name), "hyperparameters": method_cfg, "policy": "greedy",
        "temperature": TEMPERATURE, "retain_fraction": None, "gamma": gamma, "horizon": horizon,
        "success_rate": dyn["success_rate"], "confidence_delta_per_task": None, "joint_confidence": None,
        "inference": {"shared_policy": bool(method.shared_policy),
                      "task_id_required_at_inference": bool(method.task_id_required_at_inference),
                      "task_id_in_observation": True, "critic_protocol": method.critic_protocol},
        "returns": returns_greedy.tolist(), "returns_greedy": returns_greedy.tolist(),
        "returns_sampled": returns_sampled.tolist(), "guaranteed": [None] * K, "guarantee_holds": None,
        "float32_checks": None, "initial_returns_greedy": [g for g, _ in initial],
        "initial_returns_sampled": [s for _, s in initial], "optimal_returns": optimal,
        "monte_carlo": {"episodes": mc_episodes, "estimates": monte_carlo}, "curves": curves, "tasks": per_task,
        "seconds": time.time() - t_start, "source_hash": source_hash(), "host": host_info(),
        **({"other_start_mass": float(seq["other_start_mass"])} if "other_start_mass" in seq else {}),
    }


def parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one continual-RL baseline over a FrozenLake task sequence.")
    parser.add_argument("--method", required=True)
    parser.add_argument("--sequence", default="slippery_5x5_sequence")
    parser.add_argument("--sequences-file", type=Path, default=default_sequences_file())
    parser.add_argument("--baselines-file", type=Path, default=default_baselines_file())
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a method setting (repeatable), e.g. --set si_c=1.0")
    parser.add_argument("--run-name", default=None, help="Output folder under the sequence (default crl_<method>).")
    parser.add_argument("--outputs-root", type=Path, default=runs_root())
    parser.add_argument("--total-timesteps-override", type=int, default=None)
    parser.add_argument("--mc-episodes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing result.json.")
    parser.add_argument("--critic-protocol", choices=["fresh", "persistent"], default=None,
                        help="Override the method's critic protocol (default: its own; most use a fresh critic per task).")
    parser.add_argument("--actor-hidden", type=int, default=None,
                        help="Hidden width of the actor only (default: the sequence's hidden); critics keep it.")
    args = parser.parse_args()

    seq = _load_yaml(args.sequences_file)[args.sequence]
    baselines = _load_yaml(args.baselines_file)
    if args.total_timesteps_override is not None:
        for key in ("ppo_first", "ppo_later"):
            seq[key]["total_timesteps"] = args.total_timesteps_override
    method_cfg = {**(baselines["methods"].get(args.method) or {}), **parse_overrides(args.set)}
    mc_episodes = int(args.mc_episodes if args.mc_episodes is not None else baselines["evaluation"]["mc_episodes"])
    out_dir = args.outputs_root / args.sequence / (args.run_name or f"crl_{args.method}") / f"seed_{args.seed}"
    if (out_dir / "result.json").exists() and not args.overwrite:
        raise SystemExit(f"{out_dir / 'result.json'} exists; refusing to overwrite (pass --overwrite).")
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {"sequence": seq, "method": args.method, "method_settings": method_cfg, "mc_episodes": mc_episodes,
                "actor_hidden": args.actor_hidden, "critic_protocol_override": args.critic_protocol}
    (out_dir / "settings.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    run_sequence(args.sequence, seq, args.method, method_cfg, args.seed, out_dir, mc_episodes=mc_episodes,
                 actor_hidden=args.actor_hidden, critic_protocol=args.critic_protocol)


if __name__ == "__main__":
    main()
