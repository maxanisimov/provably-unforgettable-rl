"""Continual RL on a sequence of Colosseum tasks: baselines and the certified method (PURL) under one protocol.

Protocol (that of the FrozenLake sequences, ``continual_baselines.run_sequence``): one seeded ReLU MLP actor on the
features and the task id (``torch.manual_seed(seed)``), a fresh critic per task (``torch.manual_seed(1000 * seed + j)``),
``ppo_first`` on task 1 and ``ppo_later`` afterwards, the same PPO budget per task for every method, and exact
evaluation of every task after every stage on the true kernels (used as evaluators only; Monte Carlo cross-checks for
the seen tasks). Methods come from the FrozenLake baselines package (``crl_baselines``: fine-tuning, LwF, CLEAR, PNN,
through the hooks trainer), plus ``Certified`` (PURL): PPO-PGD inside the intersection of certified boxes, where
every task's box is certified against a confidence set of its MDP built from that task's own training transitions
(``core.confidence``), exactly as ``continual_certified --mode certified --policy greedy``.

``result.json`` keeps the FrozenLake schema (``returns_greedy[i][j]`` = task i after stage j, ``guaranteed``,
``tasks[j].certificate`` / ``region_certificates`` for the certified runs), so ``certified_crl.metrics.report``
reads it. The returns are undiscounted H-step returns (model gamma 1; the virtual start adds one reward-free step).

    python -m purl.colosseum.core.runner \\
        --sequence minigrid_rooms_sequence --method certified --seed 0
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import platform
import time
from pathlib import Path

from purl import paths

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from purl.certified_crl.bounds import greedy_allowed
from purl.certified_crl.box_search import certify_with_fallback
from purl.certified_crl.networks import check_actor, float32_deployment_check
from purl.certified_crl.tabular import box_certificate, exact_return, point_certificate
from purl.colosseum.core.confidence import confidence_model
from purl.colosseum.core.env import TabularTaskEnv
from purl.colosseum.core.tasks import Task
from purl.frozenlake.core.methods.crl_baselines.base import (
    ContinualMethod,
    FineTune,
    RunContext,
)
from purl.frozenlake.core.methods.crl_baselines.distillation import (
    LwF,
    kd_loss,
)
from purl.frozenlake.core.methods.crl_baselines.evaluation import (
    optimal_return,
)
from purl.frozenlake.core.methods.crl_baselines.progressive import PNN
from purl.frozenlake.core.methods.crl_baselines.replay import CLEAR
from purl.frozenlake.core.methods.crl_baselines.trainer import (
    StepContext,
    continual_ppo_train,
)
from purl.shared.ppo_utils import PPOConfig

TEMPERATURE = 1.0
_PKG = Path(__file__).resolve().parent
_PIPELINE = _PKG.parent
_REPO = _PIPELINE.parents[1]
_FL = _PIPELINE.parent / "frozenlake" / "core" / "methods"
SOURCE_FILES = sorted(_PKG.glob("*.py")) + sorted((_FL / "crl_baselines").glob("*.py")) + [
    _REPO / "purl/shared/ppo_utils.py",
    *(f for f in sorted((_REPO / "purl/certified_crl").glob("*.py")) if not f.name.startswith("test_")),
]


def settings_root() -> Path:
    return _PIPELINE / "settings"


def runs_root() -> Path:
    return paths.COLOSSEUM / "runs"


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


# ---------------------------------------------------------------------------------------------------------------------
# Networks, PPO settings, exact evaluation


def build_actor_critic(obs_dim: int, hidden: int, n_actions: int) -> tuple[torch.nn.Sequential, torch.nn.Sequential]:
    actor = torch.nn.Sequential(torch.nn.Linear(obs_dim, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden),
                                torch.nn.ReLU(), torch.nn.Linear(hidden, n_actions))
    critic = torch.nn.Sequential(torch.nn.Linear(obs_dim, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden),
                                 torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
    return actor, critic


def ppo_config(ppo: dict, seed: int) -> PPOConfig:
    return PPOConfig(seed=seed, total_timesteps=int(ppo["total_timesteps"]), eval_episodes=int(ppo["eval_episodes"]),
                     rollout_steps=int(ppo["rollout_steps"]), update_epochs=int(ppo["update_epochs"]),
                     minibatch_size=int(ppo["minibatch_size"]), gamma=float(ppo["gamma"]), eval_gamma=1.0,
                     gae_lambda=float(ppo["gae_lambda"]), clip_coef=float(ppo["clip_coef"]),
                     ent_coef=float(ppo["ent_coef"]), vf_coef=float(ppo["vf_coef"]), lr=float(ppo["lr"]),
                     max_grad_norm=float(ppo["max_grad_norm"]), device="cpu")


def policy_returns(actor: torch.nn.Module, task: Task, temperature: float) -> tuple[float, float]:
    """Exact undiscounted H-step returns of the float32 actor's greedy policy and of its softmax policy."""
    with torch.no_grad():
        logits = actor(task.x.float())
    horizon = task.model["model_horizon"]
    greedy = exact_return(task.model, F.one_hot(logits.argmax(-1), task.n_actions).double(), task.live, horizon)
    sampled = exact_return(task.model, torch.softmax(logits / temperature, -1).double(), task.live, horizon)
    return greedy, sampled


def monte_carlo_return(policy: torch.nn.Module, task: Task, episodes: int, seed_keys: list[int], sampled: bool,
                       temperature: float = 1.0) -> tuple[float, float]:
    """Mean and standard error of the undiscounted episode return in the environment (private seeds)."""
    env = TabularTaskEnv(task)
    env_seq, action_seq = np.random.SeedSequence([int(k) for k in seed_keys]).spawn(2)
    reset_seeds = env_seq.generate_state(episodes)
    gen = torch.Generator().manual_seed(int(action_seq.generate_state(1)[0]))
    with torch.no_grad():
        logits = policy(torch.as_tensor(task.obs))
    greedy_all = logits.argmax(-1).numpy()
    probs_all = torch.softmax(logits / temperature, -1)
    returns = np.zeros(episodes)
    for e in range(episodes):
        env.reset(seed=int(reset_seeds[e]))
        total, done = 0.0, False
        while not done:
            s = env.s
            action = int(torch.multinomial(probs_all[s], 1, generator=gen).item()) if sampled else int(greedy_all[s])
            _, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
        returns[e] = total
    se = float(returns.std(ddof=1) / math.sqrt(episodes)) if episodes > 1 else float("nan")
    return float(returns.mean()), se


# ---------------------------------------------------------------------------------------------------------------------
# Methods


class LwFLastInput(LwF):
    """LwF with the task id in the last observation feature (the FrozenLake class fixes it at index 2)."""

    def extra_loss(self, ctx: StepContext):
        if self.teacher is None:
            return None
        losses = []
        for task_num in self.old_task_nums:
            x = ctx.obs.clone()
            x[:, -1] = float(task_num)
            with torch.no_grad():
                teacher_logits = self.teacher(x)
            losses.append(kd_loss(ctx.actor(x), teacher_logits, self.temperature))
        return self.lwf_lambda * torch.stack(losses).mean()


class Certified(ContinualMethod):
    """PURL: PPO-PGD inside the intersection of certified boxes, certified against per-task confidence sets."""

    name = "certified"

    def __init__(self, cfg, run, actor, tasks: list[Task], cert_cfg: dict):
        super().__init__(cfg, run, actor)
        check_actor(actor)
        self.tasks = tasks
        self.cert_cfg = cert_cfg
        self.delta = float(cert_cfg["confidence_delta"])
        self.box32 = None
        self.certs: list[dict] = []
        self.records: list[dict] = []
        self.projections = 0

    def after_step(self, ctx: StepContext) -> None:
        if self.box32 is None:
            return
        with torch.no_grad():
            for p, lower, upper in zip(ctx.actor_params, *self.box32):
                clipped = torch.minimum(torch.maximum(p, lower), upper)
                if not torch.equal(clipped, p):
                    self.projections += 1
                    p.copy_(clipped)

    def train_task(self, j, make_envs, critic0, cfg_first, cfg_later, curve_cb=None) -> dict:
        self.before_task(j)
        cfg = self.task_ppo_config(j, cfg_first, cfg_later)
        self.critic = self.critic_for_task(j, critic0)
        train_env, eval_env = make_envs()
        train_env.logging = True
        stats = continual_ppo_train(train_env, cfg, self.actor, self.critic, hooks=self, early_stop_eval_env=eval_env,
                                    curve_callback=curve_cb)
        inside = None if self.box32 is None else all(
            bool(((p.detach() >= l) & (p.detach() <= u)).all()) for p, l, u in zip(self.actor.parameters(), *self.box32))
        t0 = time.time()
        rec = self.certify(j, train_env.transition_counts())
        rec["certification_seconds"] = time.time() - t0
        rec["actor_inside_region"] = inside
        self.records.append(rec)
        return {"interactions": stats.interactions, "gradient_steps": stats.gradient_steps,
                "ppo_seconds": stats.seconds, "phases": [{"name": "ppo", "steps": stats.interactions}]}

    def certify(self, j: int, counts: dict) -> dict:
        task = self.tasks[j]
        horizon = task.model["model_horizon"]
        cert_cfg = self.cert_cfg
        cmodel = confidence_model(counts, self.delta)
        clive = (~cmodel["terminal"]).nonzero()[:, 0]
        cx = task.x[clive]
        theta = [p.detach().double() for p in self.actor.parameters()]
        own_lb = point_certificate(cmodel, clive, cx, theta, horizon, cert_cfg)
        true_value = policy_returns(self.actor, task, TEMPERATURE)[0]
        containment = task.confidence_contains_truth(cmodel)
        rec = {"transitions": cmodel["transitions"], "episodes": cmodel["episodes"],
               "observed_states": cmodel["observed_states"], "untried_pairs": cmodel["untried_pairs"],
               "confidence_delta": self.delta, "confidence_log_term": cmodel["log_term"],
               "confidence_lower_value_at_theta": own_lb, "true_return_at_theta": true_value, **containment}
        print(f"Confidence set (delta {self.delta}): {cmodel['transitions']} transitions, {cmodel['observed_states']} "
              f"observed states; certified greedy lower value of theta_{j + 1} {own_lb:.4f} vs exact {true_value:.4f}; "
              f"contains the true MDP: {containment['contains_true_mdp']}", flush=True)
        guaranteed = float(cert_cfg["retain_fraction"]) * own_lb
        if guaranteed > 0:
            outer = None if self.box32 is None else tuple([t.double() for t in b] for b in self.box32)
            out = certify_with_fallback(theta, cmodel, clive, cx, horizon, cert_cfg,
                                        exact=(task.model, task.live, task.x), outer=outer)
            new_box = (out["lower32"], out["upper32"])
            if self.box32 is not None:
                new_box = ([torch.maximum(a, b) for a, b in zip(new_box[0], self.box32[0])],
                           [torch.minimum(a, b) for a, b in zip(new_box[1], self.box32[1])])
            self.box32 = new_box
            guaranteed = float(out["target_reward"])
            rec["certificate"] = {k: v for k, v in out["certificate"].items() if isinstance(v, (int, float, str, bool))}
        else:
            print(f"Task {j + 1}: certified lower value 0, nothing to retain; the region is unchanged.", flush=True)
        self.certs.append({"task": j + 1, "model": cmodel, "live": clive, "x": cx, "guaranteed": max(guaranteed, 0.0),
                           "float32_checks": []})
        box32 = self.box32
        if box32 is not None:
            widths = torch.cat([(u - l).flatten().double() for l, u in zip(*box32)])
            rec["region"] = {"geometric_mean_width": float(widths.clamp_min(1e-300).log().mean().exp()),
                             "median_width": float(widths.median()), "min_width": float(widths.min()),
                             "unbounded": int(torch.isinf(widths).sum()), "zero_width": int((widths == 0).sum())}
        else:
            rec["region"] = None
        rec["region_certificates"] = []
        for i, c in enumerate(self.certs):
            if box32 is None or c["guaranteed"] <= 0:
                continue
            conf_value = box_certificate(c["model"], c["live"], c["x"], box32, horizon, cert_cfg)
            true_box = box_certificate(self.tasks[i].model, self.tasks[i].live, self.tasks[i].x, box32, horizon, cert_cfg)
            rec["region_certificates"].append({"task": i + 1, "guaranteed": c["guaranteed"],
                                               "confidence_set_value": conf_value, "true_model_value": true_box})
            if conf_value < c["guaranteed"] - 1e-12:
                raise RuntimeError(f"Region C_{j + 1} fails task {i + 1}'s certificate.")
            print(f"Region C_{j + 1}, task {i + 1}: certified {conf_value:.4f} >= guaranteed {c['guaranteed']:.4f} "
                  f"(true-model robust value {true_box:.4f})", flush=True)
        if box32 is not None:
            print(f"Region C_{j + 1}: geometric-mean width {rec['region']['geometric_mean_width']:.4f}, median "
                  f"{rec['region']['median_width']:.4f}, min {rec['region']['min_width']:.2e}", flush=True)
        return rec

    def float32_checks(self, j: int) -> None:
        """Earlier tasks' greedy guarantees at the new actor: float32 greedy actions inside the certified sets."""
        for c in self.certs[:j]:
            if self.box32 is not None and c["guaranteed"] > 0:
                allowed = greedy_allowed(*([t.double() for t in b] for b in self.box32), c["x"], pad=self.cert_cfg["pad"])
                c["float32_checks"].append({"after_task": j + 1, **float32_deployment_check(self.actor, allowed, c["x"])})

    def state_dict(self) -> dict:
        return {**super().state_dict(), "box": self.box32, "guaranteed": [c["guaranteed"] for c in self.certs]}

    def storage(self) -> dict:
        base = super().storage()
        return {**base, "stored_params": base["stored_params"] * (3 if self.box32 is not None else 1)}


METHODS = {"finetune": FineTune, "lwf": LwFLastInput, "clear": CLEAR, "pnn": PNN, "certified": Certified}
LABELS = {"finetune": "Fine-tuning", "lwf": "LwF", "clear": "CLEAR", "pnn": "PNN", "certified": "PURL (certified)"}


def make_method(name: str, cfg: dict, run: RunContext, actor, tasks: list[Task], cert_cfg: dict) -> ContinualMethod:
    if name not in METHODS:
        raise ValueError(f"Unknown method {name!r}; choose from {sorted(METHODS)}.")
    if name == "certified":
        return Certified(cfg, run, actor, tasks, cert_cfg)
    return METHODS[name](cfg, run, actor)


# ---------------------------------------------------------------------------------------------------------------------
# Runner


def load_tasks(seq: dict) -> list[Task]:
    return [Task(t, str(seq["family"]), dict(seq["mdp"]), int(seq["max_episode_steps"]), shaping=seq.get("shaping"))
            for t in seq["tasks"]]


def _record_curve(curves: dict, method, tasks: list[Task], j: int, step: int) -> None:
    greedy, sampled = [], []
    for i, task in enumerate(tasks):
        g, s = policy_returns(method.policy_for_task(i, j), task, TEMPERATURE)
        greedy.append(g)
        sampled.append(s)
    curves["task"].append(j + 1)
    curves["step"].append(int(step))
    curves["greedy"].append(greedy)
    curves["sampled"].append(sampled)


def _method_counters(method) -> dict:
    return {k: getattr(method, k) for k in ("replayed_samples", "extra_gradient_steps", "projections")
            if hasattr(method, k)}


def run_sequence(seq_name: str, seq: dict, method_name: str, method_cfg: dict, seed: int, out_dir: Path,
                 mc_episodes: int = 1000) -> dict:
    torch.set_num_threads(1)
    horizon = int(seq["max_episode_steps"])
    tasks = load_tasks(seq)
    K = len(tasks)
    hidden = int(seq["hidden"])
    if str(seq.get("activation", "relu")) != "relu":
        raise ValueError("The certificates need ReLU actors.")
    n_actions = tasks[0].n_actions
    obs_dim = tasks[0].obs.shape[1]
    if any(t.n_actions != n_actions or t.obs.shape[1] != obs_dim for t in tasks):
        raise ValueError("Every task of a sequence must share the action set and the feature size.")
    cert_cfg = {"policy": "greedy", "temperature": TEMPERATURE, "guaranteed_source_reward": None, **seq["certified"]}
    run = RunContext(seed=seed, task_nums=[t.task_num for t in tasks], hidden=hidden, activation="relu",
                     horizon=horizon, gamma=1.0)
    for t in tasks:
        print(f"{t.name}: Colosseum seed {t.colosseum_seed}, {t.n_states} states, {t.n_actions} actions, H {t.horizon}, "
              f"task id {t.task_num}, {t.description}", flush=True)

    torch.manual_seed(seed)
    actor, _ = build_actor_critic(obs_dim, hidden, n_actions)
    method = make_method(method_name, method_cfg, run, actor, tasks, cert_cfg)
    initial = [policy_returns(actor, t, TEMPERATURE) for t in tasks]
    optimal = [optimal_return(t.model, t.model["model_horizon"]) for t in tasks]
    random_policy = [exact_return(t.model, torch.full((t.n_states + 1, n_actions), 1.0 / n_actions, dtype=torch.float64),
                                  t.live, t.model["model_horizon"]) for t in tasks]
    print("Optimal returns: " + ", ".join(f"{v:.3f}" for v in optimal) + "; uniform-random policy: "
          + ", ".join(f"{v:.3f}" for v in random_policy), flush=True)

    returns_greedy, returns_sampled = np.full((K, K), np.nan), np.full((K, K), np.nan)
    curves: dict = {"task": [], "step": [], "greedy": [], "sampled": []}
    monte_carlo: list[dict] = []
    per_task: list[dict] = []
    t_start = time.time()
    for j, task in enumerate(tasks):
        task_dir = out_dir / f"task{j + 1}"
        task_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n===== {seq_name} seed {seed} [{method_name}]: task {j + 1}/{K} ({task.name}, id {task.task_num}) =====",
              flush=True)

        def make_envs(task=task):
            return TabularTaskEnv(task, shaped=bool(seq.get("train_shaped", False))), TabularTaskEnv(task)

        torch.manual_seed(1000 * seed + j)
        _, critic0 = build_actor_critic(obs_dim, hidden, n_actions)
        cfg_first = ppo_config(seq["ppo_first"], seed=1000 * seed + j)
        cfg_later = ppo_config(seq["ppo_later"], seed=1000 * seed + j)
        counters_before = _method_counters(method)
        t0 = time.time()
        info = method.train_task(j, make_envs, critic0, cfg_first, cfg_later,
                                 curve_cb=lambda step, j=j: _record_curve(curves, method, tasks, j, step))
        seconds = time.time() - t0
        counters = {k: v - counters_before.get(k, 0) for k, v in _method_counters(method).items()}

        torch.save(method.state_dict(), task_dir / "method_state.pt")
        if method.shared_policy:
            torch.save(method.policy_for_task(j, j).state_dict(), task_dir / "actor.pt")
        for i in range(K):
            returns_greedy[i, j], returns_sampled[i, j] = policy_returns(method.policy_for_task(i, j), tasks[i],
                                                                         TEMPERATURE)
        for name, Rm in (("greedy", returns_greedy), (f"sampled (tau {TEMPERATURE:g})", returns_sampled)):
            print("Exact {} returns after task {}: {}".format(
                name, j + 1, ", ".join(f"T{i + 1} {Rm[i, j]:.4f}" for i in range(K))), flush=True)
        if isinstance(method, Certified):
            method.float32_checks(j)
        for i in range(j + 1):
            if mc_episodes > 0:
                est = {}
                for flag, pname in ((False, "greedy"), (True, "sampled")):
                    mean, se = monte_carlo_return(method.policy_for_task(i, j), tasks[i], mc_episodes,
                                                  [seed, i, j, int(flag), 2026], sampled=flag, temperature=TEMPERATURE)
                    est[pname] = {"mean": mean, "se": se}
                monte_carlo.append({"task": i + 1, "after_task": j + 1, **est})
        rec = {"task": j + 1, "name": task.name, "task_num": task.task_num, "colosseum_seed": task.colosseum_seed,
               "ppo_steps": int(info["interactions"]), **info, **counters, "seconds": seconds,
               "storage": method.storage()}
        if isinstance(method, Certified):
            rec.update(method.records[j])
            torch.save({"box": method.box32}, task_dir / "region.pt")
        per_task.append(rec)

    certified = isinstance(method, Certified)
    guaranteed = [c["guaranteed"] for c in method.certs] if certified else [None] * K
    holds = None
    if certified:
        holds = all(returns_greedy[i, j] >= guaranteed[i] - 1e-9 for i in range(K) for j in range(i, K))
    result = {
        "sequence": seq_name, "family": seq["family"], "seed": seed,
        "mode": "certified" if certified else method_name, "method": method_name, "hyperparameters": method_cfg,
        "policy": "greedy", "temperature": TEMPERATURE,
        "retain_fraction": float(cert_cfg["retain_fraction"]) if certified else None,
        "gamma": 1.0, "horizon": horizon, "model_horizon": horizon + 1,
        "confidence_delta_per_task": float(cert_cfg["confidence_delta"]) if certified else None,
        "joint_confidence": 1.0 - K * float(cert_cfg["confidence_delta"]) if certified else None,
        "inference": {"shared_policy": bool(method.shared_policy),
                      "task_id_required_at_inference": bool(method.task_id_required_at_inference),
                      "task_id_in_observation": True, "critic_protocol": method.critic_protocol},
        "returns": returns_greedy.tolist(), "returns_greedy": returns_greedy.tolist(),
        "returns_sampled": returns_sampled.tolist(), "guaranteed": guaranteed, "guarantee_holds": holds,
        "float32_checks": {c["task"]: c["float32_checks"] for c in method.certs} if certified else None,
        "initial_returns_greedy": [g for g, _ in initial], "initial_returns_sampled": [s for _, s in initial],
        "optimal_returns": optimal, "random_policy_returns": random_policy,
        "task_descriptions": [{"name": t.name, "colosseum_seed": t.colosseum_seed, "n_states": t.n_states,
                               **t.description} for t in tasks],
        "monte_carlo": {"episodes": mc_episodes, "estimates": monte_carlo}, "curves": curves, "tasks": per_task,
        "seconds": time.time() - t_start, "actor_hidden": hidden,
        "actor_parameters": int(sum(p.numel() for p in actor.parameters())),
        "source_hash": source_hash(), "host": host_info(),
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nSaved {out_dir / 'result.json'}" + (f"; guarantee holds: {holds}" if certified else ""))
    return result


def parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="One continual-RL method over a Colosseum task sequence.")
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sequences-file", type=Path, default=settings_root() / "sequences.yaml")
    parser.add_argument("--baselines-file", type=Path, default=settings_root() / "baselines.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Override a method setting.")
    parser.add_argument("--run-name", default=None, help="Output folder under the sequence (default crl_<method>).")
    parser.add_argument("--outputs-root", type=Path, default=runs_root())
    parser.add_argument("--total-timesteps-override", type=int, default=None)
    parser.add_argument("--mc-episodes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    seq = copy.deepcopy(yaml.safe_load(args.sequences_file.read_text(encoding="utf-8"))[args.sequence])
    baselines = yaml.safe_load(args.baselines_file.read_text(encoding="utf-8"))
    if args.total_timesteps_override is not None:
        for key in ("ppo_first", "ppo_later"):
            seq[key]["total_timesteps"] = args.total_timesteps_override
    method_cfg = {**(baselines["methods"].get(args.method) or {}), **parse_overrides(args.set)}
    mc_episodes = int(args.mc_episodes if args.mc_episodes is not None else baselines["evaluation"]["mc_episodes"])
    out_dir = args.outputs_root / args.sequence / (args.run_name or f"crl_{args.method}") / f"seed_{args.seed}"
    if (out_dir / "result.json").exists() and not args.overwrite:
        raise SystemExit(f"{out_dir / 'result.json'} exists; refusing to overwrite (pass --overwrite).")
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {"sequence": seq, "method": args.method, "method_settings": method_cfg, "mc_episodes": mc_episodes}
    (out_dir / "settings.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    run_sequence(args.sequence, seq, args.method, method_cfg, args.seed, out_dir, mc_episodes=mc_episodes)


if __name__ == "__main__":
    main()
