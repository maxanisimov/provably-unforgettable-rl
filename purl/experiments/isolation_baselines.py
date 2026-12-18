"""Task-isolation baselines for the control-suite runners: single-task networks, PNN and PackNet, for the discrete SAC
(run_voloshin_mountaincar_continual_rl.py, run_discrete_continual_rl.py --algo sac) and SB3 PPO
(run_discrete_continual_rl.py --algo ppo).

Ported from the FrozenLake pipeline's CRL baselines (purl/frozenlake/core/
methods/crl_baselines/{multitask,progressive,packnet}.py), whose docstrings give the papers and reference code. All three
give each task its own parameters and select them by the task identity at evaluation (task-aware inference): task i at
stage j is evaluated with the parameters of task min(i, j).

- ``single`` (single-task networks): every task trains a fresh learner (SAC: actor, twin critics and targets, entropy
  temperature, optimisers; PPO: a fresh model), initialised exactly as task 1's (same seed), on that task only. Task i
  is evaluated with network i. Task 1 is bitwise the plain learner's.
- ``pnn`` (Progressive Neural Networks, Rusu et al. 2016): task k adds an actor column whose hidden layer 2 and output
  layer read the hidden activations of every earlier (frozen) column through Avalanche's non-linear MLPAdapter
  (U relu(V [alpha_j h_j]_j)). Column 1 is the learner's own actor, so task 1 is bitwise the plain learner's. Later
  columns are built under an isolated seed and come with fresh critics (and, for SAC, a reset entropy temperature),
  as the FrozenLake port's fresh critic per task. PPO folds the output adaptor's U into action_net (a Linear on
  [h2, relu(V3 [alpha_j h2_j]_j)]), as control_crl_baselines.PNCPolicy does.
  ``--pnn-actor-hidden h`` (default 0 = the learner's width) builds every actor column, column 1 included, with
  hidden width h, so the total actor size (columns + adaptors) can be matched to a shared actor's; column 1 is then a
  fresh h-wide actor under an isolated seed (no longer bitwise the plain learner's), and the critics keep the learner's
  width. Width 22 matches the 2 x 64 shared actor of the control suites to within +1-3% (parameter-matched PNN).
- ``packnet`` (PackNet, Mallya & Lazebnik 2018, Continual World's RL schedule): every actor kernel entry has an owner
  task; while task t trains, only entries owned by t receive gradient (masked before the optimiser step, and restored
  after it); biases train on task 1 only. After task t (except the last), the fraction left / (left + 1) of t's entries
  with the smallest magnitude (left = tasks remaining) is zeroed and handed to task t + 1, and t's surviving entries
  are retrained with a fresh Adam for ``packnet_retrain_fraction`` (10%) of the task's steps; the first phase takes the
  rest. Task i is evaluated with the entries owned by tasks <= i. The critics are not masked (the plain learner's,
  carried over between tasks as in the other SAC/PPO baselines here). Task 1's first phase is bitwise the plain
  learner's (its masks keep everything).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

METHODS = ("single", "pnn", "packnet")
SETTINGS = {"single": {}, "pnn": {}, "packnet": {"packnet_retrain_fraction": 0.1}}
LABELS = {"single": "single-task networks", "pnn": "PNN", "packnet": "PackNet"}
TAG_COLUMN = 31


def add_arguments(parser) -> None:
    parser.add_argument("--packnet-retrain-fraction", type=float, default=SETTINGS["packnet"]["packnet_retrain_fraction"],
                        help="packnet: fraction of each task's steps spent retraining after pruning")
    parser.add_argument("--pnn-actor-hidden", type=int, default=0,
                        help="pnn: hidden width of every actor column (0 = the learner's width); critics keep theirs")
    parser.add_argument("--single-actor-hidden", type=int, default=0,
                        help="single: hidden width of every task's actor (0 = the learner's width); critics keep theirs")


def method_settings(args) -> dict:
    out = {k: getattr(args, k) for k in SETTINGS[args.method]}
    if args.method == "pnn" and getattr(args, "pnn_actor_hidden", 0):  # recorded only when set (default runs: {})
        out["pnn_actor_hidden"] = int(args.pnn_actor_hidden)
    if args.method == "single" and getattr(args, "single_actor_hidden", 0):
        out["single_actor_hidden"] = int(args.single_actor_hidden)
    return out


def label(method: str, algo: str, settings: dict | None = None) -> str:
    width = (settings or {}).get("pnn_actor_hidden") or (settings or {}).get("single_actor_hidden")
    return f"{algo} + {LABELS[method]}" + (f" (actor width {width})" if width else "")


def derived_seed(seed: int, task: int, tag: int) -> int:
    return int(np.random.SeedSequence([seed, task, tag]).generate_state(1)[0] % (2 ** 31))


class Records:
    def __init__(self, path: Path) -> None:
        self.path, self.rows = Path(path), []

    def add(self, row: dict) -> None:
        self.rows.append(row)
        self.path.write_text(json.dumps(self.rows, indent=1))


def n_params(*modules) -> int:
    return int(sum(p.numel() for m in modules for p in m.parameters()))


# ---------------------------------------------------------------------------
# PNN building blocks (FrozenLake progressive.py; Avalanche MLPAdapter)
# ---------------------------------------------------------------------------
class MLPAdapter(torch.nn.Module):
    """U relu(V [alpha_j h_j]_j) over the earlier columns' activations; without U when ``with_u`` is False."""

    def __init__(self, in_features: int, out_features: int, num_prev: int, with_u: bool = True):
        super().__init__()
        self.num_prev = num_prev
        self.V = torch.nn.Linear(in_features * num_prev, out_features)
        self.alphas = torch.nn.Parameter(torch.randn(num_prev))
        self.U = torch.nn.Linear(out_features, out_features) if with_u else None

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        assert len(xs) == self.num_prev
        h = F.relu(self.V(torch.cat([self.alphas[i] * x for i, x in enumerate(xs)], dim=-1)))  # single state or batch
        return self.U(h) if self.U is not None else h


class PNNColumn(torch.nn.Module):
    """An actor column (Linear/ReLU/Linear/ReLU/Linear) with lateral adaptors from ``num_prev`` earlier columns."""

    def __init__(self, layers: list[torch.nn.Linear], num_prev: int):
        super().__init__()
        self.l1, self.l2, self.l3 = layers
        self.num_prev = num_prev
        if num_prev:
            self.a2 = MLPAdapter(self.l1.out_features, self.l2.out_features, num_prev)
            self.a3 = MLPAdapter(self.l2.out_features, self.l3.out_features, num_prev)

    def forward(self, x, prev_h1, prev_h2):
        h1 = F.relu(self.l1(x))
        z2 = self.l2(h1)
        if self.num_prev:
            z2 = z2 + self.a2(prev_h1)
        h2 = F.relu(z2)
        out = self.l3(h2)
        if self.num_prev:
            out = out + self.a3(prev_h2)
        return h1, h2, out

    def own_parameters(self) -> list[torch.Tensor]:
        return list(self.parameters())


class PNNView(torch.nn.Module):
    """Logits of column k, computing the earlier (frozen) columns it reads from."""

    def __init__(self, columns: torch.nn.ModuleList, k: int):
        super().__init__()
        self.columns, self.k = columns, k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1s, h2s = [], []
        for c in range(self.k):
            with torch.no_grad():
                h1, h2, _ = self.columns[c](x, h1s[:c], h2s[:c])
            h1s.append(h1)
            h2s.append(h2)
        return self.columns[self.k](x, h1s, h2s)[2]


# ---------------------------------------------------------------------------
# PackNet building blocks (FrozenLake packnet.py)
# ---------------------------------------------------------------------------
class PackNetMasks:
    """Owner maps of the kernels of a Linear/ReLU stack (``layers``: the Linear modules in order)."""

    def __init__(self, layers: list[torch.nn.Linear], n_tasks: int):
        self.layers, self.n_tasks = layers, n_tasks
        self.owners = [torch.zeros_like(m.weight, dtype=torch.int64) for m in layers]
        self.biases_frozen = False
        self.train_owner = 0
        self.snapshot: list[torch.Tensor] = []
        self.masks: list[torch.Tensor] = []

    def params(self) -> list[torch.Tensor]:
        return [p for m in self.layers for p in (m.weight, m.bias)]

    def start_phase(self) -> None:
        masks = []
        for m, owner in zip(self.layers, self.owners):
            masks.append((owner == self.train_owner).to(m.weight.dtype))
            masks.append(torch.full_like(m.bias, 0.0 if self.biases_frozen else 1.0))
        self.masks = masks
        self.snapshot = [p.detach().clone() for p in self.params()]

    def mask_gradients(self) -> None:
        for p, m in zip(self.params(), self.masks):
            if p.grad is not None:
                p.grad.mul_(m)

    def restore(self) -> None:
        with torch.no_grad():
            for p, m, s in zip(self.params(), self.masks, self.snapshot):
                p.copy_(torch.where(m.bool(), p, s))

    def prune(self, task: int) -> None:
        """Zero the smallest-magnitude fraction left / (left + 1) of task's entries and hand them to task + 1."""
        left = self.n_tasks - task - 1
        perc = left / (left + 1)
        with torch.no_grad():
            for m, owner in zip(self.layers, self.owners):
                vals = torch.sort(m.weight[owner == task].abs()).values
                if len(vals) == 0:
                    continue
                threshold = vals[min(int(len(vals) * perc), len(vals) - 1)]
                keep = (m.weight.abs() > threshold) | (owner != task)
                m.weight.mul_(keep.to(m.weight.dtype))
                owner.copy_(owner * keep.long() + (task + 1) * (~keep).long())

    def view_forward(self, x: torch.Tensor, view: int, activation=F.relu) -> torch.Tensor:
        """The stack with the entries owned by tasks <= view kept and all others zeroed."""
        for i, (m, owner) in enumerate(zip(self.layers, self.owners)):
            x = F.linear(x, m.weight * (owner <= view).to(m.weight.dtype), m.bias)
            if i < len(self.layers) - 1:
                x = activation(x)
        return x

    def owned_fractions(self) -> dict[int, float]:
        ids = torch.cat([o.flatten() for o in self.owners])
        return {int(t): float((ids == t).sum()) / ids.numel() for t in ids.unique()}


# ---------------------------------------------------------------------------
# SAC methods (DiscreteSAC of run_voloshin_mountaincar_rl.py)
# ---------------------------------------------------------------------------
def fresh_sac_modules(agent):
    """A DiscreteSAC built exactly as the learner was (same seed, so the same initial weights as task 1)."""
    from purl.experiments import run_voloshin_mountaincar_rl as single_task

    with torch.random.fork_rng():
        return single_task.DiscreteSAC(agent.args, agent.features.numpy(), agent.actor_out_features)


def reset_critics(agent, fresh) -> None:
    lr = agent.args.learning_rate
    for name in ("q1", "q2", "q1_target", "q2_target"):
        getattr(agent, name).load_state_dict(getattr(fresh, name).state_dict())
    agent.critic_optimizer = torch.optim.Adam([*agent.q1.parameters(), *agent.q2.parameters()], lr=lr)
    with torch.no_grad():
        agent.log_alpha.copy_(fresh.log_alpha)
    agent.alpha_optimizer = torch.optim.Adam([agent.log_alpha], lr=lr)


class _SACIsolation:
    def __init__(self, agent, n_tasks: int, records: Records):
        self.agent, self.K, self.records = agent, n_tasks, records
        agent.actor_out_features = [m for m in agent.actor if isinstance(m, torch.nn.Linear)][-1].out_features
        self.task, self.task_steps = 0, None

    def update(self, t, states, actions, rewards, next_states, terminated) -> None:
        self.agent.update(states, actions, rewards, next_states, terminated)

    def _softmax(self, net, rows) -> np.ndarray:
        with torch.no_grad():
            return torch.softmax(net(rows), dim=1).numpy().astype(np.float64)


class SingleTaskSAC(_SACIsolation):
    def __init__(self, agent, n_tasks: int, records: Records, seed: int = 0, actor_hidden: int = 0):
        super().__init__(agent, n_tasks, records)
        self.nets: list[torch.nn.Module] = []
        self.narrow_init = None
        if actor_hidden:  # every task's actor has width actor_hidden, all initialised alike; critics keep theirs
            layers = [m for m in agent.actor if isinstance(m, torch.nn.Linear)]
            d, a, h = layers[0].in_features, layers[-1].out_features, int(actor_hidden)
            with torch.random.fork_rng():
                torch.manual_seed(derived_seed(seed, 0, TAG_COLUMN))
                agent.actor = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Linear(h, h),
                                                  torch.nn.ReLU(), torch.nn.Linear(h, a))
            agent.actor_optimizer = torch.optim.Adam(agent.actor.parameters(), lr=agent.args.learning_rate)
            self.narrow_init = copy.deepcopy(agent.actor.state_dict())

    def start_task(self, k: int) -> None:
        self.task = k
        if k:  # a fresh learner, initialised as task 1's
            fresh = fresh_sac_modules(self.agent)
            self.agent.actor.load_state_dict(self.narrow_init if self.narrow_init is not None
                                              else fresh.actor.state_dict())
            self.agent.actor_optimizer = torch.optim.Adam(self.agent.actor.parameters(), lr=self.agent.args.learning_rate)
            reset_critics(self.agent, fresh)

    def end_task(self, k: int, buffer_states) -> None:
        self.nets.append(copy.deepcopy(self.agent.actor).requires_grad_(False))
        self.records.add({"task": k, "networks": len(self.nets), "params_per_network": n_params(self.agent.actor)})

    def probs(self, rows, k: int) -> np.ndarray:
        i = min(k, self.task)  # task k is evaluated with network min(k, current task)
        return self._softmax(self.nets[i] if i < len(self.nets) else self.agent.actor, rows)


class PNNSAC(_SACIsolation):
    def __init__(self, agent, n_tasks: int, seed: int, records: Records, actor_hidden: int = 0):
        super().__init__(agent, n_tasks, records)
        layers = [m for m in agent.actor if isinstance(m, torch.nn.Linear)]
        if len(layers) != 3:
            raise ValueError("PNN expects the 2-hidden-layer actor.")
        if actor_hidden:  # column 1 becomes a fresh actor of width actor_hidden (critics keep the learner's width)
            d, a, h = layers[0].in_features, layers[-1].out_features, int(actor_hidden)
            with torch.random.fork_rng():
                torch.manual_seed(derived_seed(seed, 0, TAG_COLUMN))
                agent.actor = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Linear(h, h),
                                                  torch.nn.ReLU(), torch.nn.Linear(h, a))
            agent.actor_optimizer = torch.optim.Adam(agent.actor.parameters(), lr=agent.args.learning_rate)
            layers = [m for m in agent.actor if isinstance(m, torch.nn.Linear)]
        self.seed = seed
        self.columns = torch.nn.ModuleList([PNNColumn(layers, 0)])  # column 1 is the learner's actor (shared)

    def start_task(self, k: int) -> None:
        self.task = k
        if not k:
            return
        for p in self.columns.parameters():
            p.requires_grad_(False)
        c0 = self.columns[0]
        with torch.random.fork_rng():
            torch.manual_seed(derived_seed(self.seed, k, TAG_COLUMN))
            col = PNNColumn([torch.nn.Linear(c0.l1.in_features, c0.l1.out_features),
                             torch.nn.Linear(c0.l2.in_features, c0.l2.out_features),
                             torch.nn.Linear(c0.l3.in_features, c0.l3.out_features)], k)
        self.columns.append(col)
        self.agent.actor = PNNView(self.columns, k)
        self.agent.actor_optimizer = torch.optim.Adam(col.parameters(), lr=self.agent.args.learning_rate)
        reset_critics(self.agent, fresh_sac_modules(self.agent))

    def end_task(self, k: int, buffer_states) -> None:
        self.records.add({"task": k, "columns": len(self.columns),
                          "params_per_column": [n_params(c) for c in self.columns],
                          "actor_params_total": n_params(self.columns)})

    def probs(self, rows, k: int) -> np.ndarray:
        return self._softmax(PNNView(self.columns, min(k, self.task)), rows)


class PackNetSAC(_SACIsolation):
    def __init__(self, agent, n_tasks: int, retrain_fraction: float, records: Records):
        super().__init__(agent, n_tasks, records)
        self.retrain_fraction = float(retrain_fraction)
        self.masks = PackNetMasks([m for m in agent.actor if isinstance(m, torch.nn.Linear)], n_tasks)
        self.phase = "train"
        self.train_steps = None
        self._hook(agent.actor_optimizer)  # task 1's first phase keeps the plain learner's optimiser

    def _hook(self, optimizer) -> None:
        optimizer.register_step_pre_hook(lambda *_: self.masks.mask_gradients())
        optimizer.register_step_post_hook(lambda *_: self.masks.restore())

    def _new_optimizer(self) -> None:
        self.agent.actor_optimizer = torch.optim.Adam(self.agent.actor.parameters(), lr=self.agent.args.learning_rate)
        self._hook(self.agent.actor_optimizer)

    def start_task(self, k: int) -> None:
        self.task, self.phase = k, "train"
        last = k == self.K - 1
        retrain = 0 if last else int(round(self.retrain_fraction * self.task_steps))
        self.train_steps = self.task_steps - retrain
        self.masks.train_owner = k
        if k:
            self._new_optimizer()
        self.masks.start_phase()

    def update(self, t, states, actions, rewards, next_states, terminated) -> None:
        if self.phase == "train" and self.task < self.K - 1 and t > self.train_steps:
            if self.task == 0:
                self.masks.biases_frozen = True
            self.masks.prune(self.task)
            self._new_optimizer()  # fresh optimiser for retraining t's surviving entries
            self.masks.start_phase()
            self.phase = "retrain"
        super().update(t, states, actions, rewards, next_states, terminated)

    def end_task(self, k: int, buffer_states) -> None:
        if self.phase == "train" and k < self.K - 1:  # no update after train_steps (a budget shorter than SAC's
            if k == 0:                                  # warm-up): prune anyway, without a retrain phase
                self.masks.biases_frozen = True
            self.masks.prune(k)
            self.phase = "pruned without retraining"
        self.records.add({"task": k, "train_steps": self.train_steps, "phase_at_end": self.phase,
                          "owned_fraction": self.masks.owned_fractions()})

    def probs(self, rows, k: int) -> np.ndarray:
        with torch.no_grad():
            logits = self.masks.view_forward(rows, min(k, self.task))
        return torch.softmax(logits, dim=1).numpy().astype(np.float64)


def make_sac_method(args, agent, n_tasks: int, records_path: Path):
    if args.method not in METHODS:
        return None
    records = Records(records_path)
    if args.method == "single":
        return SingleTaskSAC(agent, n_tasks, records, args.seed, getattr(args, "single_actor_hidden", 0))
    if args.method == "pnn":
        return PNNSAC(agent, n_tasks, args.seed, records, getattr(args, "pnn_actor_hidden", 0))
    return PackNetSAC(agent, n_tasks, args.packnet_retrain_fraction, records)


# ---------------------------------------------------------------------------
# PPO building blocks (SB3 ActorCriticPolicy)
# ---------------------------------------------------------------------------
class MlpColumn:
    """Column 1 (SB3's MlpPolicy policy_net: Linear, ReLU, Linear, ReLU) as a source of hidden activations."""

    def __init__(self, policy):
        self.l1, self.l2 = policy.mlp_extractor.policy_net[0], policy.mlp_extractor.policy_net[2]

    def hidden(self, x, h1s, h2s):
        h1 = F.relu(self.l1(x))
        return h1, F.relu(self.l2(h1))


def ppo_actor_params(policy) -> int:
    """Actor parameters of an SB3 policy (MlpPolicy: policy_net + action_net; PNNPolicy: everything but the critic)."""
    ex = policy.mlp_extractor
    if hasattr(ex, "critic"):
        return n_params(ex) - n_params(ex.critic) + n_params(policy.action_net)
    return n_params(ex.policy_net, policy.action_net)


def pnn_policy_class():
    """SB3 ActorCriticPolicy whose actor is a PNN column reading the frozen earlier columns (policy_kwargs:
    prev_ref=[list of earlier column objects with .hidden(x, h1s, h2s)]); the critic is SB3's usual separate MLP."""
    from stable_baselines3.common.policies import ActorCriticPolicy

    class PNNExtractor(torch.nn.Module):
        def __init__(self, d: int, prev: list, h: int, a: int, hc: int | None = None) -> None:
            super().__init__()
            self.prev = prev  # not submodules: frozen earlier columns
            k = len(prev)
            hc = h if hc is None else hc  # critic width (the learner's), h = the actor columns' width
            self.l1, self.l2 = torch.nn.Linear(d, h), torch.nn.Linear(h, h)
            self.a2 = MLPAdapter(h, h, k)
            self.a3 = MLPAdapter(h, a, k, with_u=False)  # its U is inside action_net
            self.critic = torch.nn.Sequential(torch.nn.Linear(d, hc), torch.nn.ReLU(), torch.nn.Linear(hc, hc),
                                              torch.nn.ReLU())
            self.latent_dim_pi, self.latent_dim_vf = h + a, hc

        def prev_hidden(self, x):
            h1s, h2s = [], []
            with torch.no_grad():
                for c in self.prev:
                    h1, h2 = c.hidden(x, h1s[:], h2s[:])
                    h1s.append(h1)
                    h2s.append(h2)
            return h1s, h2s

        def hidden(self, x, h1s, h2s):  # as a frozen column for the next tasks
            h1 = F.relu(self.l1(x))
            return h1, F.relu(self.l2(h1) + self.a2(h1s))

        def forward_actor(self, x):
            h1s, h2s = self.prev_hidden(x)
            _, h2 = self.hidden(x, h1s, h2s)
            return torch.cat([h2, self.a3(h2s)], dim=-1)

        def forward_critic(self, x):
            return self.critic(x)

        def forward(self, x):
            return self.forward_actor(x), self.forward_critic(x)

    class PNNPolicy(ActorCriticPolicy):
        def __init__(self, *args, prev_ref=None, hidden_width=64, critic_width=None, **kwargs):
            self.prev_ref, self.hidden_width, self.critic_width = prev_ref, hidden_width, critic_width
            super().__init__(*args, **kwargs)

        def _build_mlp_extractor(self) -> None:
            self.mlp_extractor = PNNExtractor(self.features_dim, self.prev_ref[0], self.hidden_width,
                                              int(self.action_space.n), self.critic_width)

    return PNNPolicy


# ---------------------------------------------------------------------------
# PPO orchestration (run_discrete_continual_rl.py --algo ppo)
# ---------------------------------------------------------------------------
def train_ppo(args, seed_dir: Path, names: list[str], n_states: int, features: np.ndarray, recorder, vec_env, model,
              actor, ppo_settings: dict, n_envs: int, make_plain_model) -> None:
    """Sequential PPO with single-task networks, PNN or PackNet. ``model``/``actor`` are the plain learner's model and
    actor (Sequential of policy_net + action_net); ``make_plain_model(k)`` builds a fresh model exactly as task 1's."""
    from purl.experiments import ppo_continual_baselines as ppo_baselines
    from stable_baselines3.common.callbacks import BaseCallback

    K = len(names)
    tables = [torch.as_tensor(features[k * n_states:(k + 1) * n_states]) for k in range(K)]
    records = Records(seed_dir / "continual_method.json")
    rollout = ppo_settings["n_steps"] * n_envs
    state = {"task": 0}
    models = [model]
    masks = None
    if args.method == "packnet":
        masks = PackNetMasks([actor[0], actor[2], actor[4]], K)
        model.project_gradient = masks.mask_gradients  # before gradient clipping

        def new_optimizer() -> None:
            p = model.policy
            p.optimizer = p.optimizer_class(p.parameters(), lr=model.lr_schedule(1), **p.optimizer_kwargs)
            p.optimizer.register_step_post_hook(lambda *_: masks.restore())

        model.policy.optimizer.register_step_post_hook(lambda *_: masks.restore())

    def policy(k: int) -> np.ndarray:
        i = min(k, state["task"])
        with torch.no_grad():
            if masks is not None:  # as SB3's Categorical, so the evaluation is bitwise the plain learner's
                logits = masks.view_forward(tables[k], i)
                return torch.distributions.Categorical(logits=logits).probs.numpy().astype(np.float64)
            m = models[i]
            return m.policy.get_distribution(tables[k]).distribution.probs.numpy().astype(np.float64)

    class Curve(BaseCallback):
        def __init__(self, stage: str):
            super().__init__()
            self.stage = stage

        def _on_step(self) -> bool:
            return True

        def _on_rollout_start(self) -> None:
            if self.num_timesteps - recorder.curve[-1]["timesteps"] >= args.eval_every:
                recorder.log(policy, self.num_timesteps, self.stage)

    def learn(m, steps: int, stage: str) -> None:
        m.learn(steps, callback=Curve(stage), reset_num_timesteps=False, progress_bar=False)

    recorder.log(policy, 0, "init")
    total = 0
    for k, name in enumerate(names):
        state["task"] = k
        steps = args.steps_per_task
        if args.method in ("single", "pnn") and k:
            if args.method == "single":
                m = make_plain_model(k)  # same seed and settings as task 1's model
            else:
                for prev in models:
                    prev.policy.requires_grad_(False)
                prev_columns = [MlpColumn(models[0].policy)] + [p.policy.mlp_extractor for p in models[1:]]
                widths = {"hidden_width": models[0].policy.mlp_extractor.policy_net[0].out_features,
                          "critic_width": models[0].policy.mlp_extractor.value_net[0].out_features}
                m = ppo_baselines.ContinualPPO(
                    pnn_policy_class(), vec_env(k), seed=derived_seed(args.seed, k, TAG_COLUMN), device="cpu",
                    verbose=0, policy_kwargs={"prev_ref": [prev_columns], "activation_fn": torch.nn.ReLU, **widths},
                    **ppo_settings)
            m.num_timesteps = total
            models.append(m)
            learn(m, steps, name)
            record = {"task": k, "models": len(models), "params_per_model": [n_params(x.policy) for x in models],
                      "actor_params_per_model": [ppo_actor_params(x.policy) for x in models]}
        elif masks is not None:
            if k:
                model.set_env(vec_env(k))
                new_optimizer()
            last = k == K - 1
            retrain = 0 if last else int(round(args.packnet_retrain_fraction * steps / rollout)) * rollout
            masks.train_owner = k
            masks.start_phase()
            learn(model, steps - retrain, name)
            if retrain:
                if k == 0:
                    masks.biases_frozen = True
                masks.prune(k)
                new_optimizer()
                masks.start_phase()
                learn(model, retrain, name)
            record = {"task": k, "train_steps": steps - retrain, "retrain_steps": retrain,
                      "owned_fraction": masks.owned_fractions()}
        else:  # task 1 of single-task networks and PNN: the plain learner
            learn(model, steps, name)
            record = {"task": k, "models": 1}
        total = models[-1].num_timesteps if masks is None else model.num_timesteps
        records.add(record)
        tables_k = recorder.log(policy, total, f"end_{name}")
        torch.save({"models": [x.policy.state_dict() for x in models] if masks is None else
                    [model.policy.state_dict()], "owners": None if masks is None else masks.owners},
                   seed_dir / f"model_after_{name}.pt")
        recorder.end_stage(name, tables_k)
