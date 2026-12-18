"""Unconstrained sequential fine-tuning on a continual task sequence, by exact policy gradient.

python sequential_finetuning.py                            # MLP, seeds 0-4, FORGETTING_SEQUENCE
python sequential_finetuning.py --policy tabular --seeds 0
python sequential_finetuning.py --sequence task            # the earlier TASK_SEQUENCE
python sequential_finetuning.py --joint                    # one policy trained on all tasks at once
python sequential_finetuning.py --task-input               # the MLP also sees a one-hot task id

A stationary softmax policy is trained on each task in turn, starting from the
previous task's parameters, with no constraint, penalty or replay. The objective
is the exact expected 200-step return from the task's start distribution,
J = mu^T V_0 with V_t = r + P_pi V_{t+1}, differentiated through the exact kernel,
so the results have no sampling noise. After each task the script reports the
exact return and goal probability of the policy on every task.

Policies:
- ``mlp``: 2 x 64 tanh network on the bin indices scaled to [-1, 1], as in the
  repository's PPO runs.
- ``tabular``: one logit per state and action, starting at zero, so every seed
  is the same run.

With ``--task-input`` the MLP also receives a one-hot task id, so one network can
represent a different policy per task; its weights are still shared.

Needs torch, which requirements.txt does not list.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

if __package__:
    from .continual_tasks import FORGETTING_SEQUENCE, TASK_SEQUENCE, make_task_sequence
    from .exact_transitions import exact_transition_matrix
else:
    from continual_tasks import FORGETTING_SEQUENCE, TASK_SEQUENCE, make_task_sequence
    from exact_transitions import exact_transition_matrix

SEQUENCES = {"forgetting": FORGETTING_SEQUENCE, "task": TASK_SEQUENCE}


class ExactTask:
    """Exact kernel, cost and start distribution of one task, as torch tensors."""

    def __init__(self, env, horizon: int) -> None:
        self.name = env.task.name
        self.horizon = horizon
        self.P = torch.tensor(exact_transition_matrix(env))  # (S, A, S)
        self.r = torch.tensor(np.where(env.goal_states, 0.0, -1.0))
        self.mu = torch.tensor(env.initial_state_distribution())
        self.goal = torch.tensor(env.goal_states)

    def expected_return(self, pi: torch.Tensor) -> torch.Tensor:
        """mu^T V_0 for the stationary policy ``pi[s, a]``, differentiable in ``pi``."""
        P_pi = torch.einsum("sa,sat->st", pi, self.P)
        V = torch.zeros_like(self.r)
        for _ in range(self.horizon):
            V = self.r + P_pi @ V
        return self.mu @ V

    @torch.no_grad()
    def goal_probability(self, pi: torch.Tensor) -> float:
        P_pi = torch.einsum("sa,sat->st", pi, self.P)
        d = self.mu.clone()
        for _ in range(self.horizon):
            d = d @ P_pi
        return float(d[self.goal].sum())


class MLPPolicy(torch.nn.Module):
    def __init__(self, n_position_bins: int, n_velocity_bins: int, n_tasks: int = 0) -> None:
        super().__init__()
        self.n_tasks = n_tasks
        i, j = np.divmod(np.arange(n_position_bins * n_velocity_bins), n_velocity_bins)
        self.register_buffer(
            "features",
            torch.tensor(
                np.stack([i / (n_position_bins - 1), j / (n_velocity_bins - 1)], 1) * 2 - 1
            ),
        )
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2 + n_tasks, 64), torch.nn.Tanh(),
            torch.nn.Linear(64, 64), torch.nn.Tanh(),
            torch.nn.Linear(64, 3),
        )

    def forward(self, task: int = 0) -> torch.Tensor:
        """Logits ``[s, a]``; ``task`` is ignored without a task input."""
        x = self.features
        if self.n_tasks:
            one_hot = torch.zeros(x.shape[0], self.n_tasks)
            one_hot[:, task] = 1.0
            x = torch.cat([x, one_hot], 1)
        return self.net(x)


class TabularPolicy(torch.nn.Module):
    def __init__(self, n_states: int) -> None:
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(n_states, 3))

    def forward(self, task: int = 0) -> torch.Tensor:
        return self.logits


def evaluate(model: torch.nn.Module, tasks: list[ExactTask]) -> dict[str, dict[str, float]]:
    """Exact return and goal probability on every task, sampled and greedy."""
    metrics = {}
    with torch.no_grad():
        for k, task in enumerate(tasks):
            logits = model(k)
            policies = {
                "": torch.softmax(logits, 1),
                "_greedy": torch.nn.functional.one_hot(logits.argmax(1), 3).double(),
            }
            metrics[task.name] = {
                f"{metric}{suffix}": value
                for suffix, pi in policies.items()
                for metric, value in (
                    ("return", float(task.expected_return(pi))),
                    ("goal", task.goal_probability(pi)),
                )
            }
    return metrics


def train(
    model: torch.nn.Module, tasks: list[ExactTask], ids: list[int], iterations: int, lr: float
) -> None:
    """Adam ascent on the mean exact return over ``tasks``, whose task ids are ``ids``."""
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(iterations):
        loss = -sum(
            task.expected_return(torch.softmax(model(k), 1)) for k, task in zip(ids, tasks)
        ) / len(tasks)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()


def run(args: argparse.Namespace, seed: int, tasks: list[ExactTask], env) -> list[dict]:
    torch.manual_seed(seed)
    if args.policy == "mlp":
        n_tasks = len(tasks) if args.task_input else 0
        model = MLPPolicy(env.n_position_bins, env.n_velocity_bins, n_tasks)
    else:
        model = TabularPolicy(env.n_states)
    stages = [("init", [])]
    if args.joint:
        stages.append(("joint", list(range(len(tasks)))))
    else:
        stages += [(f"after_{task.name}", [k]) for k, task in enumerate(tasks)]
    rows = []
    for stage, ids in stages:
        if ids:
            iterations = args.iterations * len(ids)
            train(model, [tasks[k] for k in ids], ids, iterations, args.lr)
        rows.append({"seed": seed, "stage": stage, "metrics": evaluate(model, tasks)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sequence", choices=sorted(SEQUENCES), default="forgetting")
    parser.add_argument("--policy", choices=("mlp", "tabular"), default="mlp")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--iterations", type=int, default=400, help="per task (x tasks with --joint)")
    parser.add_argument("--lr", type=float, default=None, help="default 1e-2 (mlp), 0.1 (tabular)")
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--joint", action="store_true", help="train on all tasks at once instead")
    parser.add_argument("--task-input", action="store_true", help="give the MLP a one-hot task id")
    parser.add_argument("--out", help="write all rows to this JSON file")
    args = parser.parse_args()
    args.lr = args.lr if args.lr is not None else (1e-2 if args.policy == "mlp" else 0.1)
    if args.task_input and args.policy != "mlp":
        parser.error("--task-input needs --policy mlp; a table per task would share nothing.")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)

    envs = make_task_sequence(SEQUENCES[args.sequence])
    tasks = [ExactTask(env, args.horizon) for env in envs]
    rows = []
    for seed in args.seeds:
        start = time.time()
        rows += run(args, seed, tasks, envs[0])
        print(f"seed {seed} ({time.time() - start:.0f} s)")
        for row in rows[-(2 if args.joint else len(tasks) + 1):]:
            cells = "  ".join(
                f"{name}: {m['return']:7.2f} ({m['goal']:.3f})" for name, m in row["metrics"].items()
            )
            print(f"  {row['stage']:<26}{cells}")
    if args.out:
        with open(args.out, "w") as handle:
            json.dump({"args": vars(args), "rows": rows}, handle, indent=1)


if __name__ == "__main__":
    main()
