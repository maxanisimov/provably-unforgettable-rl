#!/usr/bin/env python3
"""Ablation of the learned task specification of continual_confidence_bounds.py: how much each learned part (the
transitions, the reward function and goal set, the start distribution) loosens the certified bound.

    python continual_confidence_full_mdp.py --sequence acrobot --seed 0 --temperature 64

The data are the 1B transitions per task of confidence_bounds/billion (tau 1) and billion/tau64 (tau 64), regenerated
bit for bit: the same rollout probabilities, the same seed (1000 * seed + task) and the same 32,000 streams
(``Kernel.collect(..., with_starts=True)`` also counts the episode starts without changing the draws). Check: variant
A reproduces the stored 1B bound exactly.

Variants (undiscounted 200-step bound of the same certified regions / final actor; delta per task in brackets):
  A  transitions learned, delta_P = 0.01 (continual_confidence_bounds.py --known-spec; the stored bound)
  B  transitions learned, delta_P = 0.008 (the rest of the 0.01 goes to the reward and the start distribution)
  C  B + reward and goal set learned
  D  B + start distribution learned (delta_mu = 0.001)
  E  B + reward, goal set and start distribution learned (delta 0.01 per task in total, joint 0.97 over 3 tasks):
     continual_confidence_bounds.py's default since 2026-12-16

The learned parts are ``certified_crl.confidence.learned_task_spec``:
- Reward: per (s, a), the lower end max(r_min, r_hat - (r_max - r_min) sqrt(x_r / (2 n_sa))) of a two-sided Hoeffding
  interval in the task's known reward range ([-1, 0] for Acrobot), x_r = log(2 S A N / delta_r) (union bound over
  pairs, both tails and counts; one-sided, log(S A N / delta_r), before 2026-12-16, the same bounds on Acrobot since
  r_hat = r_min); unvisited pairs get r_min. The rewards observed are the task's (-1 per step outside the goal).
- Goal set: a state counts as a goal (value 0 from then on) only if some transition entered it and the episode
  terminated there (TaskEnv's `terminated`: goal states only; a failure state does not terminate the episode, the
  collection merely stops there because its remaining cost is certain). Unobserved goals are treated as ordinary
  states, which can only lower the bound, since every reward is <= 0.
- Start distribution: KL (Chernoff) intervals on the start frequencies of the n_0 observed episode starts, union bound
  over all S states, both tails and every count up to N: x_mu = log(2 S N / (delta_mu / 2)); unobserved states may
  carry up to 1 - exp(-x_mu / n_0) each. The bound is the minimum of mu . L_0 over the set (exact pouring, as
  certified_crl.confidence.worst_expectation with every state in the window).
Output: artifacts/continual_figures_20261110/confidence_bounds/billion/full_mdp/<sequence>_tau<tau>_seed<k>.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from purl.experiments import continual_confidence_bounds as B  # noqa: E402
import numpy as np
import torch

from purl.certified_crl.confidence import Kernel, confidence_set, learned_task_spec, robust_values, worst_start

D = B.D
OUT = B.OUT / "billion" / "full_mdp"
N = 1_000_000_000
STREAMS = 32_000  # billion/: levels (64M, 1B) -> 64M // (10 * 200); 64M is a whole number of steps, so 1B alone matches
DELTA = B.DELTA
DELTA_P, DELTA_R, DELTA_MU = (B.DELTA_SPLIT[k] for k in ("transitions", "reward", "start"))
FIELDS = ["sequence", "temperature", "seed", "task_index", "task", "variant", "bound", "bound_known", "stored_bound",
          "n_starts", "start_cells_seen", "start_cells_true", "mu_in_set", "goal_cells_seen", "goal_cells_true",
          "reward_pairs_below_true", "visited_pairs", "start_mass_free"]


def run(sequence: str, seed: int, temperature: float, n: int = N, out: Path | None = None) -> None:
    from purl.experiments import mountaincar_certified_retention as M

    torch.set_num_threads(1)
    start = time.time()
    names, models, xs, A = D.load_known_model(sequence)
    K = len(names)
    run_dir = D.RUNS[sequence]["ours"] / f"seed_{seed}"
    stored_dir = B.OUT / "billion" if temperature == 1 else B.OUT / "billion" / "tau64"
    stored_name = f"{sequence}_seed{seed}.csv" if temperature == 1 else f"{sequence}_tau{temperature:g}_seed{seed}.csv"
    stored = {r["task"]: float(r["bound_confidence"]) for r in csv.DictReader(open(stored_dir / stored_name))
              if r["gamma"] == "1.0" and int(r["transitions"]) == N}
    inputs = B.full_inputs(sequence) if temperature != 1 else None
    window = B.WINDOW[sequence]
    rows = []
    for i, (name, m, x) in enumerate(zip(names, models, xs)):
        kernel = Kernel(m)
        if i < K - 1:
            region = torch.load(run_dir / f"region_after_{name}.pt")
            allowed = M.greedy_allowed(*([t.double() for t in region[k]] for k in ("lower", "upper")), x)
        else:
            state = torch.load(run_dir / f"model_after_{names[-1]}.pt")
            actor = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                                        torch.nn.ReLU(), torch.nn.Linear(64, A))
            actor.load_state_dict(state["actor"])
            theta = [p.detach().double() for p in actor.parameters()]
            allowed = M.greedy_allowed(theta, theta, x)
        probs = np.load(run_dir / f"probs_after_{name}.npy")[i]
        if temperature != 1:
            probs = B.rollout_probs(run_dir, name, inputs[i], A, temperature)
        [(counts, starts)] = kernel.collect(probs, [n], 1000 * seed + i, streams=STREAMS, with_starts=True)
        assert counts.sum() == n
        known = m.robust_greedy_value(allowed)

        # transitions only, at delta 0.01 (must reproduce the stored bound) and at delta_P
        L_a, _ = robust_values(m, confidence_set(kernel, counts, DELTA), allowed, 1.0, window)
        bound_a = float(m.mu @ L_a)
        assert n != N or abs(bound_a - stored[name]) < 1e-9, (name, bound_a, stored[name])
        cs = confidence_set(kernel, counts, DELTA_P)
        L_b, _ = robust_values(m, cs, allowed, 1.0, window)

        # reward, goal set and start distribution from the data
        spec, stats = learned_task_spec(m, kernel, counts, starts, DELTA_R, DELTA_MU)
        L_c, _ = robust_values(m, cs, allowed, 1.0, window, reward=spec["reward"], terminal=spec["terminal"])
        bounds = {"A": bound_a, "B": float(m.mu @ L_b), "C": float(m.mu @ L_c), "D": worst_start(L_b, spec["start"]),
                  "E": worst_start(L_c, spec["start"])}

        # diagnostics
        S, mu_set = m.n_states, spec["start"]
        lo_full, hi_full = np.zeros(S), np.full(S, float(mu_set["hi0"]))
        lo_full[mu_set["col"].numpy()], hi_full[mu_set["col"].numpy()] = mu_set["lo"].numpy(), mu_set["hi"].numpy()
        mu_true = m.mu.numpy()
        mu_in_set = bool(((mu_true >= lo_full - 1e-15) & (mu_true <= hi_full + 1e-15)).all())
        n_sa = np.bincount(kernel.row_of, weights=counts, minlength=kernel.rows)
        goal_pair = np.repeat(m.terminal.numpy(), A)  # never visited: the episode ends on entry
        below = (spec["reward"].reshape(-1).numpy() < m.reward.reshape(-1).numpy() - 1e-12) & ~goal_pair
        common = {"sequence": sequence, "temperature": temperature, "seed": seed, "task_index": i, "task": name,
                  "bound_known": known, "stored_bound": stored[name], "n_starts": stats["n_starts"],
                  "start_cells_seen": stats["start_cells"], "start_cells_true": int((mu_true > 0).sum()),
                  "mu_in_set": mu_in_set, "goal_cells_seen": stats["goals_seen"],
                  "goal_cells_true": int(m.terminal.sum()), "reward_pairs_below_true": int(below.sum()),
                  "visited_pairs": int((n_sa > 0).sum()), "start_mass_free": stats["start_mass_free"]}
        rows += [{**common, "variant": v, "bound": b} for v, b in bounds.items()]
        print(f"{sequence} tau {temperature:g} seed {seed} {name}: " + ", ".join(f"{v} {b:.2f}" for v, b in bounds.items())
              + f" (known {known:.2f}); starts {common['n_starts']} over {common['start_cells_seen']} cells (true "
              f"{common['start_cells_true']}, mu in set {mu_in_set}), goals seen {common['goal_cells_seen']}/"
              f"{common['goal_cells_true']}, reward pairs below true {common['reward_pairs_below_true']} "
              f"({time.time() - start:.0f} s)", flush=True)
    out = out or (OUT if n == N else OUT / f"smoke_{n}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{sequence}_tau{temperature:g}_seed{seed}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sequence", choices=("mountaincar", "cartpole", "acrobot"), default="acrobot")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--n", type=int, default=N, help="smoke test: fewer transitions (no stored-bound check)")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: billion/full_mdp[/smoke_<n>])")
    args = parser.parse_args()
    run(args.sequence, args.seed, args.temperature, args.n, args.out)


if __name__ == "__main__":
    main()
