#!/usr/bin/env python3
"""Certified lower bounds of certified retention on MountainCar, CartPole and Acrobot under an UNKNOWN transition
model: the robust value over each certified region and over a confidence set of MDPs, as for FrozenLake 5x5.

    python continual_confidence_bounds.py --sequence {mountaincar,cartpole,acrobot} --seed 0
    python continual_confidence_bounds.py --report

The runs certified their regions against the exact model, so the bounds in the AAAI figures hold with probability
1 but assume known dynamics. Here the same regions are re-certified against a confidence set built from data:

- Data. The runs saved no transition logs, so for each task i the policy saved after training on task i (its
  sampled policy, ``probs_after_<task i>.npy``) is rolled out in task i from the start distribution, episodes ending
  at the goal, in an absorbing failure state or after 200 steps. Next states are drawn from the task's own kernel
  (the environment's transition distribution); the learner sees only the sampled transitions. Data sizes 1M (about
  each task's training budget), 4M, 16M and 64M transitions, nested prefixes of one stream. The rollouts run as
  parallel streams, few enough that each stream completes at least 10 full-horizon episodes by the smallest data size
  (``Kernel.collect``; 500 streams for 1M and horizon 200). Results before 2026-11-19 used 65,536 streams, so 1M and 4M
  were only the first ~15 and ~61 steps of 65,536 episodes; ``--streams 65536`` reproduces them.
- Confidence set (``task_models.confidence_model`` of the FrozenLake pipeline): per (s, a, s') a KL (Chernoff)
  interval on P(s' | s, a), with a union bound over all S * A * S entries, both tails and every count up to the
  total: x = log(2 S A S N / (delta_P / 2)). Unobserved successors have [0, 1 - exp(-x / n_sa)], unvisited pairs
  [0, 1].
- The rest of the task is learned from the same data too (default since 2026-12-16; ``certified_crl.confidence.
  learned_task_spec``), with delta = 0.01 per task in total (joint 1 - 3 delta = 0.97 over the 3 tasks), split
  delta_P = 0.008 (transitions), 0.001 (reward) and 0.001 (start distribution):
  * reward: per (s, a) the lower end of a two-sided Hoeffding interval in the task's known reward range
    [min r, max r] (<= 0), union bound over pairs, both tails and counts; unvisited pairs get min r;
  * goal set: only the goal states some episode was seen to terminate in (unobserved goals count as ordinary
    states, a lower bound since every reward is <= 0);
  * start distribution: KL intervals on the episode starts, union bound over all S states, both tails and every
    count up to N; the bound is the minimum of mu . L_0 over that set.
  ``--known-spec`` treats the reward, the goal set and the start distribution as known and learns only the
  transitions with delta_P = 0.01 (the behaviour before 2026-12-16; it reproduces every earlier CSV). The ``spec``
  column records which (``learned`` / ``known``; CSVs without it are ``known``).
- Bound. L_t(s) = min over the region's allowed greedy actions a (interval bound propagation, ``greedy_allowed``) of
  r(s) + gamma * min_{P in set} E_P[L_{t+1}(S')], 200 steps; bound = mu . L_0 (learned: r, the goal set and mu
  replaced as above). Task i < K uses
  ``region_after_<task i>.pt`` (every later actor lies in it), the last task its final actor (point box), as in the
  figures. The inner minimum pours the free probability mass into the lowest-valued states first, exactly as
  ``adapt_certified.interval_min``, but sparsely: over the observed successors plus a window of the W lowest-valued
  states, with any mass left over placed at the (W+1)-th lowest value. That is a lower bound on the exact minimum,
  so the certificate stays sound (W = S - 1 for MountainCar, where it is exact).

``--temperature tau`` (optional) collects the data with the trained actor's softmax at temperature tau instead: the
logits of the actor saved after task i (``model_after_<task i>.pt``) are recomputed on every state of task i and divided
by tau (tau = 1 reproduces ``probs_after_<task i>.npy``, which is checked). More random rollouts cover more
state-action pairs; the certified regions and policies are unchanged, only the data behind the confidence sets differ.
Output then goes to confidence_bounds/temperature/<sequence>_tau<tau>_seed<k>.csv.

Discounted (gamma 0.99, the figures' metric) and undiscounted (the runs' certificates) bounds are both reported, with
the known-model bound and the exact return for comparison. Writes
artifacts/continual_figures_20261110/confidence_bounds/<sequence>_seed<k>.csv; --report merges them into
confidence_bounds.csv and prints a summary. An existing CSV of the other spec is not overwritten without --overwrite.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from purl.plots import continual_figure_data as D  # noqa: E402
from purl.certified_crl.confidence import (  # noqa: E402, F401
    DELTA_SPLIT,
    Kernel,
    confidence_set,
    exact_set,
    kl_interval,
    learned_task_spec,
    robust_bound,
    worst_expectation,
)

OUT = D.OUT / "confidence_bounds"
LEVELS = (1_000_000, 4_000_000, 16_000_000, 64_000_000)
DELTA = 0.01  # per task, in total
GAMMAS = (0.99, 1.0)
WINDOW = {"mountaincar": None, "cartpole": 256, "acrobot": 64}  # None: every state (exact)
FIELDS = ["sequence", "seed", "task_index", "task", "transitions", "gamma", "bound_confidence", "bound_known",
          "own_return", "floor_mass", "visited_pairs", "log_term", "spec", "n_starts", "start_mass_free", "goals_seen"]


def full_inputs(sequence: str) -> list[np.ndarray]:
    """Actor inputs of every state of each task (the rows of probs_after_<task>.npy), as in load_known_model."""
    if sequence == "mountaincar":
        from purl.experiments import run_voloshin_mountaincar_continual_rl as mc

        from purl.discrete_state_envs.mountain_car import continual_tasks

        envs = continual_tasks.make_task_sequence(mc.SEQUENCE)
        return [mc.feature_table(env, k, "onehot") for k, env in enumerate(envs)]
    from purl.experiments import run_discrete_continual_rl as runner

    suite = runner.load_suite(sequence)
    table, S = runner.feature_table(suite, "onehot"), suite.n_states
    return [table[k * S:(k + 1) * S] for k in range(len(suite.tasks))]


def rollout_probs(run_dir: Path, name: str, inputs: np.ndarray, A: int, temperature: float) -> np.ndarray:
    """softmax(f(s) / temperature) of the actor saved after task `name`, on every state."""
    state = torch.load(run_dir / f"model_after_{name}.pt")
    actor = torch.nn.Sequential(torch.nn.Linear(inputs.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                                torch.nn.ReLU(), torch.nn.Linear(64, A))
    actor.load_state_dict(state["actor"])
    with torch.no_grad():
        logits = actor(torch.as_tensor(inputs, dtype=torch.float32)).double()
    return torch.softmax(logits / temperature, dim=1).numpy()


def output_path(sequence: str, seed: int, temperature: float | None, out_tag: str | None) -> Path:
    out = OUT if temperature is None else OUT / "temperature"
    if out_tag:
        out = OUT / out_tag
    return out / (f"{sequence}_seed{seed}.csv" if temperature is None else f"{sequence}_tau{temperature:g}_seed{seed}.csv")


def run(sequence: str, seed: int, temperature: float | None = None, run_dir: Path | None = None,
        levels: tuple[int, ...] = LEVELS, out_tag: str | None = None, streams: int | None = None,
        known_spec: bool = False, overwrite: bool = False) -> None:
    from purl.experiments import mountaincar_certified_retention as M

    torch.set_num_threads(1)
    start = time.time()
    spec_name = "known" if known_spec else "learned"
    path = output_path(sequence, seed, temperature, out_tag)
    if path.exists() and not overwrite:
        with path.open() as handle:
            previous = {r.get("spec") or "known" for r in csv.DictReader(handle)}
        if previous - {spec_name}:
            raise SystemExit(f"{path} holds {'/'.join(sorted(previous))}-spec bounds; pass --overwrite to replace them "
                             f"with {spec_name}-spec ones, or --out-tag to write elsewhere")
    names, models, xs, A = D.load_known_model(sequence)
    K = len(names)
    custom = run_dir is not None  # another certified run than the figures' (its own-stage return is not reported)
    run_dir = (Path(run_dir) if custom else D.RUNS[sequence]["ours"]) / f"seed_{seed}"
    stage_rows = [] if custom else [r for r in D.load_rows(sequence) if r["method"] == "ours" and r["seed"] == seed]
    window = WINDOW[sequence]
    inputs = full_inputs(sequence) if temperature is not None else None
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
        known = {g: D.robust_return(m, allowed, g) if g < 1 else m.robust_greedy_value(allowed) for g in GAMMAS}
        # the sparse worst expectation with lo = hi = P must reproduce the known-model bound
        check, _ = robust_bound(m, exact_set(kernel, m), allowed, GAMMAS[0], window)
        assert abs(check - known[GAMMAS[0]]) < 1e-6, (sequence, seed, name, check, known[GAMMAS[0]])
        own = float("nan") if custom else next(r["return"] for r in stage_rows if r["task_index"] == i and r["stage"] == i)
        probs = np.load(run_dir / f"probs_after_{name}.npy")[i]
        if temperature is not None:
            # the saved table is the actor's softmax at temperature 1: recomputing it must agree
            assert np.abs(rollout_probs(run_dir, name, inputs[i], A, 1.0) - probs).max() < 1e-5, (seed, name)
            probs = rollout_probs(run_dir, name, inputs[i], A, temperature)
        snapshots = kernel.collect(probs, levels, seed=1000 * seed + i, streams=streams, with_starts=True)
        for level, (counts, starts) in zip(levels, snapshots):
            if known_spec:
                cs = confidence_set(kernel, counts, DELTA)
                spec, stats = {}, {"n_starts": "", "start_mass_free": "", "goals_seen": ""}
            else:
                cs = confidence_set(kernel, counts, DELTA_SPLIT["transitions"])
                spec, stats = learned_task_spec(m, kernel, counts, starts, DELTA_SPLIT["reward"], DELTA_SPLIT["start"])
                stats = {k: stats[k] for k in ("n_starts", "start_mass_free", "goals_seen")}
            for g in GAMMAS:
                bound, floor_mass = robust_bound(m, cs, allowed, g, window, **spec)
                assert bound <= known[g] + 1e-9, (sequence, seed, name, level, g, bound, known[g])
                rows.append({**({"temperature": temperature} if temperature is not None else {}),
                             "sequence": sequence, "seed": seed, "task_index": i, "task": name, "transitions": level,
                             "gamma": g, "bound_confidence": bound, "bound_known": known[g],
                             "own_return": own if g < 1 else float("nan"), "floor_mass": floor_mass,
                             "visited_pairs": cs["visited_pairs"], "log_term": cs["log_term"], "spec": spec_name,
                             **stats})
            print(f"{sequence} seed {seed} {name} {level / 1e6:.0f}M: discounted bound "
                  f"{rows[-2]['bound_confidence']:.2f} (known {known[GAMMAS[0]]:.2f}, return {own:.2f}); "
                  f"undiscounted {rows[-1]['bound_confidence']:.2f} (known {known[1.0]:.2f}); "
                  f"{cs['visited_pairs']} of {kernel.rows} pairs visited, {spec_name} spec "
                  f"({time.time() - start:.0f} s)", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS if temperature is None else ["temperature", *FIELDS])
        writer.writeheader()
        writer.writerows(rows)


def report() -> None:
    rows = []
    for path in sorted(OUT.glob("*_seed*.csv")):
        with path.open() as handle:
            rows += list(csv.DictReader(handle))
    for r in rows:
        r["spec"] = r.get("spec") or "known"  # CSVs written before 2026-12-16
    with (OUT.parent / "confidence_bounds.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        for k in ("bound_confidence", "bound_known", "own_return", "gamma", "floor_mass"):
            r[k] = float(r[k])
    for sequence in ("mountaincar", "cartpole", "acrobot"):
        mine = [r for r in rows if r["sequence"] == sequence]
        if not mine:
            continue
        seeds = sorted({r["seed"] for r in mine})
        names = list(dict.fromkeys(r["task"] for r in sorted(mine, key=lambda r: int(r["task_index"]))))
        specs = sorted({r["spec"] for r in mine})
        print(f"\n{sequence} ({len(seeds)} seeds, {'/'.join(specs)} spec), mean over seeds; tasks: {' / '.join(names)}")
        if len(specs) > 1:
            print("  WARNING: the seeds mix specs; confidence_bounds.csv (and the figures) mix them too")
        for g in GAMMAS:
            sel = [r for r in mine if r["gamma"] == g]
            known = [np.mean([r["bound_known"] for r in sel if r["task"] == n and r["transitions"] == str(LEVELS[0])])
                     for n in names]
            print(f"  gamma {g:g}: known-model bound {' / '.join(f'{v:8.2f}' for v in known)}")
            if g < 1:
                own = [np.mean([r["own_return"] for r in sel if r["task"] == n and r["transitions"] == str(LEVELS[0])])
                       for n in names]
                print(f"             return (own stage) {' / '.join(f'{v:8.2f}' for v in own)}")
            for level in LEVELS:
                vals = [np.mean([r["bound_confidence"] for r in sel if r["task"] == n and r["transitions"] == str(level)])
                        for n in names]
                floor = max(r["floor_mass"] for r in sel if r["transitions"] == str(level))
                print(f"    {level / 1e6:3.0f}M transitions: confidence bound {' / '.join(f'{v:8.2f}' for v in vals)}"
                      f"   (max mass past the window {floor:.1e})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sequence", choices=("mountaincar", "cartpole", "acrobot"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--temperature", type=float, default=None,
                        help="collect the data with the trained actor's softmax at this temperature")
    parser.add_argument("--run-dir", type=Path, default=None,
                        help="certified run to bound instead of the figures' (continual_figure_data.RUNS)")
    parser.add_argument("--levels", type=int, nargs="+", default=list(LEVELS), help="data sizes (transitions)")
    parser.add_argument("--out-tag", default=None, help="write to confidence_bounds/<tag>/ instead")
    parser.add_argument("--streams", type=int, default=None,
                        help="parallel rollout streams (default: Kernel.collect's, whole episodes; 65536 = before 2026-11-19)")
    parser.add_argument("--known-spec", action="store_true",
                        help="learn only the transitions (delta 0.01); reward, goal set and start distribution known "
                             "(the default before 2026-12-16)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing CSV of the other spec")
    args = parser.parse_args()
    if args.report:
        report()
    else:
        run(args.sequence, args.seed, args.temperature, args.run_dir, tuple(args.levels), args.out_tag, args.streams,
            args.known_spec, args.overwrite)


if __name__ == "__main__":
    main()
