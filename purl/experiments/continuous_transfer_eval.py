"""Transfer of the discrete-state continual policies to continuous-state versions of the same task sequences.

The control suites (MountainCar, CartPole, Acrobot) were trained and evaluated exactly on finite MDPs that abstract the
Gymnasium dynamics (MountainCar: Voloshin bin resampling of MountainCar-v0 physics; CartPole: bin resampling of the
CartPole-v1 Euler step; Acrobot: midpoint discretisation of the Acrobot-v1 RK4 step). This script builds the same task
sequences on the CONTINUOUS state space (the exact Gymnasium physics, the tasks' start distributions, their goal and
failure predicates evaluated on the continuous state) and evaluates the trained policies in them by Monte Carlo, with
no further training: a policy observes the cell of the continuous state and acts by the greedy action of its stored
per-cell table (``probs_after_<task>.npy``, shape [K tasks, n_states, A]: row k is the policy under task k's id).

Goal sets. ``--goal-mode predicate`` (default) uses the tasks' continuous definitions (e.g. MountainCar right_flag:
x >= 0.5; valley_park: x in [-0.65, -0.4] and |v| <= 8e-4; CartPole left: x < -1.2 with |theta| < 0.06, |theta_dot| <
0.6; Acrobot up_left: tip height > 1 and tip abscissa < -0.3). ``--goal-mode cells`` instead uses the union of the
discrete goal cells (the goal the policies were trained for, which the midpoint convention derives from the predicate),
so that only the dynamics differ from the training MDP.

Returns follow the exact evaluator: cost -1 per step outside the goal, 0 in the goal (absorbing), -fail_cost per step
after a failure (absorbing), over H = 200 steps; the goal probability is the probability of being in the goal at any
step t <= H. Both the final policy (after the last task; what the paper's tables report) and each task's own-stage
policy are evaluated. The exact discrete values come from each seed's stages.json for comparison.

Outputs (``--out-dir``): <suite>.csv (one row per method, seed, task, stage, goal mode), <suite>_summary.md and a
figure per suite.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ.setdefault("MPLBACKEND", "Agg")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from purl import paths  # noqa: E402
import numpy as np  # noqa: E402

from purl.discrete_state_envs import finite_mdp  # noqa: E402
from purl.discrete_state_envs.acrobot import continual_mdp as acro  # noqa: E402
from purl.discrete_state_envs.cartpole import continual_mdp as cart  # noqa: E402
from purl.discrete_state_envs.mountain_car import continual_tasks  # noqa: E402

METRICS_RUNS = paths.CONTROL / "control_crl_metrics_20261112/runs"
SUITES = {  # suite -> (runs folder, method labels in table order)
    "mountaincar": ["SAC", "LwF-0.1", "LwF-1", "LwF-10", "LwF-100", "CLEAR", "GEM", "A-GEM", "EWC", "SI", "MAS", "PC",
                    "PnC", "Certified-0.9", "Certified-1.0", "PPO"],
    "cartpole": ["SAC", "LwF-0.1", "LwF-1", "LwF-100", "CLEAR", "GEM", "A-GEM", "EWC", "SI", "MAS", "PC", "PnC",
                 "Certified-0.9"],
    "acrobot_ppo": ["PPO", "LwF-0.1", "LwF-1", "LwF-100", "CLEAR", "GEM", "A-GEM", "EWC", "SI", "MAS", "PC", "PnC",
                    "Certified-0.9"],
}
PRETTY = {"SAC": "Fine-tuning (SAC)", "PPO": "Fine-tuning (PPO)", "LwF-0.1": "LwF (λ=0.1)", "LwF-1": "LwF (λ=1)",
          "LwF-10": "LwF (λ=10)", "LwF-100": "LwF (λ=100)", "CLEAR": "CLEAR", "GEM": "GEM", "A-GEM": "A-GEM",
          "EWC": "EWC", "SI": "SI", "MAS": "MAS", "PC": "PC", "PnC": "P&C", "Certified-0.9": "PURL (ρ=0.9)",
          "Certified-1.0": "PURL (ρ=1)"}
SEED_TAG = 7_340_033 + 101  # private to this evaluation
TAG = ""  # output-file suffix (set from --tag)


# ----------------------------------------------------------------------------- continuous task suites
class ContinuousTask:
    """start(rng, n) -> states (n, d); step(states, actions); goal(states); fail(states); cells(states); fail_cost."""


class MountainCarCont(ContinuousTask):
    def __init__(self, env: continual_tasks.ContinualMountainCarEnv, goal_mode: str) -> None:
        self.env, self.task, self.goal_mode = env, env.task, goal_mode
        self.fail_cost = 1.0

    def start(self, rng, n):
        low, high = self.task.start_position_range
        return np.stack([rng.uniform(low, high, n), np.zeros(n)], 1)

    def step(self, s, a):
        x, v = self.env.step_physics(s[:, 0], s[:, 1], a)
        return np.stack([x, v], 1)

    def cells(self, s):
        return self.env.discretize_states(s[:, 0], s[:, 1])

    def goal(self, s):
        if self.goal_mode == "cells":
            return self.env.goal_states[self.cells(s)]
        t = self.task
        return (s[:, 0] >= t.goal_low) & (s[:, 0] <= t.goal_high) & (np.abs(s[:, 1]) <= t.goal_speed_max)

    def fail(self, s):
        return np.zeros(len(s), dtype=bool)


class GridTask(ContinuousTask):
    """CartPole / Acrobot: a finite_mdp.Task on a Grid plus the continuous step, start sampler and predicates."""

    def __init__(self, grid, task, step_fn, start_fn, goal_fn, fail_fn, goal_mode: str) -> None:
        self.grid, self.task, self._step, self._start, self._goal, self._fail = grid, task, step_fn, start_fn, goal_fn, fail_fn
        self.goal_mode, self.fail_cost = goal_mode, float(task.fail_cost)

    def start(self, rng, n):
        return self._start(rng, n)

    def step(self, s, a):
        return self._step(s, a)

    def cells(self, s):
        return self.grid.cells_of(s)

    def goal(self, s):
        return self.task.goal[self.cells(s)] if self.goal_mode == "cells" else self._goal(s)

    def fail(self, s):
        if self.goal_mode == "cells":
            return self.task.fail[self.cells(s)] | self._hard_fail(s)
        return self._fail(s)

    def _hard_fail(self, s):  # CartPole's out-of-bounds failure is part of the dynamics, not a cell label
        return np.zeros(len(s), dtype=bool)


def build_suite(suite: str, goal_mode: str):
    """Returns (tasks: list[ContinuousTask], task names, n_states, discrete models for the exact check)."""
    if suite == "mountaincar":
        envs = [continual_tasks.ContinualMountainCarEnv(t) for t in continual_tasks.FORGETTING_SEQUENCE]
        return [MountainCarCont(e, goal_mode) for e in envs], [t.name for t in continual_tasks.FORGETTING_SEQUENCE]
    if suite == "cartpole":
        seq = cart.CartPoleSequence()

        def start(lo, hi):
            return lambda rng, n: np.stack([rng.uniform(lo, hi, n)] + [rng.uniform(-0.05, 0.05, n) for _ in range(3)], 1)

        def upright(s):
            return (np.abs(s[:, 2]) < 0.06) & (np.abs(s[:, 3]) < 0.6)

        goals = [lambda s: (s[:, 0] < -1.2) & upright(s), lambda s: (s[:, 0] > 1.2) & upright(s),
                 lambda s: (np.abs(s[:, 0]) < 0.6) & (np.abs(s[:, 1]) < 1.2) & upright(s)]
        starts = [start(-0.05, 0.05), start(-0.05, 0.05), start(0.9, 1.5)]
        tasks = []
        for task, g, st in zip(seq.tasks, goals, starts):
            gt = GridTask(seq.grid, task, cart.step, st, g, cart.fails, goal_mode)
            gt._hard_fail = cart.fails
            tasks.append(gt)
        return tasks, [t.name for t in seq.tasks]
    if suite == "acrobot_ppo" or suite.startswith("acrobot"):
        seq = acro.AcrobotSequence() if suite in ("acrobot_ppo", "acrobot") else acrobot_variant(suite)

        def start(theta1):
            return lambda rng, n: np.stack([rng.uniform(theta1 - 0.1, theta1 + 0.1, n)]
                                           + [rng.uniform(-0.1, 0.1, n) for _ in range(3)], 1)

        def tip(s):
            t1, t2 = s[:, 0], s[:, 1]
            return -np.cos(t1) - np.cos(t1 + t2), np.sin(t1) + np.sin(t1 + t2)

        def up_left(s):
            h, x = tip(s)
            return (h > 1.0) & (x < -0.3)

        def up_right(s):
            h, x = tip(s)
            return (h > 1.0) & (x > 0.3)

        def rest(s):
            return (np.abs(s[:, 0]) < 0.8) & (np.abs(s[:, 1]) < 1.2) & (np.abs(s[:, 2]) < 2.0) & (np.abs(s[:, 3]) < 4.0)

        none = lambda s: np.zeros(len(s), dtype=bool)  # noqa: E731
        spec = [(up_left, up_right, start(0.0)), (up_right, up_left, start(0.0)), (rest, none, start(np.pi / 2))]
        tasks = [GridTask(seq.grid, task, acro.step, st, g, f, goal_mode) for task, (g, f, st) in zip(seq.tasks, spec)]
        return tasks, [t.name for t in seq.tasks]
    raise ValueError(suite)


class _GridOnly:
    """Grid and tasks of an Acrobot variant (runner suite name acrobot_<m|r><A>v<V>[n<N>]) without its kernel: the
    continuous tasks only need the cells, the predicates and the physics."""

    def __init__(self, angle_bins: int, velocity_bins: int) -> None:
        self.grid = finite_mdp.Grid((np.linspace(-np.pi, np.pi, angle_bins + 1), np.linspace(-np.pi, np.pi, angle_bins + 1),
                                     finite_mdp.geometric_edges(acro.MAX_VEL_1, velocity_bins, 1.4),
                                     finite_mdp.geometric_edges(acro.MAX_VEL_2, velocity_bins, 1.4)))
        n = self.grid.n_cells
        none = np.zeros(n, dtype=bool)
        self.tasks = [finite_mdp.Task(name, "", none, none, np.ones(n) / n) for name in ("up_left", "up_right", "rest")]


def acrobot_variant(name: str) -> _GridOnly:
    import re

    m = re.match(r"^acrobot_[mr](\d+)v(\d+)(?:n\d+)?$", name)
    if not m:
        raise ValueError(name)
    return _GridOnly(int(m.group(1)), int(m.group(2)))


# ----------------------------------------------------------------------------- Monte Carlo evaluation
def rollout(task: ContinuousTask, greedy: np.ndarray, rng, episodes: int, horizon: int) -> tuple[float, float, float]:
    """Mean return, goal probability and its standard error of the greedy table (n_states,) on the continuous task."""
    s = task.start(rng, episodes)
    ret = np.zeros(episodes)
    reached = np.zeros(episodes, dtype=bool)
    failed = np.zeros(episodes, dtype=bool)
    for _ in range(horizon):
        g = task.goal(s) & ~failed
        reached |= g
        failed |= task.fail(s) & ~reached
        active = ~reached & ~failed
        ret += np.where(reached, 0.0, np.where(failed, -task.fail_cost, -1.0))
        if not active.any():
            continue
        a = greedy[task.cells(s[active])]
        s = s.copy()
        s[active] = task.step(s[active], a)
    reached |= task.goal(s) & ~failed
    p = reached.mean()
    return float(ret.mean()), float(p), float(np.sqrt(p * (1 - p) / episodes))


def evaluate_suite(suite: str, goal_modes: list[str], episodes: int, out_dir: Path, seeds: list[int],
                   run_dirs: dict[str, Path] | None = None, grid_suite: str | None = None) -> None:
    """suite: the summary's suite key (mountaincar / cartpole / acrobot_ppo); run_dirs: label -> run folder (default:
    the metrics tree's links); grid_suite: the runner suite name whose grid the policies index (default = suite)."""
    rows = []
    horizon = 200
    built = {gm: build_suite(grid_suite or suite, gm) for gm in goal_modes}
    names = built[goal_modes[0]][1]
    K = len(names)
    labels = list(run_dirs) if run_dirs else SUITES[suite]
    for label in labels:
        run = run_dirs[label] if run_dirs else METRICS_RUNS / suite / label
        if not run.exists():
            print(f"[{suite}] {label}: missing ({run}), skipped", flush=True)
            continue
        for seed in seeds:
            sd = run / f"seed_{seed}"
            stages = json.loads((sd / "stages.json").read_text())
            tables = {name: np.load(sd / f"probs_after_{name}.npy") for name in names}
            for stage_kind in ("final", "own"):
                for k, name in enumerate(names):
                    stage = names[-1] if stage_kind == "final" else name
                    greedy = tables[stage][k].argmax(1)
                    exact_ret, exact_goal = stages[stage][f"{name}_return_greedy"], stages[stage][f"{name}_goal_greedy"]
                    for gm in goal_modes:
                        rng = np.random.default_rng(np.random.SeedSequence([SEED_TAG, seed, k, int(stage_kind == "own"),
                                                                           int(gm == "cells")]))
                        r, p, se = rollout(built[gm][0][k], greedy, rng, episodes, horizon)
                        rows.append({"suite": suite, "method": label, "seed": seed, "task": name, "stage": stage_kind,
                                     "goal_mode": gm, "cont_return": r, "cont_goal": p, "cont_goal_se": se,
                                     "exact_return": exact_ret, "exact_goal": exact_goal})
            print(f"[{suite}] {label} seed {seed} done", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{suite}{TAG}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarise(suite, rows, names, out_dir, episodes)


def ms(x):
    x = np.asarray(x, dtype=float)
    return f"{x.mean():.3f} ± {x.std(ddof=1) / np.sqrt(len(x)):.3f}" if len(x) > 1 else f"{x.mean():.3f}"


def summarise(suite: str, rows: list[dict], names: list[str], out_dir: Path, episodes: int) -> None:
    import matplotlib.pyplot as plt

    gms = sorted({r["goal_mode"] for r in rows}, key=lambda g: g != "predicate")
    lines = [f"# {suite}: discrete-state policies on the continuous-state task sequence",
             "", f"Greedy policies from the stored per-cell tables; {episodes} Monte Carlo episodes per (seed, task); "
             "mean ± s.e. over seeds. 'exact' = the finite-MDP evaluation of the same policy (stages.json); "
             "'cont' = the continuous-state environment (Gymnasium physics, task predicates on the continuous state"
             + ("; 'cells' = continuous dynamics with the discrete goal cells as the goal set)" if "cells" in gms else ")")
             + ". Final = policy after the last task; own = each task's policy right after its own stage.", ""]
    per_method = {}
    for stage in ("final", "own"):
        for gm in gms:
            lines += [f"## {stage} policy, goal mode `{gm}`: goal probability per task and final average", "",
                      "| Method | " + " | ".join(f"{n} exact | {n} cont" for n in names) + " | avg exact | avg cont | Δ (cont − exact) |",
                      "|---|" + "---:|" * (2 * len(names) + 3)]
            for label in list(dict.fromkeys(r["method"] for r in rows)):
                sel = [r for r in rows if r["method"] == label and r["stage"] == stage and r["goal_mode"] == gm]
                if not sel:
                    continue
                seeds = sorted({r["seed"] for r in sel})
                ex = np.array([[next(r["exact_goal"] for r in sel if r["seed"] == s and r["task"] == n) for n in names] for s in seeds])
                co = np.array([[next(r["cont_goal"] for r in sel if r["seed"] == s and r["task"] == n) for n in names] for s in seeds])
                cells = [f"{ms(ex[:, i])} | {ms(co[:, i])}" for i in range(len(names))]
                lines.append(f"| {PRETTY.get(label, label)} | " + " | ".join(cells)
                             + f" | {ms(ex.mean(1))} | {ms(co.mean(1))} | {ms(co.mean(1) - ex.mean(1))} |")
                per_method[(label, stage, gm)] = (ex.mean(1), co.mean(1))
            lines.append("")
    (out_dir / f"{suite}{TAG}_summary.md").write_text("\n".join(lines))
    # Figure: final policy, predicate goals: exact vs continuous final-average goal probability per method.
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42})
    labels = [l for l in dict.fromkeys(r["method"] for r in rows) if (l, "final", gms[0]) in per_method]
    fig, ax = plt.subplots(figsize=(3.33, 0.22 * len(labels) + 0.7))
    y = np.arange(len(labels))
    ex = np.array([per_method[(l, "final", gms[0])][0].mean() for l in labels])
    co = np.array([per_method[(l, "final", gms[0])][1].mean() for l in labels])
    co_se = np.array([per_method[(l, "final", gms[0])][1].std(ddof=1) / np.sqrt(len(per_method[(l, "final", gms[0])][1])) for l in labels])
    ax.barh(y + 0.19, ex, height=0.36, color="#9a9a9a", label="finite MDP (exact)")
    ax.barh(y - 0.19, co, height=0.36, color="#3b6fb6", xerr=co_se, error_kw={"lw": 0.6}, label="continuous (MC)")
    ax.set_yticks(y, [PRETTY.get(l, l) for l in labels])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("final average goal probability (greedy)")
    ax.set_title({"mountaincar": "MountainCar", "cartpole": "CartPole", "acrobot_ppo": "Acrobot"}[suite], fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{suite}{TAG}_transfer.{ext}", dpi=300)
    print("\n".join(lines[:4]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--suite", choices=list(SUITES), required=True)
    p.add_argument("--goal-modes", nargs="+", default=["predicate", "cells"], choices=["predicate", "cells"])
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--run-dirs", nargs="*", default=None, metavar="LABEL=PATH",
                   help="evaluate these run folders instead of the metrics tree's links (their config's suite sets the grid)")
    p.add_argument("--tag", default="", help="suffix for the output files")
    p.add_argument("--out-dir", type=Path,
                   default=paths.CONTROL / "continuous_transfer_20261113")
    args = p.parse_args()
    global TAG
    TAG = args.tag
    run_dirs = grid = None
    if args.run_dirs:
        run_dirs = {s.split("=", 1)[0]: Path(s.split("=", 1)[1]) for s in args.run_dirs}
        suites = {json.loads((d / "config.json").read_text())["suite"] for d in run_dirs.values()}
        assert len(suites) == 1, f"run dirs on different grids: {suites}"
        grid = suites.pop()
        if grid == "acrobot":
            grid = "acrobot_ppo"
    evaluate_suite(args.suite, args.goal_modes, args.episodes, args.out_dir, args.seeds, run_dirs, grid)


if __name__ == "__main__":
    main()
