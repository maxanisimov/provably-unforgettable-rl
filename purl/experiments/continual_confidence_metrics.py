#!/usr/bin/env python3
"""Certified continual-RL metrics of a run certified on confidence sets (run_discrete_continual_rl.py or
run_voloshin_mountaincar_continual_rl.py --method certified --certificate-model confidence), from the data the run
collected (seed_<k>/data_<task>.npz) and nothing else.

    python continual_confidence_metrics.py --run-dir <run> --seed 0      # one seed -> <run>/confidence_metrics/
    python continual_confidence_metrics.py --run-dir <run> --summary     # summary.md over the finished seeds
    python continual_confidence_metrics.py --run-dir <run> --seed 0 --temperature 1   # fresh data -> confidence_metrics_tau1/

With --temperature the sets come instead from fresh rollouts (--transitions per task, default 1B, --streams 32,000)
of the actor saved after task i at that temperature, in task i, saved as confidence_metrics_tau<t>/data_seed<k>_<task>
.npz. The run's regions and actors are unchanged; any set that contains the true MDP bounds every region, so data
collected after training (or chosen by temperature) certify them just as soundly. Bounds from several temperatures
hold together only with a union bound (probability >= 1 - (number of sets) delta).

Per task i the run's data give a ConfidenceModel (the same delta split, window and data as the run's certificates; the
last task's data are collected too, only for these metrics). From the same sets, jointly with probability >= 1 - K
delta (0.97 for 3 tasks):
- lower bounds on the final policy's return on task i: the region saved after task i (every later actor lies in it;
  the figures' convention) and the final actor itself (point box);
- upper bounds U[l, i] on the return of the actor saved after task l >= i on task i (``robust_upper_value``: best
  transitions, upper reward, unseen states as possible goals).
Average performance AP >= mean_i l_i, and Average Forgetting AF = mean_{i<K-1} (max_{l>=i} R[l, i] - R[K-1, i])
<= mean_{i<K-1} (max_{l>=i} U[l, i] - L_final[i]). Returns are undiscounted (the certificates' horizon return) and are
normalised for reporting only, with control_crl_metrics_20261112/anchors.json (0 = worst, 1 = exact optimum). The
exact model is used only to report the achieved returns R[l, i] and check that every bound holds.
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
from purl import paths  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from purl.experiments import run_discrete_continual_rl as runner  # noqa: E402
from purl.certified_crl.bounds import greedy_allowed  # noqa: E402
from purl.certified_crl.confidence import ConfidenceModel, Kernel  # noqa: E402
from purl.certified_crl.exact_model import ExactTaskModel  # noqa: E402
from purl.certified_crl.networks import forward  # noqa: E402

ANCHORS = paths.CONTROL / "control_crl_metrics_20261112/anchors.json"
FIELDS = ["seed", "kind", "stage", "task_index", "task", "bound", "exact", "holds"]


def load_actor(path: Path, n_inputs: int, hidden: int, n_actions: int) -> list[torch.Tensor]:
    actor = torch.nn.Sequential(torch.nn.Linear(n_inputs, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden),
                                torch.nn.ReLU(), torch.nn.Linear(hidden, n_actions))
    actor.load_state_dict(torch.load(path)["actor"])
    return [p.detach().double() for p in actor.parameters()]


def load_tasks(config: dict):
    """(anchors key, exact task models, per-task feature tables, number of actions) of a CartPole / Acrobot run
    (config["suite"]) or of a MountainCar run (no suite: run_voloshin_mountaincar_continual_rl.py)."""
    if "suite" in config:
        suite = runner.load_suite(config["suite"])
        K, S = len(config["sequence"]), suite.n_states
        features = runner.feature_table(suite, config["task_input"])
        models = [ExactTaskModel.from_task_model(suite.model(k)) for k in range(K)]
        return config["suite"], models, [features[k * S:(k + 1) * S] for k in range(K)], suite.n_actions
    from purl.experiments import mountaincar_certified_retention as certified_retention
    from purl.experiments import run_voloshin_mountaincar_continual_rl as mc

    from purl.discrete_state_envs.mountain_car import continual_tasks

    envs = continual_tasks.make_task_sequence(mc.SEQUENCE)
    if list(mc.TASK_NAMES) != list(config["sequence"]):
        raise ValueError("the run's task sequence differs from FORGETTING_SEQUENCE")
    models = [certified_retention.mountain_car_task_model(env, mc.HORIZON) for env in envs]
    tables = [mc.feature_table(env, k, config["task_input"]) for k, env in enumerate(envs)]
    return "mountaincar", models, tables, envs[0].n_actions


def data_folder(temperature: float | None, transitions: int = 10**9, data_actor: str = "task") -> str:
    """The folder holding one data setting: the run's own data, or fresh rollouts at a temperature (suffixed with the
    data size if not 1B, and _final when the final actor collected them)."""
    if temperature is None:
        return "confidence_metrics"
    size = "" if transitions == 10**9 else f"_{transitions / 10**9:g}B"
    return f"confidence_metrics_tau{temperature:g}{size}" + ("_final" if data_actor == "final" else "")


def run_seed(run_dir: Path, seed: int, temperature: float | None = None, transitions: int = 10**9,
             streams: int = 32_000, data_actor: str = "task", count_bound: str = "union",
             collect_task: int | None = None, data_folder_name: str | None = None) -> None:
    """Bounds of one seed. data_actor "final": the fresh data of every task come from the final actor (the policy the
    final-policy bound is about) instead of the actor saved after the task. count_bound "peeling": the confidence
    sets' time-uniform count bound (certified_crl.confidence.log_term); the output folder gets a _peeling suffix, the
    data are shared. collect_task: only collect (and save) that task's data, for parallel collection.
    data_folder_name: certify on the data already in <run>/<data_folder_name>/data_seed<k>_<task>.npz (e.g. pooled
    from several collections; counts and starts add up) instead of a temperature's folder."""
    torch.set_num_threads(1)
    start = time.time()
    config = json.loads((run_dir / "config.json").read_text())
    settings = config["method_settings"]
    if settings.get("certificate_model") != "confidence":
        raise SystemExit(f"{run_dir} was not certified on confidence sets")
    seed_dir = run_dir / f"seed_{seed}"
    if not (seed_dir / "done").exists():
        raise SystemExit(f"{seed_dir} is not finished")
    names, K = list(config["sequence"]), len(config["sequence"])
    _, exact, tables, n_actions = load_tasks(config)
    hidden = config["net_arch"][0]
    actors = [load_actor(seed_dir / f"model_after_{n}.pt", tables[0].shape[1], hidden, n_actions) for n in names]
    rows = []
    data_dir = run_dir / (data_folder_name or data_folder(temperature, transitions, data_actor))
    out = run_dir / (data_dir.name + ("_peeling" if count_bound == "peeling" else ""))
    data_dir.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)

    def add(kind, l, i, bound, achieved, holds):
        rows.append({"seed": seed, "kind": kind, "stage": l, "task_index": i, "task": names[i], "bound": bound,
                     "exact": achieved, "holds": holds})

    for i in range(K) if collect_task is None else [collect_task]:
        kernel = Kernel(exact[i])
        collector = actors[K - 1] if data_actor == "final" else actors[i]
        # the final actor is task K-1's own actor: its data are the task-actor data of the same setting
        saved = [data_dir / f"data_seed{seed}_{names[i]}.npz"]
        if data_actor == "final" and i == K - 1:
            saved.append(run_dir / data_folder(temperature, transitions) / f"data_seed{seed}_{names[i]}.npz")
        if data_folder_name is not None:  # given data (must exist)
            data = np.load(saved[0])
            counts, starts = data["counts"], data["starts"]
        elif temperature is None:  # the data the run collected after task i (its certificates' data)
            data = np.load(seed_dir / f"data_{names[i]}.npz")
            counts, starts = data["counts"], data["starts"]
        elif any(path.exists() for path in saved):  # collected earlier (or by a --collect-only job)
            data = np.load(next(path for path in saved if path.exists()))
            counts, starts = data["counts"], data["starts"]
        else:  # fresh rollouts of the collecting actor (the exact kernel only samples transitions)
            logits = forward(collector, torch.as_tensor(tables[i]).double())
            probs = torch.softmax(logits / temperature, dim=1).numpy()
            [(counts, starts)] = kernel.collect(probs, [transitions], seed=1000 * seed + i, streams=streams,
                                                with_starts=True)
            np.savez_compressed(saved[0], counts=counts, starts=starts)
        assert data_folder_name is not None or int(counts.sum()) == (transitions if temperature is not None
                                                                   else counts.sum())
        if collect_task is not None:
            print(f"seed {seed} {names[i]}: collected {int(counts.sum()):,} transitions ({time.time() - start:.0f} s)")
            return
        conf = ConfidenceModel(exact[i], kernel, counts, starts, settings["cert_window"], settings["delta_split"],
                               count_bound)
        x_conf = torch.as_tensor(tables[i]).double()[conf.live]
        x_true = torch.as_tensor(tables[i]).double()[exact[i].live]

        def achieved(theta):  # reporting only: the greedy policy's exact undiscounted return
            return exact[i].robust_greedy_value(greedy_allowed(theta, theta, x_true))

        if i < K - 1:
            region = torch.load(seed_dir / f"region_after_{names[i]}.pt")
            lower, upper = ([t.double() for t in region[k]] for k in ("lower", "upper"))
            bound = conf.robust_greedy_value(greedy_allowed(lower, upper, x_conf))
            final = achieved(actors[-1])
            add("region_lower", K - 1, i, bound, final, final >= bound - 1e-9)
        final_bound = conf.robust_greedy_value(greedy_allowed(actors[-1], actors[-1], x_conf))
        final = achieved(actors[-1])
        add("final_lower", K - 1, i, final_bound, final, final >= final_bound - 1e-9)
        if i < K - 1:
            for l in range(i, K):
                up = conf.robust_upper_value(greedy_allowed(actors[l], actors[l], x_conf))
                r = achieved(actors[l])
                add("stage_upper", l, i, up, r, r <= up + 1e-9)
        print(f"seed {seed} {names[i]}: " + ", ".join(f"{r['kind']}[{r['stage']}] {r['bound']:.2f} (exact "
                                                      f"{r['exact']:.2f})" for r in rows if r["task_index"] == i)
              + f" ({time.time() - start:.0f} s)", flush=True)
    with (out / f"seed_{seed}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def seed_metrics(run_dir: Path, folder: str = "confidence_metrics") -> dict:
    """{seed: {metric: value}} over the seeds with a <folder>/seed_<k>.csv (normalised returns)."""
    config = json.loads((run_dir / "config.json").read_text())
    K = len(config["sequence"])
    anch = json.loads(ANCHORS.read_text())[config.get("suite", "mountaincar")]
    b, u = np.array(anch["baseline"]), np.array(anch["optimum"])
    norm = lambda x, i: (x - b[i]) / (u[i] - b[i])
    per_seed = {}
    for path in sorted((run_dir / folder).glob("seed_*.csv")):
        rows = list(csv.DictReader(open(path)))
        get = lambda kind, l, i, key="bound": float(next(r[key] for r in rows if r["kind"] == kind
                                                         and int(r["stage"]) == l and int(r["task_index"]) == i))
        region = [norm(get("region_lower", K - 1, i), i) for i in range(K - 1)] + [norm(get("final_lower", K - 1, K - 1),
                                                                                        K - 1)]
        final = [norm(get("final_lower", K - 1, i), i) for i in range(K)]
        R = {(l, i): norm(get("stage_upper", l, i, "exact"), i) for i in range(K - 1) for l in range(i, K)}
        U = {(l, i): norm(get("stage_upper", l, i), i) for i in range(K - 1) for l in range(i, K)}
        R_final = [norm(get("final_lower", K - 1, i, "exact"), i) for i in range(K)]
        per_seed[int(rows[0]["seed"])] = {
            "AP achieved": np.mean(R_final),
            "AP LB (regions)": np.mean(np.maximum(0, region)),
            "AP LB (final policy)": np.mean(np.maximum(0, final)),
            "AF achieved": np.mean([max(R[l, i] for l in range(i, K)) - R_final[i] for i in range(K - 1)]),
            "AF UB (confidence-set peaks)": np.mean([max(U[l, i] for l in range(i, K)) - final[i]
                                                     for i in range(K - 1)]),
            "AF UB (peaks <= optimum; uses the true optimum)": np.mean([1 - final[i] for i in range(K - 1)]),
            "every bound holds": all(r["holds"] == "True" for r in rows)}
    return per_seed


def summary(run_dir: Path, temperature: float | None = None, transitions: int = 10**9, data_actor: str = "task",
            count_bound: str = "union", data_folder_name: str | None = None) -> None:
    config = json.loads((run_dir / "config.json").read_text())
    K = len(config["sequence"])
    delta = sum(config["method_settings"]["delta_split"].values())
    folder = (data_folder_name or data_folder(temperature, transitions, data_actor)) + (
        "_peeling" if count_bound == "peeling" else "")
    per_seed = seed_metrics(run_dir, folder)
    if not per_seed:
        raise SystemExit(f"no seed CSVs in {run_dir / folder}; run --seed k first")
    data = f"the data in {data_folder_name}" if data_folder_name else ("the run's own" if temperature is None else
                                                                      "fresh rollouts of the saved actors:") + " " + (
        f"{config['method_settings']['cert_transitions']:,} transitions at temperature "
        f"{config['method_settings']['cert_temperature']:g}" if temperature is None
        else f"{transitions:,} transitions at temperature {temperature:g}, collected by the "
             f"{'final actor' if data_actor == 'final' else 'actor saved after the task'}") + (
        "; time-uniform count bound (peeling)" if count_bound == "peeling" else "")
    seeds = sorted(per_seed)
    se = lambda x: np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    lines = [f"# Certified metrics on confidence sets: {run_dir.name}", "",
             f"{len(seeds)} seeds; undiscounted returns normalised with anchors.json (reporting only); bounds hold "
             f"jointly with probability >= {1 - K * delta:.2f} (delta {delta:g} per task). Data per task: {data}.",
             "", "| Metric | Mean ± s.e. |", "|---|---:|"]
    for key in [k for k in per_seed[seeds[0]] if k != "every bound holds"]:
        v = [per_seed[s][key] for s in seeds]
        lines.append(f"| {key} | {np.mean(v):.3f} ± {se(v):.3f} |")
    lines += ["", f"Every bound holds on the exact model: {sum(per_seed[s]['every bound holds'] for s in seeds)}/"
              f"{len(seeds)} seeds."]
    (run_dir / folder / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--temperature", type=float, default=None,
                        help="certify on fresh rollouts of the saved actors at this temperature (default: the run's data)")
    parser.add_argument("--transitions", type=int, default=10**9, help="with --temperature: transitions per task")
    parser.add_argument("--streams", type=int, default=32_000, help="with --temperature: parallel rollout streams")
    parser.add_argument("--data-actor", choices=("task", "final"), default="task",
                        help="with --temperature: who collects task i's data, the actor saved after task i or the final one")
    parser.add_argument("--count-bound", choices=("union", "peeling"), default="union",
                        help="how the confidence sets bound the random visit counts (certified_crl.confidence.log_term)")
    parser.add_argument("--data-folder", default=None,
                        help="certify on the data already saved in <run>/<this folder> (e.g. pooled collections)")
    parser.add_argument("--collect-only", type=int, default=None, metavar="TASK",
                        help="with --temperature: only collect and save this task's data (index), no bounds")
    args = parser.parse_args()
    if args.summary:
        summary(args.run_dir, args.temperature, args.transitions, args.data_actor, args.count_bound, args.data_folder)
    else:
        run_seed(args.run_dir, args.seed, args.temperature, args.transitions, args.streams, args.data_actor,
                 args.count_bound, args.collect_only, args.data_folder)


if __name__ == "__main__":
    main()
