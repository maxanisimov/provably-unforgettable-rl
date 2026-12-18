"""Continual-RL metrics report over logged runs: per-run, per-task, per-stage and aggregated metrics; CSV, JSON,
Markdown and LaTeX tables; optional figures.

FrozenLake continual pipeline (``result.json`` per seed)::

    python -m purl.certified_crl.metrics.report frozenlake \\
        --sequence-dir artifacts/frozenlake/runs/slippery_5x5_sequence \\
        --runs certified crl_finetune crl_ewc crl_lwf crl_clear crl_packnet crl_pnn crl_multitask \\
        --normalize zero-to-optimum --thresholds fraction-of-reference:0.5 \\
        --initial-returns-from crl_finetune --single-task-run crl_single_task \\
        --joint-reference 1=crl_single_task --joint-reference 5=crl_multitask \\
        --paired-against certified --out <dir> --figures

Discrete-control runners (``curve.csv`` per seed)::

    python -m purl.certified_crl.metrics.report discrete --run-dirs <run_dir> [<run_dir> ...] \\
        --thresholds values:-150,-150,-150 --out <dir>

Thresholds (``--thresholds``), one of:

* ``values:v1,...,vK``: fixed per-task values ``J_i^min``.
* ``fraction-of-reference:F``: ``J_i^min = b_i + F (u_i - b_i)`` from the normaliser's anchors (needs
  ``--normalize``). Fixed per task and the same for every method.
* ``certified:RUN``: per seed, the certified run ``RUN``'s guarantees ``guaranteed[i]`` for the same seed. Every method
  is held to the bound the certified method proves for that seed.
* ``learned:RHO[:FLOOR]``: per run, ``FLOOR + RHO (R[i, i] - FLOOR)`` from the run's own just-learned returns
  (project-specific; data-dependent, so it differs between methods).

The output directory must not exist yet unless ``--overwrite`` is given; ``--overwrite`` rewrites the report's own
files in it and deletes nothing else.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from . import loaders
from .normalization import ReturnNormalizer
from .performance import task_training_auc
from .retention import thresholds_relative_to_learned
from .schemas import ContinualMetricWarning, ContinualRun
from .summary import (
    METRICS,
    RunSummary,
    aggregate_run_summaries,
    aggregate_table_rows,
    compare_methods_paired,
    latex_table,
    markdown_table,
    summarize_continual_learning_run,
    write_csv,
    write_json,
)

MAIN_METRICS = ["final_average_performance", "average_incremental_performance", "anytime_performance_auc",
                "average_forgetting", "backward_transfer", "forward_transfer",
                "forward_transfer_single_task", "average_intransigence", "average_isolated_forgetting",
                "learning_speed_forward_transfer"]
NORMALIZED_METRICS = ["normalized_final_average_performance", "normalized_average_incremental_performance",
                      "normalized_anytime_performance_auc", "normalized_average_forgetting",
                      "normalized_backward_transfer", "normalized_forward_transfer",
                      "normalized_forward_transfer_single_task", "normalized_average_intransigence"]
RETENTION_METRICS = ["final_max_violation", "final_violation_fraction", "stage_violation_rate",
                     "checkpoint_violation_rate", "worst_checkpoint_violation", "final_min_retention_margin"]
CERTIFICATE_METRICS = ["certificate_gap_mean", "certificate_gap_max", "certificate_gap_min",
                       "certificate_gap_mean_normalized", "coverage_n_below", "coverage_n_significant",
                       "certification_success_rate",
                       "lower_bound_confidence"]
COST_METRICS = ["env_interactions", "gradient_steps", "replayed_samples", "wall_clock_hours", "training_hours",
                "certification_hours", "inference_parameters", "stored_parameters", "memory_transitions", "mask_bits"]
PAIRED_METRICS = ["final_average_performance", "average_forgetting", "backward_transfer", "final_max_violation",
                  "checkpoint_violation_rate"]


def parse_seeds(text: str | None) -> list[int] | None:
    if not text:
        return None
    seeds: list[int] = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        seeds += list(range(int(lo), int(hi or lo) + 1))
    return seeds


def _vector(text: str) -> np.ndarray:
    return np.array([float(v) for v in text.split(",")], dtype=float)


def build_normalizer(spec: str | None, runs: list[ContinualRun]) -> ReturnNormalizer | None:
    if not spec:
        return None
    if spec == "zero-to-optimum":
        optimum = next((r.metadata.get("optimal_returns") for r in runs if r.metadata.get("optimal_returns")), None)
        if optimum is None:
            raise SystemExit("--normalize zero-to-optimum needs `optimal_returns` in the logs (FrozenLake baselines).")
        K = runs[0].n_tasks
        return ReturnNormalizer(np.zeros(K), np.asarray(optimum, dtype=float),
                                "0, the minimum achievable return (FrozenLake rewards are 0 or 1)",
                                "exact optimal return of the task (finite-horizon value iteration on the true model)")
    if spec.startswith("values:"):
        baseline, _, reference = spec.removeprefix("values:").partition(";")
        return ReturnNormalizer(_vector(baseline), _vector(reference), "user-supplied baseline returns (--normalize)",
                                "user-supplied reference returns (--normalize)")
    raise SystemExit(f"Unknown --normalize {spec!r}; use zero-to-optimum or values:b1,...;u1,....")


def thresholds_for(spec: str | None, run: ContinualRun, normalizer: ReturnNormalizer | None,
                   certified: dict[int, np.ndarray]) -> tuple[np.ndarray | None, str]:
    """Per-run thresholds and their documented source."""
    if not spec:
        return None, ""
    kind, _, arg = spec.partition(":")
    if kind == "values":
        return _vector(arg), f"fixed per-task values {arg}"
    if kind == "fraction-of-reference":
        if normalizer is None:
            raise SystemExit("--thresholds fraction-of-reference needs --normalize.")
        f = float(arg)
        return normalizer.baseline + f * normalizer.scale, (
            f"b_i + {f:g} (u_i - b_i) with b = {normalizer.baseline_source}, u = {normalizer.reference_source}")
    if kind == "certified":  # one source string per method, so runs of a method stay poolable
        return certified.get(run.seed), f"per seed, the certified run {arg}'s guaranteed lower bounds"
    if kind == "learned":
        rho, _, floor = arg.partition(":")
        floor_value = float(floor) if floor else 0.0
        return thresholds_relative_to_learned(run.returns, float(rho), floor=floor_value), (
            f"per run, {floor_value:g} + {float(rho):g} (R[i,i] - {floor_value:g}) from the run's own just-learned "
            "returns (project-specific; differs between methods)")
    raise SystemExit(f"Unknown --thresholds {spec!r}.")


def load_reference_runs(args, name: str, seeds) -> list[ContinualRun]:
    """Reference runs: a folder under --sequence-dir (frozenlake) or a run directory path (discrete)."""
    if args.source == "frozenlake":
        return loaders.load_frozenlake_runs(args.sequence_dir / name, seeds=seeds, policy=args.policy)
    return loaders.load_discrete_control_runs(Path(name), seeds=seeds, policy=args.policy)


def build_references(args, seeds, normalizer, n_tasks: int) -> dict:
    """Per (seed, actor width): single-task returns J_i(pi~_i) and AUCs, and joint-training returns J_k(pi_k^joint).

    ``--single-task-run RUN``: RUN trains a separate network on each task from scratch; ``R[i, i]`` of RUN is
    ``J_i(pi~_i)``. ``--joint-reference K=RUN``: RUN's final policy was trained jointly on tasks 1..K (one-based); its
    return on task K is ``J_K(pi_K^joint)``. References pair with a run only on the same seed and actor width.
    """
    refs: dict = {"single_task": {}, "auc": {}, "joint": {}, "sources": {}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ContinualMetricWarning)
        if args.single_task_run:
            for run in load_reference_runs(args, args.single_task_run, seeds):
                key = (run.seed, run.metadata.get("actor_hidden"))
                refs["single_task"][key] = np.diag(run.returns).copy()
                if normalizer is not None and run.curve is not None:
                    refs["auc"][key] = task_training_auc(run.curve, normalizer=normalizer, duplicates="mean",
                                                         missing=args.missing)
            refs["sources"]["single_task"] = (f"{args.single_task_run}: R[i, i], task i's network trained from scratch "
                                              "on task i alone (same seed and actor width)")
        for spec in args.joint_reference or []:
            prefix, _, name = spec.partition("=")
            if not prefix.isdigit() or not name or not 1 <= int(prefix) <= n_tasks:
                raise SystemExit(f"--joint-reference {spec!r}: expected K=RUN with 1 <= K <= {n_tasks}.")
            k = int(prefix)
            runs = load_reference_runs(args, name, seeds)
            if not runs:
                raise SystemExit(f"--joint-reference {spec!r}: no runs found.")
            for run in runs:
                if run.n_tasks < k:
                    raise SystemExit(f"--joint-reference {spec!r}: {name} evaluates only {run.n_tasks} tasks.")
                key = (run.seed, run.metadata.get("actor_hidden"))
                refs["joint"].setdefault(key, np.full(n_tasks, np.nan))[k - 1] = run.returns[-1, k - 1]
            refs["sources"][f"joint_tasks_1..{k}"] = f"{name}: final policy, return on task {k}"
    return refs


def summarize_runs(groups: dict[str, list[ContinualRun]], args, normalizer, certified, refs: dict) -> dict:
    summaries: dict[str, list[RunSummary]] = {}
    for label, runs in groups.items():
        out = []
        for run in runs:
            thr, source = thresholds_for(args.thresholds, run, normalizer, certified)
            key = (run.seed, run.metadata.get("actor_hidden"))  # references pair on seed and actor width
            out.append(summarize_continual_learning_run(
                run, thresholds=thr, threshold_source=source, normalizer=normalizer,
                reference_task_auc=refs["auc"].get(key), single_task_returns=refs["single_task"].get(key),
                joint_returns=refs["joint"].get(key), reference_sources=refs["sources"],
                violation_tolerance=args.tolerance, missing=args.missing))
        summaries[label] = out
    return summaries


def availability_lines(summaries: dict[str, list[RunSummary]]) -> list[str]:
    """Metrics some runs cannot provide, with the runs grouped by reason."""
    lines = ["| Metric | Needs | Unavailable for (reason) |", "|---|---|---|"]
    for key, info in METRICS.items():
        by_reason: dict[str, list[str]] = {}
        for label, runs in summaries.items():
            reasons = {s.unavailable[key] for s in runs if key in s.unavailable}
            if reasons:
                by_reason.setdefault("; ".join(sorted(reasons)), []).append(label)
        if by_reason:
            cell = "<br>".join(f"{', '.join(labels)}: {reason}" for reason, labels in by_reason.items())
            lines.append(f"| `{key}` | {info.requires} | {cell} |")
    return lines


def write_report(out: Path, summaries: dict[str, list[RunSummary]], args, normalizer) -> None:
    per_run, per_task, per_stage, aggregates, agg_task, agg_stage = [], [], [], {}, [], []
    for label, runs in summaries.items():
        for s in runs:
            per_run.append({"method": label, "seed": s.seed, **s.scalars})
            per_task += [{**r, "method": label} for r in s.per_task]
            per_stage += [{**r, "method": label} for r in s.per_stage]
        aggregates[label] = aggregate_run_summaries(runs, confidence=args.confidence, n_resamples=args.n_resamples,
                                                    bootstrap_method=args.bootstrap_method, seed=args.bootstrap_seed)
        for row in aggregates[label]:
            row["method"] = label
        agg_task += [{**r, "method": label} for r in aggregate_table_rows(runs, "per_task")]
        agg_stage += [{**r, "method": label} for r in aggregate_table_rows(runs, "per_stage")]
    write_csv(per_run, out / "per_run_metrics.csv")
    write_csv(per_task, out / "per_task_metrics.csv")
    write_csv(per_stage, out / "per_stage_metrics.csv")
    write_csv([r for rows in aggregates.values() for r in rows], out / "aggregate_metrics.csv")
    write_csv(agg_task, out / "aggregate_per_task.csv")
    write_csv(agg_stage, out / "aggregate_per_stage.csv")
    write_json({label: [s.to_dict() for s in runs] for label, runs in summaries.items()}, out / "run_summaries.json")
    write_json(aggregates, out / "aggregate_metrics.json")
    paired = []
    if args.paired_against:
        if args.paired_against not in summaries:
            raise SystemExit(f"--paired-against {args.paired_against!r} is not one of the loaded runs.")
        reference = summaries[args.paired_against]
        for label, runs in summaries.items():
            if label != args.paired_against and runs[0].protocol["sequential"]:
                paired += compare_methods_paired(runs, reference, PAIRED_METRICS, allow_unmatched=True,
                                                 n_resamples=args.n_resamples, confidence=args.confidence,
                                                 seed=args.bootstrap_seed)
        for row in paired:
            row["method_b"] = args.paired_against
            row["difference"] = "method_a - method_b"
        write_csv(paired, out / "paired_comparisons.csv")

    first = next(iter(summaries.values()))[0].protocol
    groups = {"Shared policy": [], "Task-specific parameters (task id selects them)": [], "Joint-training oracle": []}
    for label, runs in summaries.items():
        protocol = runs[0].protocol
        key = ("Joint-training oracle" if not protocol["sequential"] else "Shared policy"
               if protocol["inference"]["shared_policy"] else "Task-specific parameters (task id selects them)")
        groups[key].append(label)
    interval = f"mean ± s.e. over seeds (ddof 1); bootstrap {int(100 * args.confidence)}% CIs in aggregate_metrics.csv"
    lines = [f"# Continual-RL metrics: {args.title}", "",
             f"Returns: {first['return_definition']}. Interval: {interval}. Empirical intervals describe variation "
             "over independently trained runs; they are not certificates. Certified bounds hold with the stated "
             "joint probability over the data behind each uncertainty set.", ""]
    if normalizer is not None:
        lines += [f"Normalisation: (R - b_i) / (u_i - b_i), b = {normalizer.baseline_source}, "
                  f"u = {normalizer.reference_source}. Not clipped.", ""]
    sources = {s.protocol["threshold_source"] for runs in summaries.values() for s in runs if s.protocol["thresholds"]}
    if sources:
        lines += ["Retention thresholds J_i^min: " + "; ".join(sorted(sources)) + ".", ""]
    references = first.get("reference_sources") or {}
    if references:
        lines += ["Reference runs (paired by seed and actor width): "
                  + "; ".join(f"{k} = {v}" for k, v in references.items()) + ".", ""]
    tex = []
    for title, metrics in (("Standard continual-learning metrics", MAIN_METRICS),
                           ("Normalised", NORMALIZED_METRICS if normalizer else []),
                           ("Retention against thresholds (empirical)", RETENTION_METRICS),
                           ("Certificates", CERTIFICATE_METRICS),
                           ("Cost and storage (as logged; wall-clock depends on machine load)", COST_METRICS)):
        present = [m for m in metrics if any(r["metric"] == m for rows in aggregates.values() for r in rows)]
        if not present:
            continue
        lines += [f"## {title}", ""]
        for group, labels in groups.items():
            rows = {label: aggregates[label] for label in labels
                    if any(r["metric"] in present for r in aggregates[label])}
            if rows:
                lines += [f"**{group}**", "", markdown_table(rows, present), ""]
        tex.append(latex_table({label: aggregates[label] for labels in groups.values() for label in labels
                                if any(r["metric"] in present for r in aggregates[label])}, present, caption=f"{title}. {first['return_definition']}; {interval}.",
                               label=f"tab:crl-{title.split()[0].lower()}"))
    if paired:
        lines += [f"## Paired differences: method minus `{args.paired_against}` (matched seeds)", "",
                  "Positive means the method's value is larger (for violations and forgetting, worse). The interval is "
                  "a bootstrap over seeds, resampling seed pairs.", "",
                  "| Method | Metric | Mean difference | CI | Pairs | Same inference protocol |",
                  "|---|---|---|---|---|---|"]
        for r in paired:
            lines.append(f"| {r['method_a']} | {r['metric']} | {r['mean_difference']:.4f} | "
                         f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}] | {r['n_pairs']} | {r['same_inference_protocol']} |")
        lines.append("")
    lines += ["## Metric availability", "", *availability_lines(summaries), ""]
    notes = sorted({n for runs in summaries.values() for s in runs for n in s.notes})
    if notes:
        lines += ["## Warnings raised while computing", ""] + [f"- {n}" for n in notes] + [""]
    lines += ["## Inference protocols", "", "| Run | Protocol | Parameters evaluating task i at stage k | "
              "Untrained-policy returns (for FWT) |", "|---|---|---|---|"]
    for label, runs in summaries.items():
        p = runs[0].protocol
        sources = sorted({str(s.protocol.get("initial_returns_source")) for s in runs})
        lines.append(f"| {label} | {p['inference_label']} | {p['inference']['policy_for_task']} | "
                     f"{', '.join(sources)} |")
    lines.append("")
    (out / "tables.tex").write_text("\n\n".join(tex) + "\n", encoding="utf-8")
    if args.figures:
        from . import plotting

        written = plotting.report_figures(out / "figures", summaries, args.groups)
        lines += ["## Figures", ""] + [f"- `figures/{w}.png` / `.pdf`" for w in written] + [""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out / 'report.md'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="source", required=True)
    fl = sub.add_parser("frozenlake", help="FrozenLake continual pipeline result.json runs")
    fl.add_argument("--sequence-dir", type=Path, required=True)
    fl.add_argument("--runs", nargs="*", default=None, help="run folders under --sequence-dir (default: all)")
    fl.add_argument("--initial-returns-from", nargs="+", default=None,
                    help="borrow the untrained actor's returns per seed from these runs when a log lacks them, only "
                         "from a run with the same actor width (the runners seed the initial actor identically)")
    fl.add_argument("--returns-source", choices=["exact", "monte_carlo"], default="exact")
    dc = sub.add_parser("discrete", help="discrete-control curve.csv runs")
    dc.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    for p in (fl, dc):
        p.add_argument("--policy", choices=["greedy", "sampled"], default="greedy")
        p.add_argument("--seeds", default=None, help="e.g. 0-9 or 0,2,5")
        p.add_argument("--normalize", default=None, help="zero-to-optimum (FrozenLake) or values:b1,...;u1,...")
        p.add_argument("--thresholds", default=None, help="values:..., fraction-of-reference:F, certified:RUN, "
                                                          "learned:RHO[:FLOOR]")
        p.add_argument("--tolerance", type=float, default=1e-9, help="violation counted when V > tolerance")
        p.add_argument("--missing", choices=["propagate", "raise", "omit"], default="propagate")
        p.add_argument("--confidence", type=float, default=0.95)
        p.add_argument("--n-resamples", type=int, default=10_000)
        p.add_argument("--bootstrap-method", choices=["percentile", "bca"], default="percentile")
        p.add_argument("--bootstrap-seed", type=int, default=0)
        p.add_argument("--paired-against", default=None, help="run label for paired comparisons on matched seeds")
        p.add_argument("--single-task-run", "--reference-auc-run", dest="single_task_run", default=None,
                       help="run that trains a separate network on each task from scratch: the reference of the "
                            "single-task forward transfer and (with --normalize) of the learning-speed transfer")
        p.add_argument("--joint-reference", action="append", default=None, metavar="K=RUN",
                       help="RUN's final policy was trained jointly on tasks 1..K (repeat for every K): the "
                            "intransigence reference")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--overwrite", action="store_true")
        p.add_argument("--figures", action="store_true")
        p.add_argument("--title", default=None)
    args = parser.parse_args(argv)
    seeds = parse_seeds(args.seeds)
    groups: dict[str, list[ContinualRun]] = {}
    certified: dict[int, np.ndarray] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ContinualMetricWarning)
        if args.source == "frozenlake":
            names = args.runs or sorted(p.name for p in args.sequence_dir.iterdir()
                                        if p.is_dir() and any(p.glob("seed_*/result.json")))
            borrowed: dict = {}  # (seed, actor width) -> (untrained returns, source run)
            for source in args.initial_returns_from or []:
                for r in loaders.load_frozenlake_runs(args.sequence_dir / source, seeds=seeds, policy=args.policy):
                    if r.initial_returns is not None:
                        borrowed.setdefault((r.seed, r.metadata.get("actor_hidden")), (r.initial_returns, source))
            for name in names:
                runs = loaders.load_frozenlake_runs(args.sequence_dir / name, seeds=seeds, policy=args.policy,
                                                    method=name, returns_source=args.returns_source)
                for run in runs:
                    key = (run.seed, run.metadata.get("actor_hidden"))
                    if run.initial_returns is None and key in borrowed:
                        run.initial_returns, source = borrowed[key]
                        run.metadata["initial_returns_source"] = f"borrowed from {source} (same seed and actor width)"
                if runs:
                    groups[name] = runs
            args.title = args.title or args.sequence_dir.name
        else:
            for run_dir in args.run_dirs:
                runs = loaders.load_discrete_control_runs(run_dir, seeds=seeds, policy=args.policy)
                if runs:
                    groups[run_dir.name] = runs
            args.title = args.title or ", ".join(groups)
    if not groups:
        raise SystemExit("No runs found.")
    all_runs = [r for runs in groups.values() for r in runs]
    normalizer = build_normalizer(args.normalize, all_runs)
    if args.thresholds and args.thresholds.startswith("certified:"):
        name = args.thresholds.partition(":")[2]
        if name not in groups:
            raise SystemExit(f"--thresholds certified:{name} needs {name} among the loaded runs.")
        certified = {r.seed: np.diag(r.lower_bounds) for r in groups[name] if r.lower_bounds is not None}
        if not certified:
            raise SystemExit(f"{name} has no certified bounds for the {args.policy} policy.")
    refs = build_references(args, seeds, normalizer, all_runs[0].n_tasks)
    args.groups = {label: ("joint" if not runs[0].sequential else "shared" if runs[0].inference.shared_policy
                           else "task-specific") for label, runs in groups.items()}
    if args.out.exists() and not args.overwrite:
        raise SystemExit(f"{args.out} exists; pass --overwrite to rewrite the report files in it.")
    args.out.mkdir(parents=True, exist_ok=True)
    summaries = summarize_runs(groups, args, normalizer, certified, refs)
    (args.out / "command.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1),
                                           encoding="utf-8")
    write_report(args.out, summaries, args, normalizer)


if __name__ == "__main__":
    main()
