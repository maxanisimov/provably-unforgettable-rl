"""Build ``ContinualRun`` objects from the project's experiment logs.

FrozenLake continual pipeline (``purl.frozenlake``)
---------------------------------------------------
``<runs>/<sequence>/<run>/seed_<s>/result.json`` from ``continual_certified.py`` (modes certified, unconstrained, ewc)
and ``continual_baselines.py`` (every ``crl_<method>``):

* ``returns_greedy[i][j]`` / ``returns_sampled[i][j]``: exact expected discounted return (``gamma``, ``horizon``) of
  the deployed policy on task ``i`` after training task ``j``, computed on the true model. Every task is evaluated
  at every stage, so the matrix includes pre-training evaluations (``i > j``). The loader transposes to ``R[k, i]``.
* ``initial_returns_{greedy,sampled}``: the untrained, seeded initial actor (baselines only). The certified runner
  starts from the same seeded actor but does not log it. Pass ``initial_returns`` to supply it.
* ``guaranteed[i]`` (certified mode): the certified lower bound on task ``i``'s return for the policy class the run
  certifies (``policy``), valid from stage ``i`` on with joint probability ``joint_confidence`` (``1 - K delta``; 1 for
  ``certificate_model: exact``). It becomes ``lower_bounds[k, i]`` for ``k >= i`` when the evaluated execution matches.
* ``curves`` (baselines only): exact returns on every task every 10 rollouts, with ``step`` counted within each task.
  The loader makes the counts cumulative with the per-task ``interactions`` and appends the stage-boundary
  evaluations.
* ``monte_carlo.estimates`` (baselines only): Monte Carlo means and standard errors for the seen tasks (``i <= j``).
  ``returns_source="monte_carlo"`` builds the run from them instead of the exact returns.
* ``inference`` (baselines only): shared policy vs task-specific parameters (PackNet masks, PNN columns, single-task
  nets). Certified, unconstrained and EWC runs deploy one shared actor.

Discrete-control runners (``purl/experiments/run_discrete_continual_rl.py`` and
``run_voloshin_mountaincar_continual_rl.py``)
---------------------------------------------------------------------------------------------------------------
``<run_dir>/config.json`` and ``<run_dir>/seed_<s>/{curve.csv,certificates.json,done}``:

* ``curve.csv``: exact undiscounted ``horizon``-step returns of the sampled policy (``<task>_return``) and of its
  greedy version (``<task>_return_greedy``) on every task. Rows: ``init`` (before training), periodic checkpoints
  named after the task being trained, and ``end_<task>`` at each task boundary; ``timesteps`` is cumulative.
* ``certificates.json`` (certified runs): per stage, the guaranteed lower bound of every certified task (greedy
  policy, certified on the exact model, so it holds with probability 1) and the box search that produced it.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .schemas import (
    CertificationAttempt,
    ContinualRun,
    EvaluationProtocol,
    InferenceProtocol,
    LearningCurve,
    ResourceUsage,
)

TASK_SPECIFIC_SELECTION = {
    "packnet": "PackNet: the shared network of stage k with task i's mask (selected by the task id)",
    "pnn": "PNN: task i's column with lateral connections from earlier columns (selected by the task id)",
    "single_task": "single-task reference: the separate network trained on task i (selected by the task id)",
}


def _load_json(source: dict | str | Path) -> tuple[dict, str | None]:
    if isinstance(source, dict):
        return source, None
    path = Path(source)
    return json.loads(path.read_text(encoding="utf-8")), str(path)


def _frozenlake_matrix(result: dict, policy: str) -> np.ndarray:
    key = f"returns_{policy}"
    if key in result:
        data = result[key]
    elif result.get("policy", "greedy") == policy:  # old schema: `returns` is the run's own policy
        data = result["returns"]
    else:
        raise KeyError(f"result.json has no {key!r}.")
    return np.array(data, dtype=float).T


def _frozenlake_inference(result: dict, method: str) -> InferenceProtocol:
    info = result.get("inference")
    if info is None:  # continual_certified.py: one shared actor on (row, col, task id)
        return InferenceProtocol(True, False, "the single shared policy of stage k (task id in the observation)", True)
    if info["shared_policy"]:
        return InferenceProtocol(True, bool(info["task_id_required_at_inference"]),
                                 "the single shared policy of stage k (task id in the observation)",
                                 info.get("task_id_in_observation"))
    selection = TASK_SPECIFIC_SELECTION.get(method, f"{method}: task i's own parameters (selected by the task id)")
    return InferenceProtocol(False, bool(info["task_id_required_at_inference"]), selection,
                             info.get("task_id_in_observation"))


def _frozenlake_attempts(result: dict) -> tuple[CertificationAttempt, ...]:
    attempts = []
    for j, rec in enumerate(result.get("tasks", [])):
        cert = rec.get("certificate")
        target = rec.get("guarantee_target") or {}
        capped = " (requested guarantee capped to the certifiable value)" if target.get("capped") else ""
        if cert is None:
            attempts.append(CertificationAttempt(j, j, "not_attempted", "certified lower value <= 0: nothing to retain"))
            continue
        fallback = cert.get("box_search_fallback")
        if fallback is None:
            attempts.append(CertificationAttempt(j, j, "certified", "default box search" + capped))
        elif str(fallback).startswith("point"):
            attempts.append(CertificationAttempt(j, j, "certified_point_region", str(fallback) + capped))
        else:
            attempts.append(CertificationAttempt(j, j, "certified_after_retry", str(fallback) + capped))
    return tuple(attempts)


def _frozenlake_curve(result: dict, policy: str, R: np.ndarray) -> LearningCurve | None:
    curves = result.get("curves") or {}
    if not curves.get("task"):
        return None
    tasks = result.get("tasks", [])
    K = len(R)
    if len(tasks) != K:
        return None
    lengths = [int(t.get("interactions", t.get("ppo_steps", 0))) for t in tasks]
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    task = np.asarray(curves["task"], dtype=np.int64) - 1
    x = offsets[task] + np.asarray(curves["step"], dtype=float)
    Y = np.asarray(curves[policy], dtype=float)
    rows_x, rows_y, rows_t = list(x), list(Y), list(task)
    for j in range(K):  # the stage-boundary evaluation ends each task's window
        end = float(offsets[j + 1])
        in_task = x[task == j]
        if not in_task.size or end > in_task.max():
            rows_x.append(end)
            rows_y.append(R[j])
            rows_t.append(j)
    order = np.lexsort((np.asarray(rows_x), np.asarray(rows_t)))
    return LearningCurve(np.asarray(rows_x)[order], np.asarray(rows_y)[order], np.asarray(rows_t)[order])


def _frozenlake_monte_carlo(result: dict, policy: str, K: int) -> dict | None:
    mc = result.get("monte_carlo") or {}
    estimates = mc.get("estimates") or []
    if not estimates:
        return None
    mean, se = np.full((K, K), np.nan), np.full((K, K), np.nan)
    for e in estimates:
        k, i = int(e["after_task"]) - 1, int(e["task"]) - 1
        mean[k, i], se[k, i] = e[policy]["mean"], e[policy]["se"]
    return {"mean": mean, "se": se, "episodes": int(mc.get("episodes", 0))}


def _total(values: list, cast=int):
    """Sum when every task logged the value, else None (a partial total would understate the cost)."""
    return sum(cast(v) for v in values) if values and all(v is not None for v in values) else None


def _frozenlake_resources(result: dict) -> ResourceUsage:
    """Costs as logged: the baselines log interactions, gradient steps, replay and storage per task; the certified
    runner logs PPO steps, extra confidence-set rollouts, PPO and box-search seconds, and no storage."""
    tasks = result.get("tasks", [])
    interactions = _total([t.get("interactions") for t in tasks])
    if interactions is None and tasks and all("ppo_steps" in t for t in tasks):
        interactions = sum(int(t["ppo_steps"]) + int(t.get("extra_transitions") or 0) for t in tasks)
    certificates = [t["certificate"] for t in tasks if isinstance(t.get("certificate"), dict)]
    search = [c.get("box_search_seconds") for c in certificates]
    storage = (tasks[-1].get("storage") if tasks else None) or {}
    return ResourceUsage(
        environment_interactions=interactions,
        gradient_steps=_total([t.get("gradient_steps") for t in tasks]),
        replayed_samples=_total([t.get("replayed_samples") for t in tasks]),
        wall_clock_seconds=result.get("seconds"),
        training_seconds=_total([t.get("ppo_seconds") for t in tasks], float),
        certification_seconds=_total(search, float) if result.get("mode") == "certified" and search else None,
        inference_parameters=storage.get("inference_params", result.get("actor_parameters")),
        stored_parameters=storage.get("stored_params"),
        memory_transitions=storage.get("memory_transitions"),
        memory_bytes=storage.get("memory_bytes"),
        mask_bits=storage.get("mask_bits"))


def run_from_frozenlake_result(source: dict | str | Path, *, policy: str = "greedy", method: str | None = None,
                               initial_returns: Any = None, returns_source: str = "exact") -> ContinualRun:
    """A ``ContinualRun`` from one FrozenLake ``result.json`` (path or loaded dict).

    ``policy``: ``"greedy"`` or ``"sampled"`` (temperature ``result["temperature"]``). ``method`` overrides the label
    (default: ``result["method"]`` or ``result["mode"]``). ``initial_returns`` supplies the untrained policy's returns
    when the log lacks them. ``returns_source="monte_carlo"`` uses the logged Monte Carlo means (seen tasks only) with
    their standard errors instead of the exact returns.
    """
    if policy not in ("greedy", "sampled"):
        raise ValueError("policy must be 'greedy' or 'sampled'.")
    result, path = _load_json(source)
    method = method or result.get("method") or result.get("mode") or "unknown"
    R_exact = _frozenlake_matrix(result, policy)
    K = len(R_exact)
    tau = float(result.get("temperature", 1.0))
    execution = "greedy" if policy == "greedy" else f"sampled (temperature {tau:g})"
    mc = _frozenlake_monte_carlo(result, policy, K)
    joint = result.get("joint_training") is not None or result.get("method") == "multitask"
    metadata = {"source": path, "sequence": result.get("sequence"), "mode": result.get("mode"),
                "actor_hidden": result.get("actor_hidden"),  # None: the sequence's default width
                "hyperparameters": result.get("hyperparameters"), "source_hash": result.get("source_hash"),
                "optimal_returns": result.get("optimal_returns"), "guarantee_holds": result.get("guarantee_holds"),
                "seconds": result.get("seconds"), "joint_training": result.get("joint_training"),
                "monte_carlo": mc, "exact_returns": R_exact}
    if returns_source == "exact":
        R, se = R_exact, None
        evaluation = EvaluationProtocol("exact", result.get("gamma"), result.get("horizon"), execution,
                                        description="expected discounted return on the true model (backward "
                                                    "induction); the true model is used for evaluation only")
    elif returns_source == "monte_carlo":
        if mc is None:
            raise ValueError("This result.json has no Monte Carlo estimates.")
        R, se = mc["mean"], mc["se"]
        evaluation = EvaluationProtocol("monte_carlo", result.get("gamma"), result.get("horizon"), execution,
                                        episodes=mc["episodes"], description="mean discounted return of sampled "
                                                                             "episodes in the environment")
    else:
        raise ValueError("returns_source must be 'exact' or 'monte_carlo'.")
    if initial_returns is None:
        initial_returns = result.get(f"initial_returns_{policy}")
        metadata["initial_returns_source"] = "logged" if initial_returns is not None else None
    else:
        metadata["initial_returns_source"] = "supplied by the caller"
    lower_bounds, confidence = None, None
    guaranteed = result.get("guaranteed") or []
    certified_policy = result.get("policy", "greedy")
    if result.get("mode") == "certified" and guaranteed and all(g is not None for g in guaranteed):
        if certified_policy == policy:
            lower_bounds = np.full((K, K), np.nan)
            tasks = result.get("tasks", [])
            logged = any("certificate" in t for t in tasks)
            for i, g in enumerate(guaranteed):
                # continual_certified stores max(guarantee, 0); a task without a certificate ("nothing to retain")
                # carries the placeholder 0, which is no certified bound.
                certified_task = "certificate" in tasks[i] if logged and i < len(tasks) else float(g) > 0
                if certified_task:
                    lower_bounds[i:, i] = float(g)
            confidence = result.get("joint_confidence")
        else:
            metadata["certificate_note"] = (f"the certificate covers the {certified_policy} policy; the {policy} "
                                            "policy has no certified bound")
    region_true = np.full((K, K), np.nan)
    for j, rec in enumerate(result.get("tasks", [])):
        for rc in rec.get("region_certificates") or []:
            region_true[j, int(rc["task"]) - 1] = rc.get("true_model_value", np.nan)
    metadata["region_true_model_values"] = region_true if np.isfinite(region_true).any() else None
    tasks = result.get("tasks", [])
    names = tuple(t["name"] for t in tasks) if len(tasks) == K and all("name" in t for t in tasks) else None
    curve = None if joint or returns_source != "exact" else _frozenlake_curve(result, policy, R_exact)
    return ContinualRun(
        returns=R, evaluation=evaluation, inference=_frozenlake_inference(result, result.get("method") or method),
        method=method,
        seed=result.get("seed"), task_names=names, initial_returns=initial_returns, returns_se=se,
        lower_bounds=lower_bounds, lower_bound_confidence=confidence, curve=curve,
        certification_attempts=_frozenlake_attempts(result) if result.get("mode") == "certified" else (),
        sequential=not joint, resources=_frozenlake_resources(result), metadata=metadata)


def load_frozenlake_runs(run_dir: str | Path, *, seeds: Any = None, **kwargs) -> list[ContinualRun]:
    """Every ``seed_*/result.json`` under ``run_dir`` (optionally only ``seeds``), sorted by seed."""
    paths = sorted(Path(run_dir).glob("seed_*/result.json"), key=lambda p: int(p.parent.name.split("_")[1]))
    runs = [run_from_frozenlake_result(p, **kwargs) for p in paths]
    return [r for r in runs if seeds is None or r.seed in set(seeds)]


def _discrete_box_outcome(search: str) -> str:
    if search == "default":
        return "certified"
    if "point" in search:
        return "certified_point_region"
    return "certified_after_retry"


def run_from_discrete_control_seed(seed_dir: str | Path, *, config: dict | None = None, policy: str = "greedy",
                                   method: str | None = None) -> ContinualRun:
    """A ``ContinualRun`` from one finished seed of the discrete-control runners."""
    seed_dir = Path(seed_dir)
    if not (seed_dir / "done").exists():
        raise FileNotFoundError(f"{seed_dir} has no `done` marker: the run is incomplete.")
    if config is None:
        config = json.loads((seed_dir.parent / "config.json").read_text(encoding="utf-8"))
    names = list(config["sequence"])
    K = len(names)
    column = "_return_greedy" if policy == "greedy" else "_return"
    if policy not in ("greedy", "sampled"):
        raise ValueError("policy must be 'greedy' or 'sampled'.")
    with (seed_dir / "curve.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    R = np.full((K, K), np.nan)
    initial = None
    xs, ys, ts = [], [], []
    for row in rows:
        values = [float(row[f"{n}{column}"]) for n in names]
        stage = row["stage"]
        if stage == "init":
            initial = values
            continue
        name = stage.removeprefix("end_")
        k = names.index(name)
        if stage.startswith("end_"):
            R[k] = values
        xs.append(float(row["timesteps"]))
        ys.append(values)
        ts.append(k)
    curve = LearningCurve(np.asarray(xs), np.asarray(ys), np.asarray(ts)) if xs else None
    last = rows[-1] if rows else {}
    search_seconds: list = []
    lower_bounds, attempts, confidence, certificate_note = None, [], None, None
    cert_path = seed_dir / "certificates.json"
    if cert_path.exists():
        stages = json.loads(cert_path.read_text(encoding="utf-8"))
        bounds = np.full((K, K), np.nan)
        for entry in stages:
            k = names.index(entry["after_task"])
            for e in [*entry.get("earlier_tasks", []), *entry.get("region_certificates", [])]:
                bounds[k, names.index(e["task"])] = float(e["guaranteed"])
            record = entry.get("certificate")
            if isinstance(record, str):
                record = json.loads(record)
            if record is None:
                attempts.append(CertificationAttempt(k, k, "not_attempted", "no certificate logged at this stage"))
            else:
                search = str(record.get("box_search", "default"))
                attempts.append(CertificationAttempt(k, k, _discrete_box_outcome(search), search))
                search_seconds.append(record.get("box_search_seconds"))
        if policy == "greedy":
            settings = config.get("method_settings") or {}
            if settings.get("certificate_model") == "confidence":
                # one learned confidence set per certified task (all but the last), each failing w.p. <= its delta
                lower_bounds = bounds
                confidence = 1.0 - (K - 1) * sum(settings["delta_split"].values())
            else:
                lower_bounds, confidence = bounds, 1.0  # certified on the exact model
        else:
            certificate_note = ("the certificate covers the greedy policy; the sampled policy has no certified "
                                "bound")
    seed = int(seed_dir.name.split("_")[1])
    evaluation = EvaluationProtocol("exact", None, config.get("horizon"),
                                    "greedy" if policy == "greedy" else "sampled (the trained stochastic policy)",
                                    description="expected undiscounted horizon-step return on the exact finite MDP")
    inference = InferenceProtocol(True, False, "the single shared actor of stage k (one-hot task id in the input)",
                                  True)
    return ContinualRun(
        returns=R, evaluation=evaluation, inference=inference, method=method or seed_dir.parent.name, seed=seed,
        task_names=tuple(names), initial_returns=initial, lower_bounds=lower_bounds, lower_bound_confidence=confidence,
        curve=curve, certification_attempts=tuple(attempts),
        # multitask (joint) runs log the joint policy at K equal budget fractions, not task boundaries
        sequential=config.get("method") != "multitask",
        resources=ResourceUsage(  # the runners log interactions, wall-clock and box-search time; no storage
            environment_interactions=int(float(last["timesteps"])) if "timesteps" in last else None,
            wall_clock_seconds=float(last["wall_seconds"]) if last.get("wall_seconds") not in (None, "") else None,
            certification_seconds=_total(search_seconds, float) if search_seconds else None),
        metadata={"source": str(seed_dir), "suite": config.get("suite"), "algo": config.get("algo"),
                  "initial_returns_source": "logged (init row of curve.csv)" if initial is not None else None,
                  "certificate_note": certificate_note,
                  "method_settings": config.get("method_settings"), "steps_per_task": config.get("steps_per_task")})


def load_discrete_control_runs(run_dir: str | Path, *, seeds: Any = None, **kwargs) -> list[ContinualRun]:
    """Every finished ``seed_*`` of a discrete-control run directory, sorted by seed."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    dirs = sorted((p for p in run_dir.glob("seed_*") if p.name.split("_")[1].isdigit() and (p / "done").exists()),
                  key=lambda p: int(p.name.split("_")[1]))
    runs = [run_from_discrete_control_seed(p, config=config, **kwargs) for p in dirs]
    return [r for r in runs if seeds is None or r.seed in set(seeds)]
