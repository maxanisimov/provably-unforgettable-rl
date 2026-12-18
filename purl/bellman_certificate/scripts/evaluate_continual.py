"""Evaluate finished continual runs with the true MDP (after the pipeline, never during it).

For every run directory (``continual_pipeline.py`` output) and every stage k (parameters after
training task k), Monte Carlo estimates of the expected discounted return (gamma = 0.99, no
time limit) and success rates on every task j under the true dynamics and start distribution:
R[k, j]. For certified runs it checks the guarantees J_j(theta_k) >= L_j (j <= k) and whether
the true model lies in every learned confidence set (dynamics enclosure and DKW band).

    python -m purl.bellman_certificate.scripts.evaluate_continual \
        --runs results/continual/certified/seed* --out results/continual/eval_certified.json
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

TASKS = ["right_flag", "left_hill", "valley_park"]


def _evaluate(job):
    import os

    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    from purl.bellman_certificate.networks import MLP
    from purl.bellman_certificate.policy_gradient import rollout_task

    path, j, n, seed, max_steps, chunk = job
    net = MLP.load(path).for_task(j)
    rng = np.random.default_rng(seed)
    r, steps, ok, unf = [], [], [], 0
    for i in range(0, n, chunk):
        o = rollout_task(net, min(chunk, n - i), rng, TASKS[j], max_steps=max_steps)
        r.append(o["disc_return"])
        steps.append(o["steps"])
        ok.append(o["reached"])
        unf += int(o["unfinished"].sum())
    r, steps, ok = np.concatenate(r), np.concatenate(steps), np.concatenate(ok)
    return dict(mean=float(r.mean()), se=float(r.std() / np.sqrt(n)), episodes=n,
                success=float(ok.mean()), success_200=float(np.mean(ok & (steps <= 200))),
                unfinished=unf, max_steps=max_steps)


def check_confidence_sets(run: Path) -> dict:
    from purl.bellman_certificate import learned_dynamics as ld
    from purl.discrete_state_envs.mountain_car.continuous_tasks import TASKS as SPEC

    out = {}
    for k, task in enumerate(TASKS):
        d = run / f"task{k + 1}_{task}"
        if not (d / "dynamics.npz").exists():
            continue
        dyn = ld.LipschitzIncrements.load(d / "dynamics.npz")
        truth = ld.check_contains_truth(dyn)
        data = ld.TransitionData.load(d / "transitions.npz")
        start = ld.start_model(data)
        lo, hi = SPEC[task].start_position_range
        x = start.x0  # Kolmogorov distance to the true (uniform) start CDF
        F_true = np.clip((x - lo) / (hi - lo), 0, 1)
        n = x.size
        ks = float(max(np.max(np.arange(1, n + 1) / n - F_true), np.max(F_true - np.arange(n) / n)))
        out[task] = dict(dynamics_contains_truth=all(v["all_contained"] for v in truth.values()),
                         max_violation=max(v["max_violation"] for v in truth.values()),
                         start_ks_distance=ks, dkw_eps=start.eps_dkw(),
                         start_in_dkw_band=bool(ks <= start.eps_dkw() - 2 ** -24),
                         start_v_all_zero=bool(np.all(data.starts[:, 1] == 0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=1_000_000)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--chunk", type=int, default=250_000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    runs = [Path(r) for r in args.runs]
    jobs, keys = [], []
    for ri, run in enumerate(runs):
        for k, task in enumerate(TASKS):
            p = run / f"task{k + 1}_{task}" / "policy_full.npz"
            if not p.exists():
                continue
            for j in range(len(TASKS)):
                jobs.append((str(p), j, args.episodes, 7_000_000 + 1000 * ri + 10 * k + j,
                             args.max_steps, args.chunk))
                keys.append((ri, k, j))
    import multiprocessing as mp

    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        results = list(pool.map(_evaluate, jobs))
    report = {}
    for (ri, k, j), res in zip(keys, results):
        run = runs[ri]
        report.setdefault(str(run), dict(R={}))["R"].setdefault(TASKS[k], {})[TASKS[j]] = res
    for run in runs:
        rep = report.setdefault(str(run), dict(R={}))
        sp = run / "summary.json"
        summ = json.loads(sp.read_text()) if sp.exists() else {}
        stages = summ.get("stages", {})
        checks = []
        for k, tk in enumerate(TASKS):
            for j, tj in enumerate(TASKS[: k + 1]):
                L = stages.get(tj, {}).get("L")
                r = rep["R"].get(tk, {}).get(tj)
                if L is None or r is None:
                    continue
                checks.append(dict(stage=tk, task=tj, L=L, J_ach=stages[tj]["J_ach"],
                                   R=r["mean"], se=r["se"], holds=bool(r["mean"] >= L),
                                   holds_3se=bool(r["mean"] - 3 * r["se"] >= L)))
        rep["guarantees"] = checks
        if checks:
            rep["confidence_sets"] = check_confidence_sets(run)
    report["_meta"] = dict(episodes=args.episodes, max_steps=args.max_steps,
                           time_s=time.time() - t0)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
