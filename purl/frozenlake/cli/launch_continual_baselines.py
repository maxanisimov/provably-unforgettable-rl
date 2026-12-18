"""Launch continual-RL baseline runs (core/methods/continual_baselines.py) as CPU-pinned single-threaded subprocesses.

Phases (settings/continual/baselines.yaml):
- ``tune``: every grid point of ``tuning.grids`` (plus the fixed-configuration methods' defaults) on the tuning seeds,
  into ``<sequence>/tuning/crl_<method>_<key><value>/seed_<s>``.
- ``final``: every method at its ``methods`` settings on the final seeds, into ``<sequence>/crl_<method>/seed_<s>``.
Jobs whose ``result.json`` exists are skipped; the runner itself refuses to overwrite one. Logs go to
``<sequence>/logs/``. Pick cores that no running sweep uses (``taskset -cp <pid>`` on running workers).

    .venv/bin/python -m purl.frozenlake.cli.launch_continual_baselines \\
        --phase final --methods finetune ewc si --seeds 0-9 --cores 0-59 --dry-run
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

from purl.shared.adaptation_utils import load_yaml
from purl.shared.multi_seed_launcher import resolve_core_pool, start_seed_run
from purl.frozenlake.core.methods.continual_baselines import (
    default_baselines_file,
)
from purl.frozenlake.core.orchestration.run_paths import runs_root

MODULE = "purl.frozenlake.core.methods.continual_baselines"


def parse_int_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi) + 1) if hi else [int(lo)])
    return out


def _fmt(value) -> str:
    return f"{value:g}" if isinstance(value, (int, float)) else str(value)


def build_jobs(phase: str, methods: list[str] | None, seeds: list[int] | None, baselines: dict) -> list[dict]:
    """Each job: run name, method, settings overrides, seed."""
    jobs = []
    if phase == "tune":
        tuning = baselines["tuning"]
        seeds = seeds or list(tuning["seeds"])
        grids = tuning["grids"]
        for method in methods or list(grids):
            for key, values in (grids.get(method) or {}).items():
                for value in values:
                    short = key[len(method) + 1:] if key.startswith(f"{method}_") else key  # ewc_lambda -> lambda
                    for seed in seeds:
                        jobs.append({"run_name": f"tuning/crl_{method}_{short}{_fmt(value)}", "method": method,
                                     "set": {key: value}, "seed": seed})
    elif phase == "final":
        if seeds is None:
            raise SystemExit("--seeds is required for the final phase (e.g. 0-9).")
        for method in methods or list(baselines["methods"]):
            for seed in seeds:
                jobs.append({"run_name": f"crl_{method}", "method": method, "set": {}, "seed": seed})
    else:
        raise SystemExit(f"Unknown phase {phase!r}.")
    return jobs


def job_command(job: dict, args: argparse.Namespace) -> list[str]:
    cmd = [sys.executable, "-u", "-m", MODULE, "--method", job["method"], "--seed", str(job["seed"]),
           "--sequence", args.sequence, "--run-name", job["run_name"], "--outputs-root", str(args.outputs_root),
           "--baselines-file", str(args.baselines_file)]
    for key, value in job["set"].items():
        cmd += ["--set", f"{key}={value}"]
    if args.total_timesteps_override is not None:
        cmd += ["--total-timesteps-override", str(args.total_timesteps_override)]
    if args.mc_episodes is not None:
        cmd += ["--mc-episodes", str(args.mc_episodes)]
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch continual-RL baseline runs on pinned cores.")
    parser.add_argument("--phase", choices=["tune", "final"], required=True)
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--seeds", type=parse_int_list, default=None, help="e.g. 0-9 or 100,101,102")
    parser.add_argument("--cores", type=parse_int_list, required=True, help="e.g. 0-59,96-105")
    parser.add_argument("--sequence", default="slippery_5x5_sequence")
    parser.add_argument("--baselines-file", type=Path, default=default_baselines_file())
    parser.add_argument("--outputs-root", type=Path, default=runs_root())
    parser.add_argument("--total-timesteps-override", type=int, default=None)
    parser.add_argument("--mc-episodes", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    baselines = load_yaml(args.baselines_file)
    jobs = build_jobs(args.phase, args.methods, args.seeds, baselines)
    root = args.outputs_root / args.sequence
    todo = [j for j in jobs if not (root / j["run_name"] / f"seed_{j['seed']}" / "result.json").exists()]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already complete, {len(todo)} to run.")
    cores = resolve_core_pool(args.cores)
    if args.dry_run:
        for job in todo:
            print(" ".join(job_command(job, args)))
        return 0

    pending, free = deque(todo), deque(cores)
    active, failures = [], []
    while pending or active:
        while pending and free:
            job = pending.popleft()
            core = free.popleft()
            log = root / "logs" / f"{job['run_name'].replace('/', '__')}_seed{job['seed']}.log"
            run = start_seed_run(seed=job["seed"], cmd=job_command(job, args), core=core, log_path=log)
            active.append((job, run))
            print(f"[start] {job['run_name']} seed={job['seed']} core={core} pid={run.process.pid}", flush=True)
        time.sleep(5.0)
        still = []
        for job, run in active:
            rc = run.process.poll()
            if rc is None:
                still.append((job, run))
                continue
            run.log_handle.close()
            free.append(run.core)
            status = "done" if rc == 0 else f"FAIL rc={rc}"
            print(f"[{status}] {job['run_name']} seed={job['seed']} core={run.core}", flush=True)
            if rc != 0:
                failures.append((job, run.log_path))
        active = still
    for job, log in failures:
        print(f"failed: {job['run_name']} seed={job['seed']} log={log}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
