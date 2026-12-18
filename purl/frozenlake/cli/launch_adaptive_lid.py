"""Launch the adaptive-LID experiments (core/methods/continual_adaptive_lid.py) as CPU-pinned single-threaded jobs.

The job list (in priority order) is the one the reported experiment ran:
1. ``sequence``: MaxLID; hard Fisher / SI at fractions 0.05, 0.2, 0.5, 0.8; soft Fisher / SI at lam 1, 10; a random
   mask (0.2); checkpoint-LID with closest / best-objective / fixed selection; multi-LID with closest / best-objective.
2. ``scan``: the two-task scans ``scan_current`` (5 parts) and ``scan_lookahead`` (3 parts) on the scan seeds.
3. ``lookahead``: hard Fisher / SI / gradient / random at 0.8 and gradient at 0.5; soft Fisher / SI / gradient at
   lam 1; the buffer-paying MaxLID control; multi-candidate lookahead with a fixed choice.
Task 1 must be cached first (``--prepare``). Jobs whose result exists are skipped (the runner also refuses to
overwrite). Logs go to ``<sequence>/adaptive_lid/logs/``. Pick cores that no running sweep uses.

``--python`` selects the interpreter: if the .venv is on a slow network filesystem, many processes importing torch
from it at once can stall for many minutes. A tmpfs copy of CPU torch 2.10.0 (``pip --target``, run with the system
``python3`` and ``PYTHONNOUSERSITE=1 PYTHONPATH=<copy>:<repo>``) reproduced the .venv bit for bit on this pipeline.

    .venv/bin/python -m purl.frozenlake.cli.launch_adaptive_lid \\
        --groups sequence scan lookahead --seeds 0-9 --scan-seeds 0-4 --cores 10-63 --dry-run
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

from purl.shared.multi_seed_launcher import resolve_core_pool, start_seed_run
from purl.frozenlake.core.orchestration.run_paths import runs_root

MODULE = "purl.frozenlake.core.methods.continual_adaptive_lid"


def parse_int_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi) + 1) if hi else [int(lo)])
    return out


def sequence_configs() -> list[tuple[str, str, str]]:
    """(run name, strategy, overrides)."""
    jobs = [("maxlid", "maxlid", "")]
    for f in (0.05, 0.2, 0.5, 0.8):
        jobs += [(f"hard_fisher_f{f:g}", "hard_fisher", f"fraction={f:g}"), (f"hard_si_f{f:g}", "hard_si", f"fraction={f:g}")]
    for lam in (1, 10):
        jobs += [(f"soft_fisher_l{lam}", "soft_fisher", f"lam={lam}"), (f"soft_si_l{lam}", "soft_si", f"lam={lam}")]
    jobs.append(("hard_random_f0.2", "hard_random", "fraction=0.2"))
    jobs += [(s, s, "") for s in ("checkpoint_closest", "checkpoint_best_objective", "checkpoint_fixed_best_objective",
                                  "multi_closest", "multi_best_objective")]
    return jobs


def lookahead_configs() -> list[tuple[str, str, str]]:
    jobs = [(f"{s}_f0.8", s, "fraction=0.8") for s in ("lookahead_hard_fisher", "lookahead_hard_si",
                                                       "lookahead_hard_gradient", "lookahead_hard_random")]
    jobs.append(("lookahead_hard_gradient_f0.5", "lookahead_hard_gradient", "fraction=0.5"))
    jobs += [(f"{s}_l1", s, "lam=1") for s in ("lookahead_soft_fisher", "lookahead_soft_si", "lookahead_soft_gradient")]
    jobs += [("lookahead_maxlid", "lookahead_maxlid", ""), ("lookahead_multi_gain", "lookahead_multi_gain", "")]
    return jobs


def job_list(groups: list[str], seeds: list[int], scan_seeds: list[int]) -> list[tuple[str, list[str], str]]:
    """(log name, runner arguments, result file relative to the run root)."""
    jobs = []

    def seq(configs):
        for run, strategy, ov in configs:
            for s in seeds:
                args = ["--strategy", strategy, "--run-name", run, "--seed", str(s)] + (["--set", ov] if ov else [])
                jobs.append((f"seq_{run}_seed{s}", args, f"runs/{run}/seed_{s}/result.json"))

    for group in groups:
        if group == "sequence":
            seq(sequence_configs())
        elif group == "scan":
            for s in scan_seeds:
                for name, parts in (("scan_current", 5), ("scan_lookahead", 3)):
                    for i in range(parts):
                        args = ["--strategy", name, "--scan", "--scan-part", f"{i}/{parts}", "--run-name", name,
                                "--seed", str(s)]
                        jobs.append((f"{name}_seed{s}_part{i}", args, f"scan/{name}/seed_{s}/scan_part{i}of{parts}.json"))
        elif group == "lookahead":
            seq(lookahead_configs())
        else:
            raise ValueError(f"Unknown group {group!r}.")
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sequence", default="slippery_5x5_sequence")
    parser.add_argument("--groups", nargs="+", default=["sequence", "scan", "lookahead"])
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--scan-seeds", default="0-4")
    parser.add_argument("--cores", default=None, help="e.g. 10-63,66-69")
    parser.add_argument("--prepare", action="store_true", help="Train and cache task 1 for every seed instead.")
    parser.add_argument("--python", nargs="+", default=[sys.executable], help="Interpreter command for the jobs.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cores = resolve_core_pool(parse_int_list(args.cores) if args.cores else None)
    root = runs_root() / args.sequence / "adaptive_lid"
    log_dir = root / "logs"
    seeds = parse_int_list(args.seeds)
    if args.prepare:
        jobs = [(f"prepare_task1_seed{s}", ["--prepare-task1", "--seed", str(s)], f"_task1_cache/seed_{s}/meta.json")
                for s in seeds]
    else:
        jobs = job_list(args.groups, seeds, parse_int_list(args.scan_seeds))
    pending = deque((name, a) for name, a, result in jobs if not (root / result).exists())
    print(f"{len(pending)} of {len(jobs)} jobs to run on {len(cores)} cores", flush=True)
    if args.dry_run:
        for name, a in pending:
            print(name, " ".join(a))
        return
    free, running = list(cores), {}
    while pending or running:
        while pending and free:
            name, a = pending.popleft()
            core = free.pop(0)
            cmd = list(args.python) + ["-u", "-m", MODULE, "--sequence", args.sequence] + a
            running[core] = (name, start_seed_run(seed=0, cmd=cmd, core=core, log_path=log_dir / f"{name}.log"))
            print(f"{time.strftime('%H:%M:%S')} start {name} on core {core}", flush=True)
        time.sleep(5)
        for core, (name, run) in list(running.items()):
            rc = run.process.poll()
            if rc is not None:
                run.log_handle.close()
                print(f"{time.strftime('%H:%M:%S')} end {name} rc={rc} core {core}", flush=True)
                del running[core]
                free.append(core)


if __name__ == "__main__":
    main()
