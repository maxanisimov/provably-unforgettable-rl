"""Run (sequence, method, seed) jobs of core/runner.py pinned one per core from a pool, with a queue.

    python -m purl.colosseum.cli.launch_sweep \\
        --sequences minigrid_rooms_sequence taxi_sequence --methods finetune lwf clear pnn certified \\
        --seeds 0-9 --cores 40-127 --python /usr/bin/python3

Each job runs ``taskset -c <core> python -u -m ...core.runner`` with the launcher's environment; logs go to
``<outputs-root>/<sequence>/logs/<run>_seed<s>.log``. Jobs whose result.json exists are skipped.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from purl import paths

RUNNER = "purl.colosseum.core.runner"


def parse_range(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequences", nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--cores", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--outputs-root", type=Path,
                        default=paths.COLOSSEUM / "runs")
    parser.add_argument("--run-suffix", default="", help="appended to crl_<method> (e.g. _lambda1)")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="extra runner arguments")
    args = parser.parse_args()
    cores = parse_range(args.cores)
    jobs = []
    for seed in parse_range(args.seeds):
        for seq in args.sequences:
            for method in args.methods:
                run = f"crl_{method}{args.run_suffix}"
                if (args.outputs_root / seq / run / f"seed_{seed}" / "result.json").exists():
                    continue
                jobs.append((seq, method, run, seed))
    print(f"{len(jobs)} jobs on {len(cores)} cores", flush=True)
    running: dict[int, tuple[subprocess.Popen, tuple]] = {}
    free = list(cores)
    t0 = time.time()
    while jobs or running:
        while jobs and free:
            core = free.pop(0)
            seq, method, run, seed = jobs.pop(0)
            log_dir = args.outputs_root / seq / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log = open(log_dir / f"{run}_seed{seed}.log", "w")
            cmd = ["taskset", "-c", str(core), args.python, "-u", "-m", RUNNER, "--sequence", seq, "--method", method,
                   "--seed", str(seed), "--run-name", run, "--outputs-root", str(args.outputs_root), *args.extra]
            running[core] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), (seq, run, seed))
            print(f"{time.strftime('%F %T')} start core {core}: {seq} {run} seed {seed}", flush=True)
        for core, (proc, job) in list(running.items()):
            if proc.poll() is not None:
                print(f"{time.strftime('%F %T')} done core {core}: {job} exit {proc.returncode} "
                      f"({(time.time() - t0) / 60:.0f} min elapsed)", flush=True)
                del running[core]
                free.append(core)
        time.sleep(10)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
