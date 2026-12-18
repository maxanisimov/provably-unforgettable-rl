"""Select idle CPU cores for parallel training."""

import os
import subprocess


def parse_mpstat_idle(output: str) -> dict[int, float]:
    """Extract average per-core idle percentages from ``mpstat -P ALL``."""

    idle: dict[int, float] = {}
    for line in output.splitlines():
        fields = line.split()
        if len(fields) < 3 or fields[0] != "Average:" or not fields[1].isdigit():
            continue
        try:
            idle[int(fields[1])] = float(fields[-1])
        except ValueError:
            continue
    if not idle:
        raise ValueError("mpstat output contains no average per-core idle measurements")
    return idle


def sample_cpu_idle(sample_seconds: int) -> dict[int, float]:
    if sample_seconds <= 0:
        raise ValueError("sample_seconds must be positive")
    try:
        completed = subprocess.run(
            ["mpstat", "-P", "ALL", "1", str(sample_seconds)],
            env={**os.environ, "LC_ALL": "C"},
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("mpstat is required for automatic idle-core selection") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"mpstat failed: {exc.stderr.strip()}") from exc
    return parse_mpstat_idle(completed.stdout)


def select_idle_cpus(
    idle_by_cpu: dict[int, float],
    *,
    required: int,
    minimum_idle: float,
    allowed_cpus: set[int],
) -> list[int]:
    """Choose the most idle allowed cores, with deterministic tie-breaking."""

    eligible = [
        (cpu, idle)
        for cpu, idle in idle_by_cpu.items()
        if cpu in allowed_cpus and idle >= minimum_idle
    ]
    eligible.sort(key=lambda item: (-item[1], item[0]))
    if len(eligible) < required:
        raise RuntimeError(
            f"Need {required} cores at least {minimum_idle:.1f}% idle, but only "
            f"{len(eligible)} qualify. No jobs were launched."
        )
    return [cpu for cpu, _ in eligible[:required]]
