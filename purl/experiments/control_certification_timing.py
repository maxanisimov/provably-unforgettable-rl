#!/usr/bin/env python3
"""Wall time of PURL's certification step on the control suites, re-run from the saved actors and regions.

    python control_certification_timing.py --sequence {mountaincar,cartpole,acrobot} --seed k
    python control_certification_timing.py --report

For every certified task k < K of the figures' certified run (continual_figure_data.RUNS[...]["ours"]), the actor
saved after training on task k (model_after_<task k>.pt) is certified again exactly as the runner's certify_stage
does: certify_task inside the previous region (region_after_<task k-1>.pt), intersection with that region and
re-certification of every task <= k on the new region. The re-run must reproduce the recorded guarantee and certified
return (checked). Times are measured on one pinned core with one thread:
- certify_s: certify_task (own value, target, kappa action sets, box search, float32 check);
- box_search_s: its box search alone (the record's box_search_seconds);
- region_s: re-certification of tasks <= k on the intersected region;
- train_s: the stage's training wall time in the original run (curve.csv: first to last evaluation of the stage,
  under that run's machine load; evaluations included).
Writes artifacts/control_certification_timing_20261121/<sequence>_seed<k>.csv; --report writes summary.md.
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

import numpy as np  # noqa: E402
import torch  # noqa: E402

from purl.plots import continual_figure_data as D  # noqa: E402
from purl.certified_crl import retention  # noqa: E402

OUT = D.ARTIFACTS / "control_certification_timing_20261121"
CERT_CFG = {"mountaincar": None, "cartpole": {"restrict_surrogate": True}, "acrobot": {"restrict_surrogate": True}}
FIELDS = ["sequence", "seed", "task_index", "task", "certify_s", "box_search_s", "region_s", "train_s",
          "recorded_box_search_s", "guaranteed", "certified_return", "reproduced"]


def actor_from(path: Path, d_in: int, A: int) -> torch.nn.Sequential:
    actor = torch.nn.Sequential(torch.nn.Linear(d_in, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(),
                                torch.nn.Linear(64, A))
    actor.load_state_dict(torch.load(path)["actor"])
    return actor


def stage_train_seconds(run_dir: Path, name: str) -> float:
    rows = [r for r in csv.DictReader((run_dir / "curve.csv").open()) if r["stage"] == name]
    return float(rows[-1]["wall_seconds"]) - float(rows[0]["wall_seconds"])


def run(sequence: str, seed: int) -> None:
    torch.set_num_threads(1)
    names, models, xs, A = D.load_known_model(sequence)
    run_dir = D.RUNS[sequence]["ours"] / f"seed_{seed}"
    records = json.loads((run_dir / "certificates.json").read_text())
    rows = []
    region = None
    for k, name in enumerate(names[:-1]):
        actor = actor_from(run_dir / f"model_after_{name}.pt", xs[k].shape[1], A)
        outer = None if region is None else tuple([t.double() for t in b] for b in region)
        start = time.perf_counter()
        out = retention.certify_task(actor, models[k], xs[k], 0.9, outer=outer, cfg=CERT_CFG[sequence],
                                     log=lambda *a, **kw: None)
        certify_s = time.perf_counter() - start
        new_region = retention.intersect(region, (out["lower32"], out["upper32"]))
        start = time.perf_counter()
        for i in range(k + 1):
            retention.region_certificate(new_region, models[i], xs[i])
        region_s = time.perf_counter() - start
        rec = next(r for r in records if r["after_task"] == name)["certificate"]
        reproduced = (abs(out["record"]["guaranteed_return"] - rec["guaranteed_return"]) < 1e-9
                      and abs(out["record"]["certified_return"] - rec["certified_return"]) < 1e-6)
        rows.append({"sequence": sequence, "seed": seed, "task_index": k, "task": name, "certify_s": certify_s,
                     "box_search_s": out["record"]["box_search_seconds"], "region_s": region_s,
                     "train_s": stage_train_seconds(run_dir, name), "recorded_box_search_s": rec["box_search_seconds"],
                     "guaranteed": out["record"]["guaranteed_return"],
                     "certified_return": out["record"]["certified_return"], "reproduced": reproduced})
        print(f"{sequence} seed {seed} {name}: certify {certify_s:.1f} s (box search {rows[-1]['box_search_s']:.1f} s), "
              f"region {region_s:.1f} s, training {rows[-1]['train_s']:.0f} s; reproduced {reproduced}", flush=True)
        region = new_region
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{sequence}_seed{seed}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def report() -> None:
    rows = []
    for path in sorted(OUT.glob("*_seed*.csv")):
        rows += list(csv.DictReader(path.open()))
    se = lambda v: np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    lines = ["# PURL certification time on the control suites", "",
             "Re-run of the certification step from the saved actors and regions (one pinned core, one thread); "
             "training time from the original runs. Mean ± s.e. over seeds, per certified task (tasks 1-2 of 3).", "",
             "| Sequence | Seeds | Certify (s) | of which box search (s) | Region re-check (s) | Training per task (s) "
             "| Certification / training | Reproduced |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for seq in ("mountaincar", "cartpole", "acrobot"):
        sel = [r for r in rows if r["sequence"] == seq]
        if not sel:
            continue
        cert = np.array([float(r["certify_s"]) + float(r["region_s"]) for r in sel])
        box = np.array([float(r["box_search_s"]) for r in sel])
        reg = np.array([float(r["region_s"]) for r in sel])
        train = np.array([float(r["train_s"]) for r in sel])
        ratio = cert / train
        lines.append(f"| {seq} | {len({r['seed'] for r in sel})} | {cert.mean():.1f} ± {se(cert):.1f} | "
                     f"{box.mean():.1f} ± {se(box):.1f} | {reg.mean():.2f} ± {se(reg):.2f} | {train.mean():.0f} ± "
                     f"{se(train):.0f} | {100 * ratio.mean():.1f}% | {sum(r['reproduced'] == 'True' for r in sel)}/{len(sel)} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sequence", choices=("mountaincar", "cartpole", "acrobot"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    report() if args.report else run(args.sequence, args.seed)


if __name__ == "__main__":
    main()
