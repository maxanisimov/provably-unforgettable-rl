"""Entropy-bonus comparison of the continual runs: scaled returns per task, AP, AF, valley-park seeds and the
certified runs' guarantees, for each bonus level (results/continual = none, continual_ent = 0.01,
continual_ent0.1 = 0.1). Scaled return (R - b) / (u - b) with the anchors of task_anchors.py.

    python -m purl.bellman_certificate.scripts.compare_entropy
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from purl import paths

import numpy as np

RES = paths.BELLMAN
ROOTS = (("none", RES / "continual"), ("0.01", RES / "continual_ent"), ("0.1", RES / "continual_ent0.1"))
KINDS = (("certified", "certified PURL (free task-ID columns)"), ("unconstrained", "fine-tuning"),
         ("lwf10", "LwF λ = 10"), ("lwf100", "LwF λ = 100"))
TASKS = ["right_flag", "left_hill", "valley_park"]


def load(root: Path):
    runs = {}
    for f in sorted((root / "eval").glob("*.json")):
        for run, rep in json.loads(f.read_text()).items():
            if run.startswith("_"):
                continue
            p = Path(run)
            runs[(p.parent.name, int(p.name.replace("seed", "")))] = rep
    return runs


def main():
    anchors = json.loads((RES / "continual" / "anchors.json").read_text())
    b = np.array([anchors[t]["b"] for t in TASKS])
    u = np.array([anchors[t]["u"] for t in TASKS])
    lines = ["| method | entropy bonus | right flag | left hill | valley park | AP | AF | valley park reached (≥50% success) | "
             "guarantees hold |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    out = {}
    for kind, label in KINDS:
        for tag, root in ROOTS:
            runs = load(root)
            reps = [runs[(kind, s)] for s in range(5) if (kind, s) in runs]
            if len(reps) < 5:
                continue
            S = np.array([[[r["R"][k][j]["mean"] for j in TASKS] for k in TASKS] for r in reps])
            S = (S - b) / (u - b)
            fin = S[:, -1]
            af = np.array([[S[n, i, i] - S[n, -1, i] for i in range(2)] for n in range(5)]).mean(1)
            learned = int(sum(r["R"][TASKS[-1]][TASKS[-1]]["success"] >= 0.5 for r in reps))  # goal reached
            g = [x["holds_3se"] for r in reps for x in r.get("guarantees", [])]
            gtxt = f"{sum(g)}/{len(g)}" if g else "—"
            out[f"{kind}:{tag}"] = dict(final=fin.mean(0).tolist(), ap=float(fin.mean()), af=float(af.mean()),
                                        valley_learned=learned, guarantees=gtxt)
            lines.append(f"| {label} | {tag} | " + " | ".join(f"{m:.3f}" for m in fin.mean(0))
                         + f" | {fin.mean():.3f} | {af.mean():.3f} | {learned}/5 | {gtxt} |")
    # data-only PURL with a uniform box over all parameters (no task-specific weights)
    do_root = RES / "continual_dataonly"
    if (do_root / "eval").exists():
        runs = load(do_root)
        for tag in ("0", "0.1"):
            reps = [runs[(f"dataonly_ent{tag}", s)] for s in range(5) if (f"dataonly_ent{tag}", s) in runs]
            if len(reps) < 5:
                continue
            S = np.array([[[r["R"][k][j]["mean"] for j in TASKS] for k in TASKS] for r in reps])
            S = (S - b) / (u - b)
            fin = S[:, -1]
            af = np.array([[S[n, i, i] - S[n, -1, i] for i in range(2)] for n in range(5)]).mean(1)
            learned = int(sum(r["R"][TASKS[-1]][TASKS[-1]]["success"] >= 0.5 for r in reps))
            g = [x["holds_3se"] for r in reps for x in r.get("guarantees", [])]
            gtxt = f"{sum(g)}/{len(g)}" if g else "—"
            label = "data-only PURL, uniform box (no task-specific weights)"
            out[f"dataonly:{tag}"] = dict(final=fin.mean(0).tolist(), ap=float(fin.mean()),
                                          af=float(af.mean()), valley_learned=learned, guarantees=gtxt)
            lines.append(f"| {label} | {'none' if tag == '0' else tag} | "
                         + " | ".join(f"{m:.3f}" for m in fin.mean(0))
                         + f" | {fin.mean():.3f} | {af.mean():.3f} | {learned}/5 | {gtxt} |")
    md = "\n".join(lines)
    (RES / "entropy_comparison.md").write_text(md + "\n")
    (RES / "entropy_comparison.json").write_text(json.dumps(out, indent=2))
    print(md)


if __name__ == "__main__":
    main()
