"""Tables and a figure for the continual runs (``continual_pipeline.py`` + ``evaluate_continual.py``).

    python -m purl.bellman_certificate.scripts.summarise_continual \
        --root artifacts/bellman_certificate/continual
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TASKS = ["right_flag", "left_hill", "valley_park"]
LABEL = {"right_flag": "right flag", "left_hill": "left hill", "valley_park": "valley park"}
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # standing CL colours: ours, FT, LwF


def method_label(kind: str) -> str:
    if kind == "certified":
        return "certified (PPO-PGD)"
    if kind == "unconstrained":
        return "fine-tuning"
    if kind.startswith("lwf"):
        return f"LwF (λ = {kind[3:]})"
    return kind


def load(root: Path):
    runs = {}
    for f in sorted((root / "eval").glob("*.json")):
        d = json.loads(f.read_text())
        for run, rep in d.items():
            if run.startswith("_"):
                continue
            p = Path(run)
            kind, seed = p.parent.name, int(p.name.replace("seed", ""))
            summ = p / "summary.json"
            rep["summary"] = json.loads(summ.read_text())["stages"] if summ.exists() else {}
            runs[(kind, seed)] = rep
    return runs


def table(runs, seeds) -> str:
    lines = ["| seed | task | J_ach (certified) | L = −100 + 0.8(J_ach + 100) | box scale | "
             "R after own task | R after all tasks (certified) | R after all tasks (unconstrained) | J ≥ L |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for s in seeds:
        c, u = runs.get(("certified", s)), runs.get(("unconstrained", s))
        if c is None:
            continue
        for k, t in enumerate(TASKS):
            st = c["summary"].get(t, {})
            box = st.get("box", {}).get("scale")
            box_s = "—" if box is None else ("whole space" if box == float("inf") else f"{box:.4g}")
            own = c["R"][t][t]
            fin = c["R"][TASKS[-1]][t]
            ufin = u["R"][TASKS[-1]][t] if u else None
            holds = all(g["holds_3se"] for g in c["guarantees"] if g["task"] == t)
            lines.append(
                f"| {s} | {LABEL[t]} | {st.get('J_ach', float('nan')):.2f} | {st.get('L', float('nan')):.2f} | "
                f"{box_s} | {own['mean']:.2f} ({100 * own['success']:.0f}%) | "
                f"{fin['mean']:.2f} ({100 * fin['success']:.0f}%) | "
                + (f"{ufin['mean']:.2f} ({100 * ufin['success']:.0f}%)" if ufin else "—")
                + f" | {'yes' if holds else 'NO'} |")
    return "\n".join(lines)


def kinds_of(runs):
    order = {"certified": 0, "unconstrained": 1}
    return sorted({k for (k, _) in runs},
                  key=lambda k: (order.get(k, 2), float(k[3:]) if k.startswith("lwf") else 0.0))


def aggregate(runs, seeds):
    out = {}
    for kind in kinds_of(runs):
        R = np.array([[[runs[(kind, s)]["R"][k][j]["mean"] for j in TASKS] for k in TASKS]
                      for s in seeds if (kind, s) in runs])
        S = np.array([[[runs[(kind, s)]["R"][k][j]["success"] for j in TASKS] for k in TASKS]
                      for s in seeds if (kind, s) in runs])
        if R.size == 0:
            continue
        diag = np.array([[r[j, j] for j in range(len(TASKS))] for r in R])
        out[kind] = dict(
            n=int(R.shape[0]), R_mean=R.mean(0).tolist(), R_std=R.std(0).tolist(),
            success_mean=S.mean(0).tolist(),
            final_mean=R[:, -1].mean(0).tolist(), final_std=R[:, -1].std(0).tolist(),
            final_success=S[:, -1].mean(0).tolist(),
            average_final_return=float(R[:, -1].mean()),
            forgetting=(diag[:, :-1] - R[:, -1, :-1]).mean(0).tolist())
    return out


def comparison_table(agg) -> str:
    lines = ["| method (5 seeds, after the last task) | right flag | left hill | valley park | "
             "average | forgetting (tasks 1, 2) | left hill after task 2 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for kind, a in agg.items():
        cells = [f"{m:.2f} ± {sd:.2f} ({100 * sc:.0f}%)"
                 for m, sd, sc in zip(a["final_mean"], a["final_std"], a["final_success"])]
        lines.append(f"| {method_label(kind)} | " + " | ".join(cells)
                     + f" | {a['average_final_return']:.2f} | "
                     + ", ".join(f"{f:.1f}" for f in a["forgetting"])
                     + f" | {a['R_mean'][1][1]:.2f} ({100 * a['success_mean'][1][1]:.0f}%) |")
    return "\n".join(lines)


def scaled_table(runs, seeds, anchors) -> tuple[str, dict]:
    """Scaled returns (R - b) / (u - b) per task (anchors from task_anchors.py), AP = mean over tasks,
    AF = mean over tasks 1..K-1 of (scaled return after the task's own stage - scaled final return)."""
    b = np.array([anchors[t]["b"] for t in TASKS])
    u = np.array([anchors[t]["u"] for t in TASKS])
    head = ["| method (5 seeds, after the last task) | right flag | left hill | valley park | AP | AF |",
            "|---|---:|---:|---:|---:|---:|"]
    out = {}
    for kind in kinds_of(runs):
        R = np.array([[[runs[(kind, s)]["R"][k][j]["mean"] for j in TASKS] for k in TASKS]
                      for s in seeds if (kind, s) in runs])
        S = (R - b) / (u - b)  # (seeds, stage, task)
        fin = S[:, -1]
        ap = fin.mean(1)
        af = np.array([[S[n, i, i] - S[n, -1, i] for i in range(len(TASKS) - 1)] for n in range(S.shape[0])]).mean(1)
        out[kind] = dict(final_mean=fin.mean(0).tolist(), final_std=fin.std(0).tolist(), ap=float(ap.mean()),
                         ap_std=float(ap.std()), af=float(af.mean()), af_std=float(af.std()),
                         own_mean=[float(S[:, i, i].mean()) for i in range(len(TASKS))])
        head.append(f"| {method_label(kind)} | " + " | ".join(f"{m:.3f} ± {sd:.3f}" for m, sd in
                                                               zip(fin.mean(0), fin.std(0)))
                    + f" | {ap.mean():.3f} ± {ap.std():.3f} | {af.mean():.3f} ± {af.std():.3f} |")
    # certified quantities on the same scale
    J = np.array([[runs[("certified", s)]["summary"][t]["J_ach"] for t in TASKS] for s in seeds
                  if ("certified", s) in runs])
    L = np.array([[runs[("certified", s)]["summary"][t]["L"] for t in TASKS] for s in seeds
                  if ("certified", s) in runs])
    for name, M in (("certified J_ach (certified method)", J), ("certified target L (certified method)", L)):
        Ms = (M - b) / (u - b)
        head.append(f"| *{name}* | " + " | ".join(f"{m:.3f}" for m in Ms.mean(0)) + f" | {Ms.mean():.3f} | |")
    anchor_line = ("Anchors: b = −100 (worst) for every task; u = optimum (minimum-time return, true MDP) = "
                   + ", ".join(f"{LABEL[t]} {anchors[t]['u']:.2f}" for t in TASKS) + ".")
    return anchor_line + "\n\n" + "\n".join(head), out


def figure(runs, seeds, path: Path, lwf_kind: str | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8})
    fig, ax = plt.subplots(figsize=(3.33, 2.3), constrained_layout=True)
    x = np.arange(len(TASKS))
    methods = [("certified", BLUE, None), ("unconstrained", ORANGE, "////")]
    if lwf_kind is not None:  # orange may only sit next to blue or aqua
        methods.append((lwf_kind, AQUA, "\\\\\\\\"))
    w = 0.72 / len(methods)
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * w
    for off, (kind, col, hatch) in zip(offsets, methods):
        lab = method_label(kind)
        vals = np.array([[runs[(kind, s)]["R"][TASKS[-1]][t]["mean"] for t in TASKS]
                         for s in seeds if (kind, s) in runs])
        if vals.size == 0:
            continue
        mean = vals.mean(0)
        ax.bar(x + off, mean + 100, w, bottom=-100, color=col if hatch is None else "white",
               edgecolor=col, hatch=hatch, linewidth=1.0, label=lab)
        for i in range(len(TASKS)):
            ax.scatter(np.full(vals.shape[0], x[i] + off), vals[:, i], s=6, color="#222222", zorder=3)
    # certified retention targets (black ticks), one per seed
    for s in seeds:
        c = runs.get(("certified", s))
        if c is None:
            continue
        for i, t in enumerate(TASKS):
            L = c["summary"].get(t, {}).get("L")
            if L is not None and L > -99.999:
                ax.plot([x[i] + offsets[0] - w / 2, x[i] + offsets[0] + w / 2], [L, L],
                        color="black", linewidth=1.2)
    ax.set_xticks(x, [LABEL[t] for t in TASKS])
    ax.set_ylabel("expected discounted return\nafter the last task")
    ax.set_ylim(-101, -25)
    ax.axhline(-100, color="#999999", linewidth=0.6)
    from matplotlib.lines import Line2D

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color="black", linewidth=1.2))
    labels.append("certified target $L_j$ (per seed)")
    handles.append(Line2D([], [], marker="o", linestyle="", color="#222222", markersize=2.5))
    labels.append("seeds (true MDP)")
    ax.legend(handles, labels, frameon=False, loc="upper center", fontsize=6.5, ncol=2,
              columnspacing=0.8, handlelength=1.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    runs = load(root)
    seeds = sorted({s for (_, s) in runs})
    agg = aggregate(runs, seeds)
    tab = table(runs, seeds)
    comp = comparison_table(agg)
    lwf = [k for k in agg if k.startswith("lwf")]
    best = max(lwf, key=lambda k: agg[k]["average_final_return"]) if lwf else None
    scaled_md, scaled = "", None
    if (root / "anchors.json").exists():
        scaled_md, scaled = scaled_table(runs, seeds, json.loads((root / "anchors.json").read_text()))
    (root / "summary_continual.json").write_text(
        json.dumps(dict(seeds=seeds, aggregate=agg, scaled=scaled, best_lwf=best), indent=2))
    (root / "summary_continual.md").write_text(
        (scaled_md + "\n\n" if scaled_md else "") + comp + "\n\n" + tab + "\n")
    print(scaled_md)
    figure(runs, seeds, root / "continual_final_returns.png", best)
    print(comp)
    print("best LwF by average final return:", best)
    print(tab)


if __name__ == "__main__":
    main()
