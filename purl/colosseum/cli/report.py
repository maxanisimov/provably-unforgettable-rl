"""Summary of every method on a Colosseum sequence: tables (markdown) and a final-return figure.

    python -m purl.colosseum.cli.report --sequence taxi_sequence

R[i][j] = returns_greedy[i][j] = exact return on task i after stage j (undiscounted H-step return). ACC = mean_i R[i][K-1];
AF = mean_{i<K} (max_{j>=i} R[i][j] - R[i][K-1]); plasticity = mean_i R[i][i]. Normalised values divide by each task's
optimal return. For the certified runs the table adds the guaranteed lower bounds (mean over tasks, and as a fraction
of the final return) and whether every guarantee held in every seed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from purl import paths

import numpy as np

RUNS = [("PURL (certified)", "crl_certified"), ("Fine-tuning (PPO)", "crl_finetune"), ("LwF", "crl_lwf"),
        ("CLEAR", "crl_clear"), ("PNN", "crl_pnn")]
COLORS = {"crl_certified": "#2a78d6", "crl_finetune": "#eb6834", "crl_lwf": "#eda100", "crl_clear": "#e87ba4",
          "crl_pnn": "#4a3aa7"}
HATCHES = {"crl_certified": "", "crl_finetune": "////", "crl_lwf": "....", "crl_clear": "xxxx", "crl_pnn": "++++"}


def ms(x) -> str:
    x = np.asarray(x, dtype=float)
    return f"{x.mean():.3f} ± {x.std(ddof=1) / np.sqrt(len(x)):.3f}" if len(x) > 1 else f"{x.mean():.3f}"


def load(root: Path, run: str) -> list[dict]:
    return [json.load(p.open()) for p in sorted((root / run).glob("seed_*/result.json"),
                                                key=lambda p: int(p.parent.name.split("_")[1]))]


def summarise(root: Path, runs=RUNS, extra_runs: list[tuple[str, str]] = ()) -> tuple[str, dict]:
    ref = next((r for _, run in [*runs, *extra_runs] for r in load(root, run)), None)
    if ref is None:
        raise SystemExit(f"No results under {root}.")
    opt = np.array(ref["optimal_returns"])
    rand = np.array(ref.get("random_policy_returns", [np.nan] * len(opt)))
    K = len(opt)
    names = [t["name"] for t in ref["task_descriptions"]]
    lines = [f"# {root.name}: all methods (greedy policy, exact undiscounted {ref['horizon']}-step returns; mean ± s.e. "
             f"over seeds)", "",
             f"Tasks: {', '.join(names)}. Optimal returns {' / '.join(f'{o:.2f}' for o in opt)}; uniform-random policy "
             f"{' / '.join(f'{v:.2f}' for v in rand)}.", "",
             "| Method | seeds | ACC (final mean) | ACC / optimum | AF | Plasticity (mean R[i,i]) | Plasticity / optimum | "
             "Tasks learned (R[i,i] ≥ ½ opt) | Own stage " + "/".join(f"T{i + 1}" for i in range(K)) + " | Final "
             + "/".join(f"T{i + 1}" for i in range(K)) + " | Guaranteed LB (mean, fraction of final) | Guarantees hold |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    data = {}
    for label, run in [*runs, *extra_runs]:
        res = load(root, run)
        if not res:
            lines.append(f"| {label} | 0 | | | | | | | | | | |")
            continue
        Rs = np.array([r["returns_greedy"] for r in res])  # [seed, task, stage]
        final = Rs[:, :, -1]
        diag = np.array([[Rs[s, i, i] for i in range(K)] for s in range(len(res))])
        af = np.array([np.mean([max(Rs[s, i, i:]) - Rs[s, i, -1] for i in range(K - 1)]) for s in range(len(res))])
        learned = (diag >= 0.5 * opt).sum(1)
        lb_text, holds_text = "", ""
        if res[0].get("mode") == "certified":
            G = np.array([[g if g is not None else 0.0 for g in r["guaranteed"]] for r in res])
            frac = np.where(final > 0, G / np.maximum(final, 1e-12), np.nan)
            lb_text = f"{ms(G.mean(1))}, {np.nanmean(frac):.2f}"
            holds = [bool(r["guarantee_holds"]) for r in res]
            holds_text = f"{sum(holds)}/{len(holds)}"
            data[run + "_lb"] = G
        data[run] = {"final": final, "diag": diag, "af": af, "seeds": len(res)}
        lines.append(f"| {label} | {len(res)} | {ms(final.mean(1))} | {ms((final / opt).mean(1))} | {ms(af)} | "
                     f"{ms(diag.mean(1))} | {ms((diag / opt).mean(1))} | {learned.mean():.1f} / {K} | "
                     f"{'/'.join(f'{v:.2f}' for v in diag.mean(0))} | {'/'.join(f'{v:.2f}' for v in final.mean(0))} | "
                     f"{lb_text} | {holds_text} |")
    return "\n".join(lines) + "\n", {"opt": opt, "K": K, "names": names, **data}


def figure(root: Path, data: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    K, opt = data["K"], data["opt"]
    runs = [(label, run) for label, run in RUNS if run in data]
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    width = 0.8 / len(runs)
    for m, (label, run) in enumerate(runs):
        final = data[run]["final"] / opt
        mean, se = final.mean(0), final.std(0, ddof=1) / np.sqrt(len(final))
        xs = np.arange(K) + (m - (len(runs) - 1) / 2) * width
        ax.bar(xs, mean, width, yerr=se, color=COLORS[run], hatch=HATCHES[run], edgecolor="white", linewidth=0.5,
               label=label, error_kw={"lw": 0.8, "capsize": 2})
        if run + "_lb" in data:
            lb = (data[run + "_lb"] / opt).mean(0)
            ax.hlines(lb, xs - width / 2, xs + width / 2, colors="black", linewidth=1.5, zorder=3)
    ax.set_xticks(np.arange(K))
    ax.set_xticklabels([f"Task {i + 1}" for i in range(K)])
    ax.set_ylabel("Final return / optimum")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"{root.name}: returns after the last task (black: certified lower bound)", fontsize=9)
    ax.legend(fontsize=7, ncol=len(runs), loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--root", type=Path, default=paths.COLOSSEUM / "runs")
    parser.add_argument("--extra-run", action="append", default=[], metavar="LABEL=RUN")
    args = parser.parse_args()
    root = args.root / args.sequence
    extra = [tuple(e.split("=", 1)) for e in args.extra_run]
    text, data = summarise(root, extra_runs=extra)
    (root / "summary_all_methods.md").write_text(text, encoding="utf-8")
    print(text)
    figure(root, data, root / "final_returns.png")
    print(f"figure: {root / 'final_returns.png'}")


if __name__ == "__main__":
    main()
