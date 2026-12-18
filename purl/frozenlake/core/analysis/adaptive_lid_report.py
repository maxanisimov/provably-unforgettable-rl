"""Report on the adaptation-aware LID experiments (core/methods/continual_adaptive_lid.py).

Reads ``<runs_root>/<sequence>/adaptive_lid/runs/<config>/seed_*/result.json`` and ``.../scan/<config>/seed_*/scan.json``
and writes, into ``<runs_root>/<sequence>/adaptive_lid/report/``:
- ``summary.csv`` / ``report.md``: per configuration, mean +- s.e. over seeds of the final mean return, the new-task
  returns, retention, certified bounds, certification success, region size, projection statistics, compute and samples;
- ``transitions.csv``: one row per (configuration, seed, task transition j -> j+1) with the measures of the region the
  next task trained in and the return it reached;
- ``scan.csv``: one row per task-1 candidate of the two-task scan;
- figures ``final_returns.{png,pdf}``, ``new_task_heatmap.{png,pdf}``, ``scan_size_vs_downstream.{png,pdf}``,
  ``sequence_size_vs_downstream.{png,pdf}``.

    .venv/bin/python -m purl.frozenlake.core.analysis.adaptive_lid_report
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from purl.frozenlake.core.orchestration.run_paths import runs_root

LEARNED = 0.25  # a task counts as learned if its return right after training exceeds this
# Families (validated categorical slots 1-5, light mode; controls in neutral grey)
FAMILY_COLORS = {"MaxLID": "#2a78d6", "Hard": "#eb6834", "Soft": "#1baf7a", "Checkpoint / Multi": "#eda100",
                 "Lookahead": "#e87ba4", "Control": "#8a8985"}
SCAN_COLORS = {"maxlid": "#2a78d6", "hard": "#eb6834", "soft": "#1baf7a"}  # first three slots: valid all-pairs
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def family(config: str) -> str:
    if "random" in config or config == "lookahead_maxlid":
        return "Control"
    if config.startswith("lookahead"):
        return "Lookahead"
    if config.startswith(("checkpoint", "multi")):
        return "Checkpoint / Multi"
    if config.startswith("hard"):
        return "Hard"
    if config.startswith("soft"):
        return "Soft"
    return "MaxLID"


def _mean_se(values) -> tuple[float, float, int]:
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0, len(v)


def _spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    for r, v in ((rx, x), (ry, y)):  # average ranks over ties
        for val in np.unique(v):
            idx = v == val
            r[idx] = r[idx].mean()
    return float(np.corrcoef(rx, ry)[0, 1])


def load_runs(root: Path) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = {}
    for path in sorted(root.glob("*/seed_*/result.json")):
        runs.setdefault(path.parent.parent.name, []).append(json.loads(path.read_text()))
    return runs


def per_seed(res: dict) -> dict:
    R = np.asarray(res["returns"], float)
    K = len(R)
    g = np.asarray(res["guaranteed"], float)
    tasks = res["tasks"]
    proj = [t["projection"] for t in tasks[1:] if t["projection"].get("constrained")]
    used = []  # measures of the region task j+1 trained in (a candidate of task j)
    for j in range(K - 1):
        cands = tasks[j].get("candidates") or []
        k = tasks[j + 1].get("outer_candidate")
        used.append(cands[k] if cands and k is not None and k < len(cands) else None)
    attempts = [a for t in tasks for a in t.get("lid_attempts", [])]
    return {
        "seed": int(res["seed"]),
        "final_mean": float(R[:, K - 1].mean()),
        "new_task_mean": float(np.mean([R[j, j] for j in range(1, K)])),
        "diag": [float(R[j, j]) for j in range(K)],
        "final": [float(R[i, K - 1]) for i in range(K)],
        "forgetting": float(np.mean([R[i, i] - R[i, K - 1] for i in range(K - 1)])),
        "min_margin": float(min(R[i, j] - g[i] for i in range(K) for j in range(i, K))),
        "bound_mean": float(g.mean()),
        "guarantee_holds": bool(res["guarantee_holds"]),
        "learned": int(sum(R[j, j] > LEARNED for j in range(K))),
        "cert_success": float(np.mean([a.get("certified", False) for a in attempts])) if attempts else float("nan"),
        "degenerate": int(sum(bool(t.get("lid_degenerate")) for t in tasks)),
        "candidates": float(np.mean([len(t.get("candidates") or []) for t in tasks[:-1]])),
        "used_gm_width": float(np.mean([u["geometric_mean_width"] for u in used if u])) if any(used) else float("nan"),
        "used_movable": float(np.mean([u["movable"] for u in used if u])) if any(used) else float("nan"),
        "significant_steps": float(np.mean([p["significant_step_fraction"] for p in proj])) if proj else float("nan"),
        "projected_steps": float(np.mean([p["projected_step_fraction"] for p in proj])) if proj else float("nan"),
        "mean_displacement": float(np.mean([p["mean_displacement"] for p in proj])) if proj else float("nan"),
        "removed_fraction": float(np.mean([p["mean_displacement_over_step"] for p in proj])) if proj else float("nan"),
        "switches": float(np.mean([p["switches"] for p in proj])) if proj else float("nan"),
        "lid_seconds": float(sum(t.get("lid_seconds", 0.0) for t in tasks)),
        "ppo_seconds": float(sum(t.get("ppo_seconds", 0.0) for t in tasks)),
        "interactions": int(sum(t["ppo_steps"] + t.get("lookahead_transitions", 0) for t in tasks)),
        "lookahead_transitions": int(sum(t.get("lookahead_transitions", 0) for t in tasks)),
        "float32_ok": all(c["float32_greedy_certified"] and c["candidates_certified"]
                          for checks in res["float32_checks"].values() for c in checks),
        "float32_counts": [sum(c[k] for checks in res["float32_checks"].values() for c in checks)
                           for k in ("float32_greedy_certified", "candidates_certified")]
                          + [sum(len(checks) for checks in res["float32_checks"].values())],
        "used": used,
        "R": R,
    }


SUMMARY_KEYS = ["final_mean", "new_task_mean", "forgetting", "bound_mean", "min_margin", "learned", "cert_success",
                "degenerate", "candidates", "used_gm_width", "used_movable", "significant_steps", "projected_steps", "removed_fraction",
                "mean_displacement", "switches", "lid_seconds", "ppo_seconds", "interactions", "lookahead_transitions"]


def summarise(runs: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for config, results in runs.items():
        seeds = [per_seed(r) for r in results]
        K = len(seeds[0]["diag"])
        row = {"config": config, "family": family(config), "seeds": len(seeds),
               "guarantee_holds": f"{sum(s['guarantee_holds'] for s in seeds)}/{len(seeds)}",
               "float32_ok": f"{sum(s['float32_ok'] for s in seeds)}/{len(seeds)}"}
        for key in SUMMARY_KEYS:
            m, se, _ = _mean_se([s[key] for s in seeds])
            row[key], row[key + "_se"] = m, se
        for j in range(K):
            row[f"T{j + 1}_new"], row[f"T{j + 1}_new_se"], _ = _mean_se([s["diag"][j] for s in seeds])
            row[f"T{j + 1}_final"], _, _ = _mean_se([s["final"][j] for s in seeds])
            row[f"T{j + 1}_learned"] = sum(s["diag"][j] > LEARNED for s in seeds)
        row["_seeds"] = seeds
        rows.append(row)
    order = list(FAMILY_COLORS)
    add_paired(rows)
    rows.sort(key=lambda r: (order.index(r["family"]), -r["final_mean"]))
    return rows


def add_paired(summary: list[dict], baseline: str = "maxlid") -> None:
    """Per-seed differences against the baseline (same seeds, same task 1): mean +- s.e., wins / losses, Wilcoxon p."""
    base = next((r for r in summary if r["config"] == baseline), None)
    if base is None:
        return
    by_seed = {s_["seed"]: s_ for s_ in base["_seeds"]}
    try:
        from scipy.stats import wilcoxon
    except ImportError:  # pragma: no cover
        wilcoxon = None
    for r in summary:
        for key in ("final_mean", "new_task_mean"):
            d = np.array([s_[key] - by_seed[s_["seed"]][key] for s_ in r["_seeds"] if s_["seed"] in by_seed])
            m, se, n = _mean_se(d)
            p = float("nan")
            if wilcoxon is not None and n >= 5 and np.any(d != 0):
                p = float(wilcoxon(d).pvalue)
            r[f"d_{key}"], r[f"d_{key}_se"], r[f"d_{key}_wins"], r[f"d_{key}_losses"], r[f"d_{key}_p"] = (
                m, se, int((d > 1e-9).sum()), int((d < -1e-9).sum()), p)


def transition_rows(summary: list[dict]) -> list[dict]:
    out = []
    for row in summary:
        for s_idx, s in enumerate(row["_seeds"]):
            for j, u in enumerate(s["used"]):
                if not u:
                    continue
                rec = {"config": row["config"], "family": row["family"], "seed_index": s_idx, "transition": f"{j + 1}->{j + 2}",
                       "next_task_return": float(s["R"][j + 1, j + 1])}
                for key in ("geometric_mean_width", "mean_width", "movable", "frozen", "fraction_at_cap",
                            "oracle_next_task_linear_gain", "label", "kind", "search_step"):
                    rec[key] = u.get(key)
                out.append(rec)
    return out


def reference_check(runs: dict[str, list[dict]], reference_root: Path) -> dict:
    """MaxLID runs against the existing certified runs: identical returns matrices and guarantees, seed by seed."""
    out = {}
    for res in runs.get("maxlid", []):
        ref_path = reference_root / f"seed_{res['seed']}" / "result.json"
        if not ref_path.exists():
            continue
        ref = json.loads(ref_path.read_text())
        out[res["seed"]] = {"returns_identical": ref["returns"] == res["returns"],
                            "guaranteed_identical": ref["guaranteed"] == res["guaranteed"],
                            "max_abs_return_diff": float(np.nanmax(np.abs(np.asarray(ref["returns"], float)
                                                                          - np.asarray(res["returns"], float))))}
    return out


def load_scan(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.glob("*/seed_*/scan*.json")):
        res = json.loads(path.read_text())
        for r in res["rows"]:
            rows.append({"config": path.parent.parent.name, "seed": res["seed"], **r})
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Figures


def _style(plt):
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                         "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "figure.facecolor": "white", "axes.facecolor": "#fcfcfb", "legend.frameon": False})


def fig_final_returns(summary, out: Path, plt) -> None:
    labels = [r["config"] for r in summary]
    y = np.arange(len(labels))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.22 * len(labels) + 1.2), sharey=True)
    for ax, key, title in ((axes[0], "final_mean", "Final mean return over all tasks"),
                           (axes[1], "new_task_mean", "Mean return on each new task (tasks 2-5)")):
        vals = [r[key] for r in summary]
        errs = [r[key + "_se"] for r in summary]
        colors = [FAMILY_COLORS[r["family"]] for r in summary]
        ax.barh(y, vals, height=0.7, color=colors, edgecolor="white", linewidth=1.0)
        ax.errorbar(vals, y, xerr=errs, fmt="none", ecolor=TEXT, elinewidth=0.8, capsize=1.5)
        if key == "final_mean":  # mean certified lower bound
            ax.scatter([r["bound_mean"] for r in summary], y, marker="|", s=60, color=TEXT, linewidths=1.5,
                       zorder=3)
        for yi, v, e in zip(y, vals, errs):
            ax.text(v + (e if np.isfinite(e) else 0.0) + 0.012, yi, f"{v:.3f}", va="center", fontsize=6.5, color=MUTED)
        ax.set_title(title, fontsize=8.5, color=TEXT, loc="left")
        ax.set_xlim(0, max(0.75, max(vals) + 0.12))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, labels)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values()]
    handles.append(plt.Line2D([], [], color=TEXT, marker="|", linestyle="none", markersize=9, markeredgewidth=1.5))
    fig.legend(handles, list(FAMILY_COLORS) + ["mean certified bound"], loc="lower center", ncol=7, fontsize=7,
               bbox_to_anchor=(0.55, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"final_returns.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_heatmap(summary, out: Path, plt) -> None:
    K = max(len(r["_seeds"][0]["diag"]) for r in summary)
    M = np.array([[r.get(f"T{j + 1}_new", np.nan) for j in range(K)] for r in summary])
    fig, ax = plt.subplots(figsize=(4.2, 0.22 * len(summary) + 1.0))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#f0efec", "#86b6ef", "#2a78d6", "#104281"])
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=0.65, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(K):
            if np.isnan(M[i, j]):
                continue
            ax.text(j, i, f"{M[i, j]:.2f}\n{summary[i][f'T{j + 1}_learned']}/{summary[i]['seeds']}",
                    ha="center", va="center", fontsize=5.5, color="white" if M[i, j] > 0.4 else TEXT)
    ax.set_xticks(range(K), [f"T{j + 1}" for j in range(K)])
    ax.set_yticks(range(len(summary)), [r["config"] for r in summary])
    ax.grid(False)
    ax.set_title("Return on each task right after training on it\n(mean; seeds with return > 0.25)", fontsize=8,
                 loc="left", color=TEXT)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"new_task_heatmap.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_scan(scan, out: Path, plt) -> dict:
    if not scan:
        return {}
    panels = [("geometric_mean_width", "Geometric-mean width of the task-1 box", True),
              ("search_step", "Search step of the candidate", False),
              ("oracle_next_task_linear_gain", "First-order task-2 gain of the box\n(analysis only: true model)", True)]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    stats = {}
    for ax, (key, xlabel, logx) in zip(axes, panels):
        for kind, color in SCAN_COLORS.items():
            pts = [(r[key], r["task2_greedy"]) for r in scan if r["label"].startswith(kind) and r.get(key) is not None]
            if pts:
                x, yv = zip(*pts)
                ax.scatter(x, yv, s=14, color=color, edgecolor="white", linewidth=0.6, label=kind, alpha=0.9)
        within = []
        for seed in sorted({r["seed"] for r in scan}):
            rs = [r for r in scan if r["seed"] == seed and r.get(key) is not None]
            within.append(_spearman([r[key] for r in rs], [r["task2_greedy"] for r in rs]))
        rho = float(np.nanmean(within)) if within else float("nan")
        stats[key] = {"mean_within_seed_spearman": rho, "per_seed": within}
        ax.set_title(f"within-seed Spearman {rho:+.2f}", fontsize=7.5, color=MUTED, loc="left")
        ax.set_xlabel(xlabel)
        if logx:
            ax.set_xscale("log")
    axes[0].set_ylabel("Task-2 return after PPO in the box")
    handles = [plt.Line2D([], [], marker="o", linestyle="none", markersize=5, color=c) for c in SCAN_COLORS.values()]
    axes[0].legend(handles, list(SCAN_COLORS), fontsize=7, loc="center left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"scan_size_vs_downstream.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return stats


def fig_sequence(trans, out: Path, plt) -> dict:
    if not trans:
        return {}
    keys = sorted({t["transition"] for t in trans})
    fig, axes = plt.subplots(1, len(keys), figsize=(7.0, 2.2), sharey=True, squeeze=False)
    stats = {}
    for ax, key in zip(axes[0], keys):
        rs = [t for t in trans if t["transition"] == key]
        yv = [t["next_task_return"] for t in rs]
        for name, pick, color in (("MaxLID", lambda t: t["config"] == "maxlid", SCAN_COLORS["maxlid"]),
                                  ("other strategies", lambda t: t["config"] != "maxlid", SCAN_COLORS["hard"])):
            pts = [(t["mean_width"], t["next_task_return"]) for t in rs if pick(t)]
            if pts:
                xs, ys = zip(*pts)
                ax.scatter(xs, ys, s=9, color=color, edgecolor="white", linewidth=0.5, alpha=0.85, label=name)
        stats[key] = {"n": len(rs), **{f"spearman_{m}": _spearman([t.get(m) for t in rs], yv) for m in
                                      ("mean_width", "geometric_mean_width", "movable", "oracle_next_task_linear_gain")}}
        ax.set_xscale("log")
        ax.set_title(f"T{key}: rho(mean width) {stats[key]['spearman_mean_width']:+.2f}\n"
                     f"rho(1st-order gain) {stats[key]['spearman_oracle_next_task_linear_gain']:+.2f}", fontsize=7,
                     color=MUTED, loc="left")
        ax.set_xlabel("mean width of region used")
    axes[0][0].set_ylabel("Return on the new task")
    handles = [plt.Line2D([], [], marker="o", linestyle="none", markersize=4, color=c)
               for c in (SCAN_COLORS["maxlid"], SCAN_COLORS["hard"])]
    axes[0][-1].legend(handles, ["MaxLID", "other strategies"], fontsize=6, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"sequence_size_vs_downstream.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return stats


# ---------------------------------------------------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = [k for k in rows[0] if not k.startswith("_")]
    for r in rows[1:]:
        keys += [k for k in r if k not in keys and not k.startswith("_")]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def _fmt(m, se=None, digits=3) -> str:
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "-"
    return f"{m:.{digits}f}" + (f" ± {se:.{digits}f}" if se is not None and not math.isnan(se) else "")


def write_markdown(summary, scan_stats, seq_stats, path: Path, ref: dict | None = None) -> None:
    K = max(len(r["_seeds"][0]["diag"]) for r in summary)
    lines = ["# Adaptation-aware LIDs: results", "",
             "Mean ± s.e. over seeds. *Final* = mean over all tasks of the final policy's exact greedy return; "
             "*new* = mean return on tasks 2-5 right after training on each; *bound* = mean certified lower bound "
             "(guarantee); *margin* = min over (i, j >= i) of return_i after task j minus guarantee_i (>= 0 when every "
             "guarantee holds); *sig.* = fraction of PPO steps whose projection removed > 10% of the step's norm; *removed* = mean of "
             "||projection|| / ||proposed Adam step|| over PPO steps (tasks 2-5); *gm width* / *movable* = geometric-mean "
             "width and number of movable parameters of the region each new task trained in.", "",
             "| Config | n | Final | New | Forgetting | Bound | Margin | Holds | Learned | Cert. | gm width | movable | "
             "sig. | removed | switches | LID s | samples |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f32 = np.sum([s_["float32_counts"] for r in summary for s_ in r["_seeds"]], axis=0)
    lines[3:3] = ["", f"Float32 deployment checks over every run: the deployed float32 actor's greedy action is "
                      f"certified in {f32[0]}/{f32[2]} checks; the stricter tie check (every action within the float32 "
                      f"rounding-error bound of the best logit is certified) passes in {f32[1]}/{f32[2]}."]
    if ref:
        same = sum(v["returns_identical"] and v["guaranteed_identical"] for v in ref.values())
        lines[3:3] = ["", f"MaxLID reproduces the existing `certified_box3000_rerun` runs: returns matrix and guarantees "
                      f"identical in {same}/{len(ref)} seeds (largest return difference "
                      f"{max(v['max_abs_return_diff'] for v in ref.values()):.2e})."]
    for r in summary:
        lines.append(
            f"| {r['config']} | {r['seeds']} | {_fmt(r['final_mean'], r['final_mean_se'])} | "
            f"{_fmt(r['new_task_mean'], r['new_task_mean_se'])} | {_fmt(r['forgetting'])} | {_fmt(r['bound_mean'])} | "
            f"{_fmt(r['min_margin'])} | {r['guarantee_holds']} | {_fmt(r['learned'], digits=1)} | "
            f"{_fmt(r['cert_success'], digits=2)} | {_fmt(r['used_gm_width'])} | {_fmt(r['used_movable'], digits=0)} | "
            f"{_fmt(r['significant_steps'], digits=2)} | {_fmt(r['removed_fraction'], digits=2)} | "
            f"{_fmt(r['switches'], digits=0)} | "
            f"{_fmt(r['lid_seconds'], digits=0)} | {int(r['interactions'])} |")
    lines += ["", "## Paired difference from MaxLID (same seeds and task 1)", "",
              "Mean ± s.e. of the per-seed difference; wins/losses = seeds above/below MaxLID; p = Wilcoxon signed-rank.",
              "", "| Config | n | Δ final | W/L | p | Δ new-task | W/L | p |", "|---|---|---|---|---|---|---|---|"]
    for r in summary:
        if "d_final_mean" not in r or r["config"] == "maxlid":
            continue
        lines.append(f"| {r['config']} | {r['seeds']} | {_fmt(r['d_final_mean'], r['d_final_mean_se'])} | "
                     f"{r['d_final_mean_wins']}/{r['d_final_mean_losses']} | {_fmt(r['d_final_mean_p'], digits=2)} | "
                     f"{_fmt(r['d_new_task_mean'], r['d_new_task_mean_se'])} | "
                     f"{r['d_new_task_mean_wins']}/{r['d_new_task_mean_losses']} | {_fmt(r['d_new_task_mean_p'], digits=2)} |")
    lines += ["", "## Return on each new task (right after training on it)", "",
              "| Config | " + " | ".join(f"T{j + 1}" for j in range(K)) + " |", "|---|" + "---|" * K]
    for r in summary:
        lines.append(f"| {r['config']} | " + " | ".join(
            f"{r[f'T{j + 1}_new']:.3f} ({r[f'T{j + 1}_learned']}/{r['seeds']})" if f"T{j + 1}_new" in r else "-"
            for j in range(K)) + " |")
    if seq_stats:
        lines += ["", "## Does region size predict the next task's return? (sequence runs, pooled over configs)", "",
                  "Spearman correlation between a measure of the region the new task trained in and the return it "
                  "reached. *First-order gain* = max over the box of g . (theta' - theta_j), g the exact gradient of the "
                  "new task's tau=1 return at theta_j (analysis only: uses the true model).", "",
                  "| Transition | n | mean width | gm width (movable) | movable params | first-order gain |",
                  "|---|---|---|---|---|---|"]
        for k, v in seq_stats.items():
            lines.append(f"| {k} | {v['n']} | {v['spearman_mean_width']:+.2f} | "
                         f"{v['spearman_geometric_mean_width']:+.2f} | {v['spearman_movable']:+.2f} | "
                         f"{v['spearman_oracle_next_task_linear_gain']:+.2f} |")
    if scan_stats:
        lines += ["", "## Two-task scan: task 2 trained inside each task-1 candidate", "",
                  "| Measure | mean within-seed Spearman with task-2 return |", "|---|---|"]
        for k, v in scan_stats.items():
            lines.append(f"| {k} | {v['mean_within_seed_spearman']:+.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sequence", default="slippery_5x5_sequence")
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    root = args.root or runs_root() / args.sequence / "adaptive_lid"
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    runs = load_runs(root / "runs")
    summary = summarise(runs) if runs else []
    trans = transition_rows(summary)
    scan = load_scan(root / "scan")
    _write_csv(out / "summary.csv", summary)
    _write_csv(out / "transitions.csv", trans)
    _write_csv(out / "scan.csv", scan)
    seq_stats, scan_stats = {}, {}
    if summary:
        fig_final_returns(summary, out, plt)
        fig_heatmap(summary, out, plt)
        seq_stats = fig_sequence(trans, out, plt)
    scan_stats = fig_scan(scan, out, plt)
    ref = reference_check(runs, root.parent / "certified_box3000_rerun")
    if summary:
        write_markdown(summary, scan_stats, seq_stats, out / "report.md", ref)
    (out / "correlations.json").write_text(json.dumps({"sequence": seq_stats, "scan": scan_stats,
                                                       "maxlid_reference_check": ref}, indent=1))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
