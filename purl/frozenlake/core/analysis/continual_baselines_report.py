"""Compare the continual-RL baselines with the certified method on a task sequence: tables, CSVs and figures.

Reads ``<root>/<sequence>/<run>/seed_*/result.json`` for the certified runs (``certified``, ``certified_sampled_tau1``),
plain PPO (``unconstrained``), the earlier EWC sweep (``ewc_lambda*``) and every baseline run ``crl_<method>``, plus the
tuning runs under ``tuning/``. All returns are exact expected discounted returns on the true models (evaluation only).

Definitions (R[i, j] = return on task i after training through task j, tasks 0-based, K tasks):
- ACC (final average return) = mean_i R[i, K-1].
- Forgetting (headline, Chaudhry et al. 2018) = mean_{i < K-1} max_{l in [i, K-2]} R[i, l] - R[i, K-1]; the diagonal
  form R[i, i] - R[i, K-1] (used by ``continual_methods_summary.py``) is reported alongside.
- BWT (Lopez-Paz & Ranzato 2017) = mean_{i < K-1} R[i, K-1] - R[i, i].
- Zero-shot forward transfer = mean_{i > 0} R[i, i-1] - R_init[i], R_init = the seeded random initial actor.
- Learning-efficiency forward transfer (Continual World) = mean_i (AUC_i - AUC_i^ref) / (1 - AUC_i^ref), with AUC the
  mean of task i's optimum-normalised exact return over the learning curve while training on task i, and the reference
  the same seed's single-task network (``crl_single_task``, trained with ppo_first; later tasks of the sequential
  methods use ppo_later).
- Plasticity = mean_i R[i, i]; a task counts as learned in a seed when R[i, i] >= 0.5 * optimum_i.
- Threshold violations (empirical, never a guarantee): over seeds and pairs (i, j > i), R[i, j] < J_i^min with
  J_i^min = rho * R[i, i] (rho = 1, 0.9); and over pairs (i, j >= i) against the certified run's per-seed guarantee
  ``certified/seed_s: guaranteed[i]`` (greedy). Frequency, mean and max shortfall.
Mean ± s.e. over seeds (ddof = 1). Outputs go to ``<root>/<sequence>/baselines_report/``.

    .venv/bin/python -m purl.frozenlake.core.analysis.continual_baselines_report
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from purl.frozenlake.core.methods.crl_baselines.registry import (
    LABELS,
    METHODS,
    PRIORITY,
)
from purl.frozenlake.core.orchestration.run_paths import runs_root

# Categorical slots 1-5 of the dataviz reference palette (light), validated: adjacent CVD dE >= 9.1, normal >= 19.6.
TASK_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
BASELINE_COLOR, OURS_COLOR = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SHORT = {"certified": "Certified PPO-PGD (ours)", "certified_tau1": "Certified (ours, τ=1)",
         "ppo_existing": "PPO (existing runs)", "ewc_lambda500": "EWC λ=500 (existing)",
         "ewc_lambda5000": "EWC λ=5000 (existing)", "ewc_lambda50000": "EWC λ=50000 (existing)",
         "finetune": "Fine-tuning", "pc": "Policy Consol.", "multitask": "Multitask (oracle)",
         "single_task": "Single-task nets", "klppo": "KL-PPO (PC control)"}


def short_label(method: str) -> str:
    return SHORT.get(method, LABELS.get(method, method))


def load_run(root: Path, run: str, seeds: list[int] | None = None) -> list[dict]:
    paths = sorted((root / run).glob("seed_*/result.json"), key=lambda p: int(p.parent.name.split("_")[1]))
    results = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    return [r for r in results if seeds is None or int(r["seed"]) in seeds]


def returns_of(result: dict, policy: str) -> np.ndarray:
    key = {"greedy": "returns_greedy", "sampled": "returns_sampled"}[policy]
    if key in result:
        return np.array(result[key], dtype=float)
    if policy == "greedy" or result.get("policy") == "sampled":  # old schema: `returns` is the run's own policy
        return np.array(result["returns"], dtype=float)
    raise KeyError(key)


def mean_se(values) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")


def fmt(values, digits: int = 3) -> str:
    m, s = mean_se(values)
    if not np.isfinite(m):
        return "–"
    return f"{m:.{digits}f} ± {s:.{digits}f}" if np.isfinite(s) else f"{m:.{digits}f}"


def seed_metrics(R: np.ndarray, init: np.ndarray | None, optimum: np.ndarray, guaranteed: np.ndarray | None,
                 joint: bool = False) -> dict:
    K = R.shape[0]
    final = R[:, K - 1]
    out = {"acc": float(final.mean())}
    for i in range(K):
        out[f"final_T{i + 1}"] = float(final[i])
    if joint:  # the multitask oracle has no sequential diagonal
        return out
    out["forgetting"] = float(np.mean([max(R[i, l] for l in range(i, K - 1)) - R[i, K - 1] for i in range(K - 1)]))
    out["forgetting_diag"] = float(np.mean([R[i, i] - R[i, K - 1] for i in range(K - 1)]))
    out["bwt"] = float(np.mean([R[i, K - 1] - R[i, i] for i in range(K - 1)]))
    out["plasticity"] = float(np.mean(np.diag(R)))
    out["tasks_learned"] = int(sum(R[i, i] >= 0.5 * optimum[i] for i in range(K)))
    if init is not None:
        out["fwt_zero_shot"] = float(np.mean([R[i, i - 1] - init[i] for i in range(1, K)]))
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    for rho in (1.0, 0.9):
        short = [rho * R[i, i] - R[i, j] for i, j in pairs]
        viol = [s for s in short if s > 1e-12]
        out[f"viol_rho{rho:g}_freq"] = len(viol) / len(pairs)
        out[f"viol_rho{rho:g}_mean"] = float(np.mean(viol)) if viol else 0.0
        out[f"viol_rho{rho:g}_max"] = float(np.max(viol)) if viol else 0.0
    if guaranteed is not None:
        pairs_lb = [(i, j) for i in range(K) for j in range(i, K)]
        short = [guaranteed[i] - R[i, j] for i, j in pairs_lb]
        viol = [s for s in short if s > 1e-9]
        out["viol_certLB_freq"] = len(viol) / len(pairs_lb)
        out["viol_certLB_mean"] = float(np.mean(viol)) if viol else 0.0
        out["viol_certLB_max"] = float(np.max(viol)) if viol else 0.0
    return out


def curve_auc(result: dict, task: int, optimum: float) -> float | None:
    curves = result.get("curves") or {}
    vals = [g[task] / optimum for t, g in zip(curves.get("task", []), curves.get("greedy", [])) if t == task + 1]
    return float(np.mean(vals)) if vals else None


def forward_transfer(result: dict, reference: dict | None, optimum: np.ndarray) -> float | None:
    if reference is None or not result.get("curves", {}).get("task"):
        return None
    fts = []
    for i in range(len(optimum)):
        auc, ref = curve_auc(result, i, optimum[i]), curve_auc(reference, i, optimum[i])
        if auc is None or ref is None or ref >= 1.0:
            continue
        fts.append((auc - ref) / (1.0 - ref))
    return float(np.mean(fts)) if fts else None


def initial_and_optimum(results: list[dict]) -> tuple[dict[int, np.ndarray], np.ndarray]:
    init = {int(r["seed"]): np.array(r["initial_returns_greedy"]) for r in results if "initial_returns_greedy" in r}
    opt = next(np.array(r["optimal_returns"]) for r in results if "optimal_returns" in r)
    return init, opt


def build_rows(root: Path, seeds: list[int]) -> tuple[list[dict], list[dict], dict]:
    """Per method x policy: per-seed metrics rows and the stacked R matrices."""
    certified = {int(r["seed"]): np.array(r["guaranteed"], dtype=float) for r in load_run(root, "certified", seeds)}
    entries = [("certified", "Certified PPO-PGD (ours, greedy guarantee)", "certified", "greedy", True),
               ("certified_tau1", "Certified PPO-PGD (ours, τ=1 guarantee)", "certified_sampled_tau1", "sampled",
                True),
               ("ppo_existing", "PPO (existing `unconstrained` runs)", "unconstrained", "greedy", True)]
    for lam in ("500", "5000", "50000"):
        entries.append((f"ewc_lambda{lam}", f"EWC λ={lam} (existing runs)", f"ewc_lambda{lam}", "both", True))
    for name in METHODS:
        entries.append((name, LABELS[name], f"crl_{name}", "both", False))
    all_crl = [r for name in METHODS for r in load_run(root, f"crl_{name}", seeds)]
    init_by_seed, optimum = initial_and_optimum(all_crl) if all_crl else ({}, None)
    single = {int(r["seed"]): r for r in load_run(root, "crl_single_task", seeds)}
    rows, matrices = [], {}
    for key, label, run, policies, existing in entries:
        results = load_run(root, run, seeds)
        if not results:
            continue
        for policy in (("greedy", "sampled") if policies == "both" else (policies,)):
            Rs = []
            for r in results:
                seed = int(r["seed"])
                R = returns_of(r, policy)
                Rs.append(R)
                m = seed_metrics(R, init_by_seed.get(seed) if policy == "greedy" else None, optimum,
                                 certified.get(seed) if policy == "greedy" else None,
                                 joint=r.get("method") == "multitask")
                if policy == "greedy" and not existing and r.get("method") not in ("single_task", "multitask"):
                    m["ft_auc"] = forward_transfer(r, single.get(seed), optimum)
                tasks = r.get("tasks", [])
                m.update(seed=seed, method=key, label=label, policy=policy, run=run,
                         seconds=float(r.get("seconds", np.nan)),
                         interactions=sum(int(t.get("interactions", t.get("ppo_steps", 0))) for t in tasks),
                         gradient_steps=sum(int(t.get("gradient_steps", 0)) for t in tasks) or None,
                         replayed_samples=sum(int(t.get("replayed_samples", 0)) for t in tasks) or None,
                         source_hash=r.get("source_hash"))
                storage = tasks[-1].get("storage") if tasks else None
                if storage:
                    m.update({f"storage_{k}": v for k, v in storage.items() if isinstance(v, (int, float))})
                if "inference" in r:
                    m.update(shared_policy=r["inference"]["shared_policy"],
                             task_id_required=r["inference"]["task_id_required_at_inference"])
                rows.append(m)
            matrices[(key, policy)] = np.stack(Rs)
    return rows, matrices, {"optimum": optimum, "certified": certified}


def tuning_table(root: Path) -> list[dict]:
    out = []
    for run_dir in sorted((root / "tuning").glob("crl_*")):
        results = load_run(root / "tuning", run_dir.name)
        if not results:
            continue
        accs = [returns_of(r, "greedy")[:, -1].mean() for r in results]
        accs_s = [returns_of(r, "sampled")[:, -1].mean() for r in results]
        out.append({"run": run_dir.name, "method": results[0]["method"], "settings": results[0]["hyperparameters"],
                    "seeds": [int(r["seed"]) for r in results], "acc_greedy": accs, "acc_sampled": accs_s})
    return out


def write_csvs(out: Path, rows: list[dict], matrices: dict) -> None:
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("method", "label", "policy", "seed"), k))
    with (out / "metrics_per_seed.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with (out / "returns_long.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "policy", "seed_index", "task_i", "after_task_j", "return"])
        for (method, policy), R in matrices.items():
            for s, i, j in np.ndindex(*R.shape):
                w.writerow([method, policy, s, i + 1, j + 1, R[s, i, j]])


def summary_table(rows: list[dict], policy: str) -> list[str]:
    cols = [("acc", "ACC"), ("forgetting", "Forgetting"), ("bwt", "BWT"), ("plasticity", "Plasticity"),
            ("fwt_zero_shot", "FWT (zero-shot)"), ("ft_auc", "FT (AUC)"), ("viol_rho0.9_freq", "Viol. ρ=0.9"),
            ("viol_certLB_freq", "Viol. cert. LB")]
    lines = ["| Method | Inference | Seeds | " + " | ".join(c for _, c in cols) + " |",
             "|---|---|---|" + "---|" * len(cols)]
    order = list(dict.fromkeys(r["method"] for r in rows))
    for method in order:
        rs = [r for r in rows if r["method"] == method and r["policy"] == policy]
        if not rs:
            continue
        inference = ("task-specific (needs id)" if rs[0].get("task_id_required") else "shared") \
            if "shared_policy" in rs[0] else "shared"
        cells = [fmt([r.get(k) if r.get(k) is not None else np.nan for r in rs]) for k, _ in cols]
        lines.append(f"| {rs[0]['label']} | {inference} | {len(rs)} | " + " | ".join(cells) + " |")
    return lines


def final_row_table(rows: list[dict], policy: str, K: int) -> list[str]:
    lines = ["| Method | " + " | ".join(f"T{i + 1}" for i in range(K)) + f" | Tasks learned (of {K}) |",
             "|---|" + "---|" * (K + 1)]
    for method in dict.fromkeys(r["method"] for r in rows):
        rs = [r for r in rows if r["method"] == method and r["policy"] == policy]
        if rs:
            learned = fmt([r.get("tasks_learned", np.nan) for r in rs], 1)
            lines.append(f"| {rs[0]['label']} | " + " | ".join(fmt([r[f'final_T{i + 1}'] for r in rs])
                                                                 for i in range(K)) + f" | {learned} |")
    return lines


def cost_table(rows: list[dict]) -> list[str]:
    lines = ["| Method | Env. steps | Gradient steps | Replayed samples | Wall-clock (h) | Inference params | "
             "Stored params | Memory (transitions) | Mask bits |", "|---|---|---|---|---|---|---|---|---|"]
    for method in dict.fromkeys(r["method"] for r in rows):
        rs = [r for r in rows if r["method"] == method and r["policy"] == "greedy"]
        if not rs or "storage_inference_params" not in rs[0]:
            continue
        g = lambda k: rs[0].get(k) or 0  # noqa: E731
        lines.append(f"| {rs[0]['label']} | {g('interactions'):,} | {g('gradient_steps'):,} | "
                     f"{g('replayed_samples'):,} | {np.mean([r['seconds'] for r in rs]) / 3600:.2f} | "
                     f"{g('storage_inference_params'):,} | {g('storage_stored_params'):,} | "
                     f"{g('storage_memory_transitions'):,} | {g('storage_mask_bits'):,} |")
    return lines


def figures(out: Path, rows: list[dict], matrices: dict, root: Path, seeds: list[int], optimum) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    written = []
    # 1. Final average return per method (single series; ours in the second slot), greedy and tau = 1, one shared
    #    method order (by greedy ACC) so the two panels read side by side.
    methods = list(dict.fromkeys(r["method"] for r in rows))
    acc = {(m, p): [r["acc"] for r in rows if r["method"] == m and r["policy"] == p] for m in methods
           for p in ("greedy", "sampled")}
    # One certified row: each panel shows the run certified for that execution (as continual_methods_summary.py).
    acc[("certified", "sampled")] = acc.get(("certified_tau1", "sampled"), [])
    methods = [m for m in methods if m not in ("certified_tau1", "ppo_existing")]  # PPO = fine-tuning, bit for bit
    order = sorted([m for m in methods if acc[(m, "greedy")] or acc[(m, "sampled")]],
                   key=lambda m: mean_se(acc[(m, "greedy")] or acc[(m, "sampled")])[0])
    fig, axes = plt.subplots(1, 2, figsize=(10, 1.2 + 0.32 * len(order)), sharey=True, layout="constrained")
    y = np.arange(len(order))
    for ax, policy, title in ((axes[0], "greedy", "Greedy execution"), (axes[1], "sampled", "Sampled (τ = 1)")):
        stats = [mean_se(acc[(m, policy)]) if acc[(m, policy)] else (np.nan, np.nan) for m in order]
        ax.barh(y, [s[0] for s in stats], xerr=[0 if not np.isfinite(s[1]) else s[1] for s in stats], height=0.6,
                color=[OURS_COLOR if m.startswith("certified") else BASELINE_COLOR for m in order],
                error_kw={"ecolor": MUTED, "lw": 1}, edgecolor="white", linewidth=2)
        ax.set_yticks(y, [short_label(m) for m in order])
        ax.set_title(title, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.supxlabel("Final average return over the 5 tasks (mean ± s.e. over seeds; exact, γ = 0.98)", fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"final_average_return.{ext}", dpi=200)
    plt.close(fig)
    written.append("final_average_return")

    # 2. Retention curves: small multiples, one panel per sequential method; one line per task (fixed task colours).
    methods = [m for m in METHODS if m not in ("multitask", "single_task")]
    curves = {m: load_run(root, f"crl_{m}", seeds) for m in methods}
    methods = [m for m in methods if curves[m] and curves[m][0].get("curves", {}).get("task")]
    if methods:
        ncol = 4
        nrow = int(np.ceil(len(methods) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.4 * nrow), sharex=True, sharey=True, squeeze=False)
        for ax, m in zip(axes.flat, methods):
            res = curves[m]
            c = res[0]["curves"]
            per_task_steps = int(res[0]["tasks"][0]["ppo_steps"])  # nominal per-task budget (incl. extra phases)
            x = np.array([(t - 1) * per_task_steps + s for t, s in zip(c["task"], c["step"])]) / 1e6
            G = np.mean([np.array(r["curves"]["greedy"]) for r in res], axis=0)
            for i in range(G.shape[1]):
                ax.plot(x, G[:, i], color=TASK_COLORS[i], lw=1.6, label=f"Task {i + 1}")
            for b in range(1, 5):
                ax.axvline(b * per_task_steps / 1e6, color=GRID, lw=0.8, zorder=0)
            ax.set_title(short_label(m), color=INK, loc="left", fontsize=9)
            ax.grid(axis="y", color=GRID, lw=0.6)
        for ax in axes.flat[len(methods):]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel("Environment steps (M), tasks in order")
        for ax in axes[:, 0]:
            ax.set_ylabel("Exact greedy return")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        for ext in ("png", "pdf"):
            fig.savefig(out / f"retention_curves.{ext}", dpi=200)
        plt.close(fig)
        written.append("retention_curves")

    # 3. Mean return matrices (sequential single-hue ramp), small multiples.
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL)
    keys = [k for k in matrices if k[1] == "greedy"]
    ncol = 6
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 2.4 * nrow), squeeze=False, layout="constrained")
    vmax = max(float(np.nanmax(matrices[k].mean(0))) for k in keys)
    for ax, k in zip(axes.flat, keys):
        M = matrices[k].mean(0)
        im = ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax)
        ax.set_title(short_label(k[0]), fontsize=8, color=INK, loc="left")
        ax.set_xticks(range(M.shape[1]), [str(j + 1) for j in range(M.shape[1])])
        ax.set_yticks(range(M.shape[0]), [str(i + 1) for i in range(M.shape[0])])
        ax.tick_params(length=0, labelsize=7)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    fig.supxlabel("After training task j")
    fig.supylabel("Evaluated on task i")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="Mean exact greedy return")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"return_matrices.{ext}", dpi=200)
    plt.close(fig)
    written.append("return_matrices")
    return written


SHARED_METHODS = ["finetune", "ewc", "si", "mas", "lwf", "er", "clear", "agem", "gem", "pc", "klppo", "pnc"]
TASK_SPECIFIC_METHODS = ["packnet", "pnn", "single_task"]
ORACLE_METHODS = ["multitask"]
REFERENCE_COLOR = "#898781"  # muted ink: references that are not comparable shared-policy learners
# Diverging blue <-> red with the palette's neutral grey midpoint (blue arm: sequential ramp; red arm: slot-8 red).
DIVERGING = ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f1a3a2", "#e34948", "#a8302f"]


def _per_seed(R: np.ndarray, joint: bool) -> dict:
    """R [seeds, K, K] -> final return per task, its mean, and Chaudhry forgetting per task i < K-1 and its mean."""
    K = R.shape[1]
    final = R[:, :, K - 1]
    if joint:
        forgetting = np.full((len(R), K - 1), np.nan)
    else:
        forgetting = np.stack([R[:, i, i:K - 1].max(1) - R[:, i, K - 1] for i in range(K - 1)], axis=1)
    return {"final": final, "acc": final.mean(1), "forgetting": forgetting, "forgetting_mean": forgetting.mean(1)}


def comparison_figures(out: Path, matrices: dict, policy: str) -> list[str]:
    """Baselines vs certified PPO-PGD: final average return and forgetting (summary), and per task (heatmaps)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    tag = "greedy" if policy == "greedy" else "tau1"
    ours_key = ("certified", "greedy") if policy == "greedy" else ("certified_tau1", "sampled")
    if ours_key not in matrices:
        return []
    stats = {"certified": _per_seed(matrices[ours_key], joint=False)}
    for m in SHARED_METHODS + TASK_SPECIFIC_METHODS + ORACLE_METHODS:
        if (m, policy) in matrices:
            stats[m] = _per_seed(matrices[(m, policy)], joint=m in ORACLE_METHODS)
    by_acc = lambda ms: sorted([m for m in ms if m in stats], key=lambda m: -stats[m]["acc"].mean())  # noqa: E731
    groups = [("Shared policy (comparable to ours)", by_acc(["certified"] + SHARED_METHODS)),
              ("Task-specific parameters (task id selects mask / column / net)", by_acc(TASK_SPECIFIC_METHODS)),
              ("Joint-training oracle (not sequential)", by_acc(ORACLE_METHODS))]
    rows: list[tuple[str, str | None]] = []  # (label, method or None for a group header)
    for header, ms in groups:
        if ms:
            rows.append((header, None))
            rows += [(short_label(m), m) for m in ms]
    y = np.arange(len(rows))[::-1]
    execution = "greedy execution" if policy == "greedy" else "sampled execution (τ = 1)"
    color = lambda m: OURS_COLOR if m == "certified" else (  # noqa: E731
        BASELINE_COLOR if m in SHARED_METHODS else REFERENCE_COLOR)
    written = []

    # A. Summary: final average return | average forgetting, one shared method order.
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.3 * len(rows) + 1.4), sharey=True, layout="constrained")
    panels = ((axes[0], "acc", "Final average return, tasks 1–5 (higher is better)"),
              (axes[1], "forgetting_mean", "Average forgetting, tasks 1–4 (lower is better)"))
    for ax, key, title in panels:
        for yy, (label, m) in zip(y, rows):
            if m is None:
                continue
            v = stats[m][key]
            mean, se = mean_se(v)
            if not np.isfinite(mean):
                ax.text(0.005, yy, "n/a (joint training)", va="center", fontsize=8, color=MUTED)
                continue
            ax.barh(yy, mean, xerr=se if np.isfinite(se) else 0, height=0.62, color=color(m), edgecolor="white",
                    linewidth=1.5, error_kw={"ecolor": MUTED, "lw": 1})
            if key == "forgetting_mean" and m in TASK_SPECIFIC_METHODS and np.allclose(v, 0.0):
                ax.text(0.01, yy, "0 (earlier parameters frozen)", va="center", fontsize=8, color=MUTED)
            if m == "certified":
                ax.axvline(mean, color=OURS_COLOR, lw=1, ls=(0, (3, 2)), zorder=0)
                ax.text(mean + (se if np.isfinite(se) else 0) + 0.01, yy, f"{mean:.3f}", va="center", fontsize=8,
                        color=INK, fontweight="bold")
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(title, loc="left", color=INK, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [label for label, _ in rows])
    for tick, (_, m) in zip(axes[0].get_yticklabels(), rows):
        if m is None:
            tick.set_fontweight("bold")
            tick.set_color(MUTED)
        elif m == "certified":
            tick.set_fontweight("bold")
    fig.suptitle(f"Continual baselines vs certified PPO-PGD on the 5-task slippery FrozenLake sequence — {execution}",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.supxlabel("Exact expected discounted return (γ = 0.98) on the true models; mean ± s.e. over 10 seeds. "
                  "Forgetting = max earlier return − final return (negative: improved). Dashed: ours.",
                  fontsize=8, color=MUTED)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"comparison_summary_{tag}.{ext}", dpi=200)
    plt.close(fig)
    written.append(f"comparison_summary_{tag}")

    # B. Per task: final return on each task | forgetting on each task (cell values printed: this is the table view).
    method_rows = [(label, m) for label, m in rows if m is not None]
    final = np.array([stats[m]["final"].mean(0) for _, m in method_rows])
    forg = np.array([stats[m]["forgetting"].mean(0) for _, m in method_rows])
    K = final.shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 0.32 * len(method_rows) + 1.6), layout="constrained",
                             gridspec_kw={"width_ratios": [K, K - 1]})
    seq = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL)
    lim = max(0.05, float(np.nanmax(np.abs(forg))))
    div = LinearSegmentedColormap.from_list("div_blue_red", DIVERGING)
    for ax, M, cmap, norm, title, cols in (
            (axes[0], final, seq, matplotlib.colors.Normalize(0, max(0.65, float(np.nanmax(final)))),
             "Final return on each task (after task 5)", K),
            (axes[1], forg, div, TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim),
             "Forgetting on each task (red: forgotten, blue: improved)", K - 1)):
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect="auto")
        for (r, c), v in np.ndenumerate(M):
            if not np.isfinite(v):
                ax.text(c, r, "–", ha="center", va="center", fontsize=7, color=MUTED)
                continue
            rgba = cmap(norm(v))
            light = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2] > 0.55
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7, color=INK if light else "white")
        ax.set_xticks(range(cols), [f"T{c + 1}" for c in range(cols)])
        ax.set_yticks(range(len(method_rows)), [label for label, _ in method_rows] if ax is axes[0] else [])
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        boundary = 0
        for header, ms in groups[:-1]:  # separators between groups
            boundary += len(ms)
            if ms and boundary < len(method_rows):
                ax.axhline(boundary - 0.5, color="white", lw=3)
        fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    for tick, (_, m) in zip(axes[0].get_yticklabels(), method_rows):
        if m == "certified":
            tick.set_fontweight("bold")
    fig.suptitle(f"Per-task final return and forgetting — {execution}; mean over 10 seeds. Rows grouped: shared policy "
                 "/ task-specific parameters / joint oracle", x=0.01, ha="left", fontsize=9, color=INK)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"comparison_per_task_{tag}.{ext}", dpi=200)
    plt.close(fig)
    written.append(f"comparison_per_task_{tag}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Continual baselines vs certified method: tables, CSVs, figures.")
    parser.add_argument("--sequence", default="slippery_5x5_sequence")
    parser.add_argument("--root", type=Path, default=runs_root())
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    lo, _, hi = args.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    root = args.root / args.sequence
    out = root / "baselines_report"
    out.mkdir(exist_ok=True)
    rows, matrices, extra = build_rows(root, seeds)
    write_csvs(out, rows, matrices)
    K = next(iter(matrices.values())).shape[1]
    hashes = sorted({r["source_hash"] for r in rows if r.get("source_hash")})
    lines = [f"# Continual-RL baselines on {args.sequence}", "",
             "Exact expected discounted returns (γ = 1 − 1/T = 0.98) on the true models (evaluation only), mean ± s.e. "
             f"over seeds {args.seeds}. No baseline carries a guarantee: violation rates are *empirical* shortfalls. "
             "Every observation includes the task id, so 'shared' methods are task-conditioned through the input; "
             "'task-specific' methods additionally use it to select parameters (mask, column or network).", "",
             f"Baseline code source hashes in these runs: {', '.join(h[:12] for h in hashes) or '–'}.", ""]
    for policy, name in (("greedy", "greedy execution"), ("sampled", "sampled execution (τ = 1)")):
        lines += [f"## Summary, {name}", ""] + summary_table(rows, policy) + [""]
        lines += [f"### Final policy per task, {name}", ""] + final_row_table(rows, policy, K) + [""]
    lines += ["## Cost and storage", ""] + cost_table(rows) + [""]
    tuning = tuning_table(root)
    if tuning:
        lines += ["## Hyperparameter search (tuning seeds)", "",
                  "| Run | Settings | Seeds | ACC greedy | ACC τ=1 |", "|---|---|---|---|---|"]
        for t in tuning:
            lines.append(f"| {t['run']} | {json.dumps(t['settings'])} | {len(t['seeds'])} | {fmt(t['acc_greedy'])} | "
                         f"{fmt(t['acc_sampled'])} |")
        lines.append("")
        (out / "tuning.json").write_text(json.dumps(tuning, indent=1), encoding="utf-8")
    if not args.no_figures:
        written = figures(out, rows, matrices, root, seeds, extra["optimum"])
        for policy in ("greedy", "sampled"):
            written += comparison_figures(out, matrices, policy)
        lines += ["## Figures", ""] + [f"- `{w}.png` / `.pdf`" for w in written] + [""]
    (out / "baselines_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out / 'baselines_report.md'}")


if __name__ == "__main__":
    main()
