#!/usr/bin/env python3
"""AAAI column figures and tables for the PURL paper's additional (existing) results.

    python plot_additional_results_aaai.py [rho] [data] [boxes] [validity] [cost] [delta]   (default: all)

Writes to artifacts/paper_additional_results_20261121/ (figures .pdf/.png, tables .csv/.md/.tex):
- rho:      FrozenLake 5x5 retention-fraction sweep (shared critic, greedy, delta 0.01): AP and AF of the final policy
            with their certified bounds under an unknown MDP (the run's confidence sets) and the known MDP.
- data:     control suites: certified AP lower bound (unknown MDP) vs transitions per task, for the trained policy's
            data (tau = 1) and higher-temperature collection on Acrobot; known-MDP bound as reference.
- boxes:    FrozenLake 5x5 box-construction ablation (adaptive_lid; per-task critic): final return and bound.
- validity: how often the certificates hold and the confidence sets contain the true MDP (table only).
- cost:     certification time vs training time (FrozenLake from result.json; control suites from
            control_certification_timing_20261121) (table only).
- delta:    FrozenLake 5x5 confidence level delta, post hoc on the shared-critic run (figure + table).
Scaled returns as in the paper: (J - b) / (u - b), b the worst and u the optimal return; bounds clipped at 0 per seed.
Style: AAAI column width (3.3125 in), STIX, 7/6 pt, TrueType fonts; achieved = PURL blue, unknown-MDP bound = black,
known-MDP bound = light blue (as in certified_guarantees_bars).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from purl.plots import continual_figure_data as D  # noqa: E402
from purl.plots import plot_certified_guarantees_aaai as G  # noqa: E402

OUT = D.ARTIFACTS / "paper_additional_results_20261121"
CB = D.OUT / "confidence_bounds"
FL = D.FROZENLAKE
OURS, UNKNOWN, KNOWN, GREY = D.METHOD_COLORS["ours"], D.INK, G.KNOWN, "#898781"
TAU_RAMP = {1: "#86b6ef", 4: "#5598e7", 16: "#256abf", 64: "#104281"}  # validated ordinal blue ramp
STYLE = {"title": 7, "label": 7, "tick": 6, "legend": 6.5, "note": 6}
se = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")


def setup_axes(ax, ylabel=None):
    ax.yaxis.grid(True, color=D.GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=STYLE["tick"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=STYLE["label"])


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def write_table(name: str, header: list[str], rows: list[list], caption: str) -> None:
    """Markdown and LaTeX (booktabs) versions of one table, plus a CSV."""
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{name}.csv").open("w", newline="") as handle:
        csv.writer(handle).writerows([header, *rows])
    md = [f"| {' | '.join(header)} |", "|" + "---|" * len(header)] + [f"| {' | '.join(map(str, r))} |" for r in rows]
    (OUT / f"{name}.md").write_text(caption + "\n\n" + "\n".join(md) + "\n")
    tex = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{tab:{name}}}",
           "\\begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}", "\\toprule",
           " & ".join(header) + " \\\\", "\\midrule"]
    tex += [" & ".join(str(c).replace("±", "$\\pm$").replace("%", "\\%") for c in r) + " \\\\" for r in rows]
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT / f"{name}.tex").write_text("\n".join(tex) + "\n")


def fmt(m, s=None, d=3):
    return f"{m:.{d}f}" if s is None or not np.isfinite(s) else f"{m:.{d}f} ± {s:.{d}f}"


# ----------------------------------------------------------------------------------------------------------------
# rho: retention fraction sweep (FrozenLake 5x5, shared critic)
RHO_RUNS = [(0.25, "certified_sharedcritic_rho0.25"), (0.5, "certified_sharedcritic_rho0.5"),
            (0.75, "certified_sharedcritic_rho0.75"), (0.9, "certified_sharedcritic_rho0.9"),
            (1.0, "certified_sharedcritic")]


def fig_rho() -> None:
    res = {}
    for rho, run in RHO_RUNS:
        items = {it["label"]: it for it in G.summarise(G.frozenlake(run))}
        holds = [json.loads((FL / run / f"seed_{s}" / "result.json").read_text())["guarantee_holds"] for s in range(10)]
        res[rho] = (items, sum(bool(h) for h in holds))
    rhos = [r for r, _ in RHO_RUNS]
    fig, axes = plt.subplots(1, 2, figsize=(D.COLUMN_WIDTH, 1.65), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.035, h_pad=0.03, wspace=0.06)
    for ax, key, title in zip(axes, ("AP", "AF"), ("Final average performance (AP)", "Average forgetting (AF)")):
        setup_axes(ax, "scaled value" if key == "AP" else None)
        ach = np.array([res[r][0][key]["value"] for r in rhos])
        ach_se = np.array([res[r][0][key]["se"] for r in rhos])
        ax.fill_between(rhos, ach - ach_se, ach + ach_se, color=OURS, alpha=0.15, lw=0, zorder=2)
        ax.plot(rhos, ach, color=OURS, lw=1.2, marker="o", ms=3, zorder=4)
        for k, colour, marker in (("unknown", UNKNOWN, "s"), ("known", KNOWN, "D")):
            ax.plot(rhos, [res[r][0][key][k] for r in rhos], color=colour, lw=1.0, marker=marker, ms=2.6, zorder=3)
        ax.set_xticks(rhos, ["0.25", "0.5", "0.75", "0.9", "1"])
        ax.set_xlabel(r"retention fraction $\rho$", fontsize=STYLE["label"])
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_title(title, fontsize=STYLE["title"])
    handles = [Line2D([], [], color=OURS, lw=1.2, marker="o", ms=3, label="Achieved"),
               Line2D([], [], color=UNKNOWN, lw=1.0, marker="s", ms=2.6, label="Bound, unknown MDP"),
               Line2D([], [], color=KNOWN, lw=1.0, marker="D", ms=2.6, label="Bound, known MDP")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, fontsize=STYLE["legend"], handlelength=1.6,
               columnspacing=1.0)
    save(fig, "rho_sweep")
    rows = []
    for r in rhos:
        it, holds = res[r]
        rows.append([f"{r:g}", fmt(it["AP"]["value"], it["AP"]["se"]), fmt(it["AIP"]["value"], it["AIP"]["se"]),
                     fmt(it["AF"]["value"], it["AF"]["se"]), fmt(it["AP"]["unknown"]), fmt(it["AP"]["known"]),
                     fmt(it["AF"]["unknown"]), f"{holds}/10"])
    write_table("rho_sweep", ["ρ", "AP", "AIP", "AF", "AP LB (unknown)", "AP LB (known)", "AF UB (unknown)",
                              "Guarantees hold"], rows,
                "FrozenLake 5x5, PURL (shared critic, greedy, δ = 0.01 per task) at retention fraction ρ. Achieved "
                "metrics: mean ± s.e. over 10 seeds; bounds: mean over seeds of the certified bounds (lower for AP, "
                "upper for AF).")


# ----------------------------------------------------------------------------------------------------------------
# data: unknown-MDP bound vs transitions per task (control suites)
LEVELS = (1_000_000, 4_000_000, 16_000_000, 64_000_000)
SUITES = (("mountaincar", "MountainCar", "o"), ("cartpole", "CartPole", "s"), ("acrobot", "Acrobot", "^"))


def ap_bounds(sequence: str, tau: float) -> tuple[dict, float]:
    """Mean over seeds of the scaled AP lower bound (gamma 1) per data size, and the known-MDP AP bound.
    1M/4M: whole-episode collection (full_episodes/); 16M/64M: the earlier collection (>= 244 steps per stream)."""
    b, u = np.array(D.control_anchors()[sequence]["baseline"]), np.array(D.control_anchors()[sequence]["optimum"])
    tag = "" if tau == 1 else f"_tau{tau:g}"
    out, known = {}, []
    for N in LEVELS:
        folder = (CB / "full_episodes" if N <= 4_000_000 else CB) / ("temperature" if tau != 1 else "")
        vals = []
        for path in sorted(folder.glob(f"{sequence}{tag}_seed*.csv")):
            rows = sorted((r for r in csv.DictReader(path.open()) if int(r["transitions"]) == N and r["gamma"] == "1.0"),
                          key=lambda r: int(r["task_index"]))
            if len(rows) != 3:
                continue
            L = np.array([float(r["bound_confidence"]) for r in rows])
            vals.append(np.maximum(0, (L - b) / (u - b)).mean())
            if tau == 1 and N == LEVELS[-1]:
                K = np.array([float(r["bound_known"]) for r in rows])
                known.append(np.maximum(0, (K - b) / (u - b)).mean())
        if vals:
            out[N] = (float(np.mean(vals)), se(vals), len(vals))
    return out, (float(np.mean(known)) if known else float("nan"))


def fig_data() -> None:
    x = np.array(LEVELS) / 1e6
    x_known = x[-1] * 4  # one more log-4 step: the known-MDP bound of the same regions
    fig, axes = plt.subplots(1, 2, figsize=(D.COLUMN_WIDTH, 1.75), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.035, h_pad=0.03, wspace=0.06)
    rows, known_ap = [], {}
    ax = axes[0]
    setup_axes(ax, "certified AP lower bound")
    for seq, title, marker in SUITES:
        vals, known = ap_bounds(seq, 1)
        known_ap[seq] = known
        ax.plot(x, [vals[N][0] for N in LEVELS], color=UNKNOWN, lw=1.0, marker=marker, ms=3, zorder=3, label=title)
        ax.plot([x_known], [known], color=KNOWN, marker=marker, ms=3.4, lw=0, zorder=3)
        rows.append([title, "1", *[fmt(vals[N][0], vals[N][1]) for N in LEVELS], fmt(known)])
    ax.set_title(r"Trained policy's data ($\tau=1$)", fontsize=STYLE["title"])
    ax.legend(fontsize=STYLE["note"], loc="upper left", handlelength=1.6, borderaxespad=0.3, labelspacing=0.25)
    ax = axes[1]
    setup_axes(ax)
    for tau, colour in TAU_RAMP.items():
        vals, _ = ap_bounds("acrobot", tau)
        ax.plot(x, [vals[N][0] for N in LEVELS], color=colour, lw=1.1, marker="^", ms=3, zorder=3, label=rf"$\tau={tau}$")
        if tau != 1:
            rows.append(["Acrobot", f"{tau}", *[fmt(vals[N][0], vals[N][1]) for N in LEVELS], fmt(known_ap["acrobot"])])
    ax.plot([x_known], [known_ap["acrobot"]], color=KNOWN, marker="^", ms=3.4, lw=0, zorder=3)
    ax.set_title(r"Acrobot: collection temperature $\tau$", fontsize=STYLE["title"])
    ax.legend(fontsize=STYLE["note"], loc="upper left", ncol=2, handlelength=1.4, borderaxespad=0.3, labelspacing=0.25,
              columnspacing=0.8)
    for ax in axes:
        ax.set_xscale("log", base=4)
        ax.set_xticks([*x, x_known], ["1M", "4M", "16M", "64M", "known\nMDP"])
        ax.minorticks_off()
        ax.set_xlim(0.7, x_known * 1.45)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    fig.supxlabel("transitions per task (unknown MDP)", fontsize=STYLE["label"])
    axes[1].tick_params(labelleft=False)
    save(fig, "data_bounds")
    write_table("data_bounds", ["Sequence", "τ", "1M", "4M", "16M", "64M", "Known MDP"], rows,
                "Certified AP lower bound of PURL's final regions under an unknown MDP (scaled, undiscounted, δ = 0.01 "
                "per task, joint 0.97) vs transitions per task, mean ± s.e. over 10 seeds, and the same regions' bound on "
                "the known MDP. The regions were certified on the known MDP during training and are re-certified post "
                "hoc. τ is the softmax temperature of the data-collecting policy. 1M/4M: whole-episode collection; "
                "16M/64M: earlier collection.")


# ----------------------------------------------------------------------------------------------------------------
# boxes: box-construction ablation (adaptive_lid, per-task critic)
BOX_CONFIGS = [("maxlid", "Max-volume box (PURL)"), ("soft_si_l1", "SI-weighted volume, λ=1"),
               ("soft_si_l10", "SI-weighted volume, λ=10"), ("soft_fisher_l1", "Fisher-weighted volume, λ=1"),
               ("soft_fisher_l10", "Fisher-weighted volume, λ=10"), ("hard_si_f0.05", "Freeze 5% by SI"),
               ("hard_si_f0.2", "Freeze 20% by SI"), ("hard_si_f0.5", "Freeze 50% by SI"),
               ("hard_fisher_f0.05", "Freeze 5% by Fisher"), ("hard_fisher_f0.2", "Freeze 20% by Fisher"),
               ("hard_fisher_f0.5", "Freeze 50% by Fisher"), ("multi_closest", "Multi-start, closest box"),
               ("multi_best_objective", "Multi-start, best objective")]


def fig_boxes() -> None:
    path = FL / "adaptive_lid" / "report" / "summary.csv"
    table = {r["config"]: r for r in csv.DictReader(path.open())}
    confs = [(c, lab) for c, lab in BOX_CONFIGS if c in table]
    fig, ax = plt.subplots(figsize=(D.COLUMN_WIDTH, 2.35), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.035, h_pad=0.03)
    ax.xaxis.grid(True, color=D.GRID, lw=0.4, zorder=0)
    ax.set_axisbelow(True)
    y = np.arange(len(confs))[::-1]
    for yi, (c, _) in zip(y, confs):
        r = table[c]
        m, s, bd = float(r["final_mean"]), float(r["final_mean_se"]), float(r["bound_mean"])
        ax.errorbar(m, yi, xerr=s, color=OURS, marker="o", ms=3.2, lw=0.8, capsize=0, zorder=3)
        ax.plot([bd, bd], [yi - 0.28, yi + 0.28], color=UNKNOWN, lw=1.3, zorder=4)
    ref = float(table["maxlid"]["final_mean"])
    ax.axvline(ref, color=GREY, lw=0.6, zorder=1)
    ax.set_yticks(y, [lab for _, lab in confs], fontsize=STYLE["tick"])
    ax.tick_params(axis="x", labelsize=STYLE["tick"])
    ax.set_xlabel("mean final return over the 5 tasks (discounted)", fontsize=STYLE["label"])
    ax.set_xlim(0.1, 0.55)
    handles = [Line2D([], [], color=OURS, marker="o", ms=3.2, lw=0.8, label="Achieved (± s.e.)"),
               Line2D([], [], color=UNKNOWN, lw=1.3, label="Certified bound, unknown MDP")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, fontsize=STYLE["legend"], handlelength=1.4)
    save(fig, "box_construction")
    rows = [[lab, fmt(float(table[c]["final_mean"]), float(table[c]["final_mean_se"])),
             fmt(float(table[c]["bound_mean"]), float(table[c]["bound_mean_se"])),
             fmt(float(table[c]["forgetting"])), table[c]["guarantee_holds"]] for c, lab in confs]
    write_table("box_construction", ["Box construction", "Final return", "Certified bound", "Forgetting",
                                     "Guarantees hold"], rows,
                "FrozenLake 5x5, PURL with per-task critics: box-construction variants (mean over the 5 tasks of the "
                "final policy's discounted return and of the certified lower bound; mean ± s.e. over 10 seeds).")


# ----------------------------------------------------------------------------------------------------------------
# validity: do the certificates hold?
def table_validity() -> None:
    rows = []
    for run, label in (("certified_sharedcritic", "FrozenLake 5x5 (paper run)"),
                       *[(r, f"FrozenLake 5x5, ρ={rho:g}") for rho, r in RHO_RUNS[:-1]]):
        holds = contains = cells = 0
        for s in range(10):
            res = json.loads((FL / run / f"seed_{s}" / "result.json").read_text())
            holds += bool(res["guarantee_holds"])
            for t in res["tasks"]:
                cells += 1
                contains += bool(t.get("contains_true_mdp"))
        rows.append([label, "unknown (training data)", f"{holds}/10", f"{contains}/{cells}"])
    for seq, title, _ in SUITES:
        run_dir = D.RUNS[seq]["ours"]
        checks = ok = 0
        for s in range(10):
            for stage in json.loads((run_dir / f"seed_{s}" / "certificates.json").read_text()):
                for e in stage.get("earlier_tasks", []):
                    checks += 1
                    ok += bool(e["holds"])
        rows.append([title, "known", f"{ok}/{checks} (task, stage) pairs", "n/a"])
    write_table("validity", ["Run", "Certified on", "Guarantees hold", "Confidence set contains true MDP"], rows,
                "Empirical check of PURL's certificates against the true MDPs (exact evaluation).")


# ----------------------------------------------------------------------------------------------------------------
# cost: certification vs training time
def table_cost() -> None:
    rows = []
    train, box, total = [], [], []
    for s in range(10):
        res = json.loads((FL / "certified_sharedcritic" / f"seed_{s}" / "result.json").read_text())
        for t in res["tasks"]:
            train.append(t["ppo_seconds"])
            if "certificate" in t:  # a task left uncertified (nothing to retain) has no box search
                box.append(t["certificate"].get("box_search_seconds", 0.0))
        total.append(res["seconds"])
    cert_per_task = (np.mean(total) - np.sum(train) / 10) / 5
    rows.append(["FrozenLake 5x5", fmt(np.mean(train), se(train), 0), "—", fmt(np.mean(box), se(box), 1),
                 f"{cert_per_task:.1f} (original run)", f"{100 * cert_per_task / np.mean(train):.1f}%"])
    timing = D.ARTIFACTS / "control_certification_timing_20261121"
    for seq, title, _ in SUITES:
        sel = []
        for path in sorted(timing.glob(f"{seq}_seed*.csv")):
            sel += list(csv.DictReader(path.open()))
        if not sel:
            rows.append([title, "(pending)", "", "", "", ""])
            continue
        cert = np.array([float(r["certify_s"]) + float(r["region_s"]) for r in sel])
        bx = np.array([float(r["box_search_s"]) for r in sel])
        tr = np.array([float(r["train_s"]) for r in sel])
        rec = np.array([float(r["recorded_box_search_s"]) for r in sel])
        rows.append([title, fmt(tr.mean(), se(tr), 0), fmt(bx.mean(), se(bx), 1), fmt(rec.mean(), se(rec), 1),
                     fmt(cert.mean(), se(cert), 1), f"{100 * (cert / tr).mean():.1f}%"])
    write_table("compute_cost", ["Sequence", "Training per task (s)", "Box search, re-run (s)",
                                 "Box search, original run (s)", "Certification total, re-run (s)",
                                 "Certification / training"], rows,
                "Wall time per certified task on one CPU core (mean ± s.e. over seeds and tasks). FrozenLake: from the "
                "run logs; certification total = run time minus PPO time, per task. Control suites: certification "
                "re-run from the saved actors and regions on one pinned core while the machine was fully loaded (2-2.6x slower "
                "than the same box searches in the original runs, also shown), so the certification share is an upper "
                "estimate; training time from the original runs.")


# ----------------------------------------------------------------------------------------------------------------
# delta: confidence level (FrozenLake 5x5, shared critic, post hoc)
def fig_delta() -> None:
    path = FL / "confidence_level_sweep" / "certified_sharedcritic.csv"
    rows = list(csv.DictReader(path.open()))
    u = np.array(next(iter({tuple(r.metadata["optimal_returns"])
                            for r in G.loaders.load_frozenlake_runs(FL / "crl_finetune")})))
    deltas = sorted({float(r["delta"]) for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    cert, true = {}, []
    for d in deltas:
        per_seed = []
        for s_ in seeds:
            sel = sorted((r for r in rows if float(r["delta"]) == d and int(r["seed"]) == s_), key=lambda r: int(r["task"]))
            per_seed.append(np.mean([float(r["certified"]) / u[int(r["task"]) - 1] for r in sel]))
            if d == deltas[0]:
                true.append(np.mean([float(r["true_return"]) / u[int(r["task"]) - 1] for r in sel]))
        cert[d] = (float(np.mean(per_seed)), se(per_seed))
    fig, ax = plt.subplots(figsize=(D.COLUMN_WIDTH, 1.55), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.035, h_pad=0.03)
    setup_axes(ax, "scaled return")
    m = np.array([cert[d][0] for d in deltas]); s = np.array([cert[d][1] for d in deltas])
    ax.fill_between(deltas, m - s, m + s, color=UNKNOWN, alpha=0.12, lw=0, zorder=2)
    ax.plot(deltas, m, color=UNKNOWN, lw=1.0, marker="s", ms=2.6, zorder=3, label="Certified (unknown MDP)")
    ax.axhline(np.mean(true), color=OURS, lw=1.2, zorder=2, label="Achieved (own stage)")
    ax.axvline(0.01, color=GREY, lw=0.6, zorder=1)
    ax.text(0.01 * 1.3, 0.40, r"$\delta=0.01$ (paper)", fontsize=STYLE["note"], color=D.MUTED, va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel(r"failure probability per task $\delta$ (joint confidence $1-5\delta$)", fontsize=STYLE["label"])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.legend(fontsize=STYLE["note"], loc="lower left", ncol=1, handlelength=1.5, borderaxespad=0.3, labelspacing=0.3)
    save(fig, "delta_sweep")
    table = [[f"{d:g}", f"{max(0.0, 1 - 5 * d):.6g}", fmt(*cert[d])] for d in deltas]
    table.append(["(achieved)", "", fmt(float(np.mean(true)), se(true))])
    write_table("delta_sweep", ["δ per task", "Joint confidence", "Certified own-stage value"], table,
                "FrozenLake 5x5, PURL (shared critic): each task's certified region re-certified post hoc at failure "
                "probability δ per task (same training data; the run uses δ = 0.01). Scaled, mean over the 5 tasks, "
                "mean ± s.e. over 10 seeds.")


def table_fl_data() -> None:
    """FrozenLake 5x5 (per-task critic, CLEAR-level targets): bound vs data. Extra rollouts of each trained policy are
    added to the training transitions before certification (certified_cleartargets[_extraNM])."""
    rows = []
    for n, run in ((1, "certified_cleartargets"), (4, "certified_cleartargets_extra3M"),
                   (16, "certified_cleartargets_extra15M"), (64, "certified_cleartargets_extra63M")):
        it = {i["label"]: i for i in G.summarise(G.frozenlake(run))}
        rows.append([f"{n}M", fmt(it["AP"]["value"], it["AP"]["se"]), fmt(it["AP"]["unknown"]), fmt(it["AP"]["known"]),
                     fmt(it["AP"]["value"] - it["AP"]["unknown"])])
    write_table("fl_data", ["Transitions per task", "AP", "AP LB (unknown)", "AP LB (known)", "Gap to achieved"], rows,
                "FrozenLake 5x5, PURL with per-task critics and CLEAR-level targets: AP of the final policy and its "
                "certified lower bounds as the data behind each task's confidence set grows (training transitions plus "
                "fresh rollouts of the trained policy). Mean over 10 seeds (AP: ± s.e.).")


def table_coverage() -> None:
    """Four-rooms start-coverage sweep (figure: four_rooms_coverage, reused from the FrozenLake artifacts)."""
    src = FL.parent / "four_rooms_cover_summary.csv"
    data = list(csv.DictReader(src.open()))
    rows = []
    for p_ in sorted({float(r["p"]) for r in data}):
        sel = [r for r in data if float(r["p"]) == p_]
        lwf = max((r for r in sel if r["method"].startswith("LwF")), key=lambda r: float(r["AP_mean"]))
        for r in [next(r for r in sel if r["method"].startswith("PURL")), lwf,
                  next(r for r in sel if r["method"] == "CLEAR"), next(r for r in sel if r["method"] == "Fine-tuning")]:
            rows.append([f"{p_:g}", r["method"], fmt(float(r["AP_mean"]), float(r["AP_se"])),
                         fmt(float(r["AIP_mean"]), float(r["AIP_se"])), fmt(float(r["AF_mean"]), float(r["AF_se"]))])
    write_table("four_rooms_coverage", ["p", "Method", "AP", "AIP", "AF"], rows,
                "Four-rooms FrozenLake (domain-incremental, no task id) with a fraction p of each task's training "
                "episodes started in the other rooms; LwF at its best λ per p. Normalised, mean ± s.e. over 10 seeds.")


def table_limits() -> None:
    """Harder sequences (existing runs; values copied from their summaries): FrozenLake 8x8
    (slippery_8x8_sequence/methods_summary.md, greedy, discounted return, per-task critic) and the Colosseum sequences
    (colosseum/artifacts/runs/<sequence>/summary_all_methods.md, final mean return / optimum)."""
    rows = [
        ["FrozenLake 8x8 (5 tasks)", "PURL", "0.297 ± 0.020 (return)", "-0.003 ± 0.002", "bound 0.182; holds 10/10"],
        ["FrozenLake 8x8 (5 tasks)", "Fine-tuning (PPO)", "0.135 ± 0.001 (return)", "0.591 ± 0.011", ""],
        ["FrozenLake 8x8 (5 tasks)", "EWC (best λ = 500)", "0.135 ± 0.014 (return)", "0.491 ± 0.027", ""],
        ["MiniGridRooms (5 tasks)", "PURL", "0.369 ± 0.008", "0.000", "2.0/5 tasks learned; holds 10/10"],
        ["MiniGridRooms (5 tasks)", "Fine-tuning (PPO)", "0.197 ± 0.003", "29.4 (return)", "5.0/5 learned"],
        ["MiniGridRooms (5 tasks)", "LwF", "0.473 ± 0.039", "17.5 (return)", "4.9/5 learned"],
        ["MiniGridRooms (5 tasks)", "CLEAR", "0.866 ± 0.020", "3.27 (return)", "4.7/5 learned"],
        ["MiniGridRooms (5 tasks)", "PNN", "0.981 ± 0.004", "0.000", "5.0/5 learned"],
        ["Taxi (5 tasks)", "PURL", "0.501 ± 0.013", "0.000", "1.5/5 tasks learned; holds 10/10"],
        ["Taxi (5 tasks)", "Fine-tuning (PPO)", "0.474 ± 0.014", "2.61 (return)", "5.0/5 learned"],
        ["Taxi (5 tasks)", "LwF", "0.620 ± 0.011", "1.47 (return)", "5.0/5 learned"],
        ["Taxi (5 tasks)", "CLEAR", "0.710 ± 0.016", "1.37 (return)", "5.0/5 learned"],
        ["Taxi (5 tasks)", "PNN", "0.886 ± 0.008", "0.000", "5.0/5 learned"],
    ]
    write_table("harder_sequences", ["Sequence", "Method", "Final performance", "Forgetting", "Notes"], rows,
                "Harder sequences (existing runs, 10 seeds, mean ± s.e.). FrozenLake 8x8: mean final discounted return "
                "(γ 0.99) and forgetting in return units. Colosseum: final mean return as a fraction of the optimum; "
                "forgetting (AF) in undiscounted return units.")


ICN_GREY = "#8a8985"
ICN_RUNS = {"mountaincar": D.ARTIFACTS / "voloshin_mountaincar_continual_sac/sac_certified_rho0.9_icn_taskid_1m_20261121",
            "cartpole": D.ARTIFACTS / "discrete_continual_sac/cartpole_certified0.9_icn_te0.5_1m_20261121",
            "acrobot": D.ARTIFACTS / "discrete_continual_ppo/acrobot_ppo_certified_icn_1m_20261121"}


def frozen_fraction(lower, upper) -> float:
    """Share of the actor's parameters with zero width in a region (frozen for all later training)."""
    import torch
    w = torch.cat([(u - l).flatten().double() for l, u in zip(lower, upper)])
    return float((w == 0).sum()) / w.numel()


def control_known(run_dir: Path, sequence: str) -> dict:
    """Scaled achieved metrics and known-MDP bounds of a control-suite certified run, from its own certificates:
    task i < K-1 is bounded by the final region's certified value, the last task by the final policy's exact return
    (point certificate on the known MDP)."""
    b, u = np.array(D.control_anchors()[sequence]["baseline"]), np.array(D.control_anchors()[sequence]["optimum"])
    # seeds without a done marker did not finish (e.g. a SAC run that diverged to NaN): reported, not averaged
    done = {int(d.name.split("_")[1]) for d in run_dir.glob("seed_*") if (d / "done").exists()}
    runs = [r for r in G.loaders.load_discrete_control_runs(run_dir, policy="greedy", seeds=sorted(done))]
    ap, aip, af, lb, plast, widths = [], [], [], [], [], []
    for r in runs:
        R = (np.asarray(r.returns, float) - b) / (u - b)
        K = len(R)
        stages = json.loads((run_dir / f"seed_{r.seed}" / "certificates.json").read_text())
        final = [s_ for s_ in stages if s_.get("region_certificates")][-1]
        L = np.array([R[K - 1, K - 1]] * K)
        for c in final["region_certificates"]:
            i = list(D.control_anchors()[sequence]["tasks"]).index(c["task"])
            L[i] = (c["certified"] - b[i]) / (u[i] - b[i])
        L = np.maximum(L, 0)
        ap.append(R[K - 1].mean()); aip.append(G.aip(R)); af.append(G.average_forgetting(R)); lb.append(L.mean())
        plast.append(np.mean(np.diag(R)))
        import torch
        last = D.control_anchors()[sequence]["tasks"][K - 2]
        region = torch.load(run_dir / f"seed_{r.seed}" / f"region_after_{last}.pt")
        widths.append(frozen_fraction(region["lower"], region["upper"]))
    return {"AP": (np.mean(ap), se(ap)), "AIP": (np.mean(aip), se(aip)), "AF": (np.mean(af), se(af)),
            "AP_LB_known": float(np.mean(lb)), "AP_LB_unknown": float("nan"), "plasticity": (np.mean(plast), se(plast)),
            "frozen": (float(np.mean(widths)), se(widths)), "n": len(runs)}


def frozenlake_summary(run: str, policy: str = "greedy") -> dict:
    seeds = G.frozenlake(run, policy)
    it = {i["label"]: i for i in G.summarise(seeds)}
    plast = [np.mean(np.diag(R)) for R, _, _ in seeds]
    widths, holds = [], 0
    for s_ in range(10):
        res = json.loads((FL / run / f"seed_{s_}" / "result.json").read_text())
        holds += bool(res["guarantee_holds"])
        import torch
        lower, upper = torch.load(FL / run / f"seed_{s_}" / f"task{len(res['tasks'])}" / "region.pt",
                                  weights_only=False)["box"]
        widths.append(frozen_fraction(lower, upper))
    return {"AP": (it["AP"]["value"], it["AP"]["se"]), "AIP": (it["AIP"]["value"], it["AIP"]["se"]),
            "AF": (it["AF"]["value"], it["AF"]["se"]), "AP_LB_unknown": it["AP"]["unknown"],
            "AP_LB_known": it["AP"]["known"], "AIP_LB_unknown": it["AIP"]["unknown"], "AIP_LB_known": it["AIP"]["known"],
            "plasticity": (float(np.mean(plast)), se(plast)), "holds": holds,
            "frozen": (float(np.mean(widths)), se(widths)), "n": len(seeds)}


def bars_with_bounds(ax, xs, vals, ses, colour, lows_unknown, lows_known, hatch=None):
    ring = [pe.Stroke(linewidth=1.8, foreground="white"), pe.Normal()]
    for x, v, s_, lu, lk in zip(xs, vals, ses, lows_unknown, lows_known):
        ax.bar(x, v, width=0.36, color=colour, hatch=hatch, edgecolor="white" if hatch else None, lw=0, zorder=2)
        ax.errorbar(x, v, yerr=s_, color=D.MUTED, lw=0.5, capsize=0, zorder=3)
        for val, c, z in ((lk, KNOWN, 4), (lu, UNKNOWN, 5)):
            if np.isfinite(val):
                ax.plot([x - 0.23, x + 0.23], [val, val], color=c, lw=1.1, solid_capstyle="butt", path_effects=ring,
                        zorder=z, clip_on=False)


def fig_icn() -> None:
    seqs = [("frozenlake", "FrozenLake"), ("mountaincar", "MountainCar"), ("cartpole", "CartPole"), ("acrobot", "Acrobot")]
    res = {}
    for seq, _ in seqs:
        if seq == "frozenlake":
            res[seq] = (frozenlake_summary("certified_sharedcritic"), frozenlake_summary("certified_sharedcritic_icn"))
        else:
            res[seq] = (control_known(D.RUNS[seq]["ours"], seq), control_known(ICN_RUNS[seq], seq))
    fig, axes = plt.subplots(1, 2, figsize=(D.COLUMN_WIDTH, 1.85), layout="constrained",
                             gridspec_kw={"width_ratios": [1.4, 1]})
    fig.get_layout_engine().set(w_pad=0.035, h_pad=0.03, wspace=0.06)
    x = np.arange(len(seqs))
    ax = axes[0]
    setup_axes(ax, "final average performance (AP)")
    for off, k, colour, hatch in ((-0.2, 0, OURS, None), (0.2, 1, ICN_GREY, "////")):
        bars_with_bounds(ax, x + off, [res[s][k]["AP"][0] for s, _ in seqs], [res[s][k]["AP"][1] for s, _ in seqs], colour,
                         [res[s][k]["AP_LB_unknown"] for s, _ in seqs], [res[s][k]["AP_LB_known"] for s, _ in seqs], hatch)
    two_line = ["Frozen\nLake", "Mountain\nCar", "Cart\nPole", "Acrobot"]
    ax.set_xticks(x, two_line, fontsize=STYLE["tick"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax = axes[1]
    setup_axes(ax, "frozen parameters, final region (%)")
    for off, k, colour, hatch in ((-0.2, 0, OURS, None), (0.2, 1, ICN_GREY, "////")):
        vals = [100 * res[s][k]["frozen"][0] for s, _ in seqs]
        ax.bar(x + off, vals, width=0.36, color=colour, hatch=hatch, edgecolor="white" if hatch else None, lw=0,
               zorder=2)
        ax.errorbar(x + off, vals, yerr=[100 * res[s][k]["frozen"][1] for s, _ in seqs], color=D.MUTED, lw=0.5,
                    capsize=0, ls="none", zorder=3)
        if k == 0:  # PURL's boxes freeze (almost) nothing: label the invisible bars
            for xi, v in zip(x + off, vals):
                ax.text(xi, v + 2, "<1" if v < 1 else f"{v:.0f}", ha="center", va="bottom", fontsize=STYLE["note"] - 1,
                        color=D.MUTED)
    ax.set_ylim(0, 100)
    ax.set_xticks(x, ["FL", "MC", "CP", "Acro."], fontsize=STYLE["tick"])
    ax.tick_params(axis="x", length=0)
    from matplotlib.patches import Patch
    handles = [Patch(color=OURS, label="PURL (max-volume box)"),
               Patch(facecolor=ICN_GREY, hatch="////", edgecolor="white", label="PURL + InterContiNet box"),
               Line2D([], [], color=UNKNOWN, lw=1.1, label="AP bound, unknown MDP"),
               Line2D([], [], color=KNOWN, lw=1.1, label="AP bound, known MDP")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, fontsize=STYLE["legend"], handlelength=1.4,
               columnspacing=1.0)
    save(fig, "icn_comparison")
    rows = []
    for seq, title in seqs:
        for k, name in ((0, "PURL (max-volume box)"), (1, "PURL + InterContiNet box")):
            r = res[seq][k]
            rows.append([title, name, f"{r['n']}", fmt(*r["AP"]), fmt(*r["AF"]), fmt(*r["plasticity"]),
                         fmt(r["AP_LB_unknown"]) if np.isfinite(r["AP_LB_unknown"]) else "n/a", fmt(r["AP_LB_known"]),
                         f"{100 * r['frozen'][0]:.1f}%"])
    write_table("icn_comparison", ["Sequence", "Box growth", "Seeds", "AP", "AF", "Plasticity", "AP LB (unknown)",
                                   "AP LB (known)", "Frozen parameters"], rows,
                "PURL with its max-volume box search vs InterContiNet's radii search (Wolczyk et al. 2022) as the box-"
                "growth step, same certificate and targets. Mean ± s.e. over 10 seeds; plasticity = mean return on each "
                "task right after training on it; frozen parameters = share of actor parameters with zero width in the final "
                "region (fixed for all later training). MountainCar + InterContiNet: 9 seeds (in seed 1 SAC diverged to NaN on the "
                "last task). "
                "FrozenLake certifies on the unknown MDP (δ = 0.01 per task); the control suites on the known MDP.")


SOFTMAX_RUNS = [("Greedy, unknown MDP", "certified_sharedcritic", "greedy"),
                ("Greedy, known MDP", "certified_sharedcritic_exactmodel", "greedy"),
                ("Softmax τ=1, unknown MDP", "certified_sharedcritic_sampled_tau1", "sampled"),
                ("Softmax τ=1, known MDP", "certified_sharedcritic_sampled_tau1_exactmodel", "sampled")]


def fig_softmax() -> None:
    res = [(label, frozenlake_summary(run, policy), "unknown" in label) for label, run, policy in SOFTMAX_RUNS]
    fig, axes = plt.subplots(1, 2, figsize=(D.COLUMN_WIDTH, 1.9), layout="constrained", sharey=True)
    fig.get_layout_engine().set(w_pad=0.035, h_pad=0.03, wspace=0.05)
    x = np.arange(len(res))
    for ax, key in zip(axes, ("AP", "AIP")):
        setup_axes(ax, "scaled value" if key == "AP" else None)
        bars_with_bounds(ax, x, [r[key][0] for _, r, _ in res], [r[key][1] for _, r, _ in res], OURS,
                         [r[f"{key}_LB_unknown"] if unk else float("nan") for _, r, unk in res],
                         [r[f"{key}_LB_known"] for _, r, _ in res])
        ax.set_xticks(x, ["greedy\nunknown", "greedy\nknown", "softmax\nunknown", "softmax\nknown"],
                      fontsize=STYLE["tick"])
        ax.tick_params(axis="x", length=0)
        ax.set_title({"AP": "Final average performance", "AIP": "Average incremental performance"}[key],
                     fontsize=STYLE["title"])
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    from matplotlib.patches import Patch
    handles = [Patch(color=OURS, label="Achieved"), Line2D([], [], color=UNKNOWN, lw=1.1, label="Bound, unknown MDP"),
               Line2D([], [], color=KNOWN, lw=1.1, label="Bound, known MDP")]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, fontsize=STYLE["legend"], handlelength=1.4)
    save(fig, "softmax_certificates")
    rows = [[label, fmt(*r["AP"]), fmt(*r["AIP"]), fmt(*r["AF"]),
             fmt(r["AP_LB_unknown"]) if unk else "n/a", fmt(r["AP_LB_known"]), f"{r['holds']}/10", f"{100 * r['frozen'][0]:.1f}%"]
            for label, r, unk in res]
    write_table("softmax_certificates", ["Certified policy, MDP", "AP", "AIP", "AF", "AP LB (unknown)", "AP LB (known)",
                                         "Guarantees hold", "Frozen parameters"], rows,
                "FrozenLake 5x5, PURL with a shared critic: certifying the greedy policy (ρ = 1) or the softmax policy at "
                "τ = 1 (ρ = 0.9), against confidence sets from the training data (unknown MDP, δ = 0.01 per task) or the "
                "exact model (known MDP). Metrics of the certified policy, scaled; mean ± s.e. over 10 seeds.")


FIGURES = {"rho": fig_rho, "data": fig_data, "boxes": fig_boxes, "validity": table_validity, "cost": table_cost,
           "delta": fig_delta, "fl_data": table_fl_data, "coverage": table_coverage, "limits": table_limits, "icn": fig_icn, "softmax": fig_softmax}


def main() -> None:
    plt.rcParams.update(D.RC_PARAMS)
    for name in sys.argv[1:] or [k for k in FIGURES if k not in ("icn", "softmax")]:
        FIGURES[name]()
        print("done:", name)


if __name__ == "__main__":
    main()
