#!/usr/bin/env python3
"""Generate a short note: how the confidence-set lower bound on the Task-1 discounted return is computed.

Inputs (slippery_reverse_8x8 in the FrozenLake trajectory-retention pipeline, artifacts/runs/slippery_reverse_8x8):
pareto_models/confidence_bounds.csv (confidence_posthoc_bounds.py) and
task1_models/confidence_data_scaling_seed_3.json (confidence_data_scaling.py).

    python -m purl.plots.generate_confidence_set_certificate_pdf
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import math
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer  # noqa: E402

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from purl import paths
from purl.plots import pdf_helpers as H

RUNS = paths.FROZENLAKE / "runs/slippery_reverse_8x8"
DEFAULT_OUTPUT = paths.FROZENLAKE / "confidence_set_certificate.pdf"
TITLE = "Certified lower bound on the source return from a confidence set"


def on_page(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Sans", 7.5)
    canvas.setFillColor(colors.HexColor(H.MUTED))
    canvas.drawString(2.1 * cm, 1.2 * cm, "Confidence-set certificate, slippery FrozenLake 8x8")
    canvas.drawRightString(A4[0] - 2.1 * cm, 1.2 * cm, str(doc.page))
    canvas.restoreState()


def load():
    bounds = list(csv.DictReader(open(RUNS / "pareto_models/confidence_bounds.csv")))
    for r in bounds:
        for k in ("point_estimate_claim", "box_bound", "policy_bound", "true_source"):
            r[k] = float(r[k])
    scaling = json.loads((RUNS / "task1_models/confidence_data_scaling_seed_3.json").read_text())
    return bounds, scaling


def figure_scaling(scaling: dict, tmp: Path):
    fig, ax = plt.subplots(figsize=(4.6, 1.95))
    n = [p["transitions"] for p in scaling["fresh"]]
    lb = [p["greedy_lower_bound"] for p in scaling["fresh"]]
    ax.plot(n, lb, color=H.BLUE, marker="o", ms=4, lw=1.6, label="fresh on-policy data")
    log = scaling["training_log"]
    ax.plot([log["transitions"]], [log["greedy_lower_bound"]], marker="s", ms=5.5, color=H.ORANGE, ls="none",
            label="PPO training log (used in the runs)")
    ax.axhline(scaling["true_return"]["greedy"], color=H.INK2, lw=1, ls=(0, (4, 2)))
    ax.text(1.1e6, scaling["true_return"]["greedy"] + 0.012, "true return of the source policy", fontsize=7.5,
            color=H.INK2)
    ax.set_xscale("log")
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("transitions of Task-1 data", fontsize=8.5, color=H.INK)
    ax.set_ylabel("certified lower bound", fontsize=8.5, color=H.INK)
    H.style_axes(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    return H.svg_flowable(fig, tmp, "scaling", width=0.6 * H.TEXT_WIDTH, space=2)


def build(output: Path) -> None:
    plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral"})  # math in the body's serif
    output.parent.mkdir(parents=True, exist_ok=True)
    H.register_fonts()
    S = H.styles()
    bounds, scaling = load()
    tmp = Path(tempfile.mkdtemp())

    def P(text, style="body"):
        return Paragraph(H.bar(text), S[style])

    def eq(tex, name, size=11.0):
        return H.equation(tex, tmp, name, size=size)

    beta = math.log(2 * 66 ** 2 * 4 * 999_118 / (0.05 / 2))
    full = [r for r in bounds if r["model"] == "counts" and r["level"] == "full"]
    nb = np.array([r["box_bound"] for r in full])

    def level_row(level, label):
        r = [x for x in bounds if x["model"] == "counts" and x["level"] == level]
        b, p = np.array([x["box_bound"] for x in r]), np.array([x["policy_bound"] for x in r])
        return [label, f"{np.mean([x['point_estimate_claim'] for x in r]):.3f}",
                f"{b.mean():.3f} ({b.min():.3f}–{b.max():.3f})", f"{p.mean():.3f}",
                f"{np.mean([x['true_source'] for x in r]):.3f}"]

    story = [
        P(TITLE, "title"),
        P("How the sound guarantee in the model-based PSPO results is computed: a set of MDPs that contains the true "
          "Task-1 dynamics and reward with probability at least 1 − δ, and the worst-case value of the PSPO parameter "
          "box over that set.", "subtitle"),
        P("slippery_reverse_8x8 (classic 8×8 lake, slip 0.6), discounted return with γ = 1 − 1/T = 0.99, T = 100, "
          "δ = 0.05. Code: task_models.confidence_model, adapt_certified (backup, interval_min, greedy_certificate), "
          "confidence_posthoc_bounds.py.", "meta"),

        P("1. What is bounded", "h1"),
        P("Task 1 is a finite MDP with unknown transitions <i>P</i>(<i>s</i>′ | <i>s</i>, <i>a</i>) and rewards "
          "<i>r</i>(<i>s</i>, <i>a</i>, <i>s</i>′) ∈ [0, 1]. The target is the true discounted return of a policy:"),
        eq(r"$J(\pi) = \mathbb{E}_{P,\pi}\left[\sum_{t=0}^{T-1} \gamma^{t}\, r(s_t, a_t, s_{t+1})\right]$", "J"),
        P("PSPO adapts the actor inside a box Θ of parameters. Interval bounds through the network give, in each "
          "cell, the actions that can be greedy somewhere in Θ: action <i>a</i> is excluded only if another action "
          "beats it over the whole box,"),
        eq(r"$A_\Theta(s) = \{\, a : \max_{\theta \in \Theta}\,[f_\theta(s)_a - f_\theta(s)_b] \geq 0"
           r"\;\; \mathrm{for\ every}\ b \,\}$", "A"),
        P("The interval bounds over-approximate the maximum, so the computed set can only contain extra actions, "
          "which keeps the bound below sound."),
        P("The quantity reported is a number <i>B</i>(Θ) with <i>J</i>(π<sub>θ</sub>) ≥ <i>B</i>(Θ) for every θ ∈ Θ, "
          "holding with probability at least 1 − δ over the data."),

        P("2. The confidence set", "h1"),
        P("The data are the 1M transitions of the source PPO run (about 999k usable per seed). Counts "
          "<i>n</i>(<i>s</i>, <i>a</i>, <i>s</i>′) give the maximum-likelihood estimate, the centre of the set:"),
        eq(r"$\hat p(s' \mid s,a) = n(s,a,s')\,/\,n(s,a)$", "phat"),
        P("Each entry gets a Chernoff (binomial KL) interval, and each transition's mean reward a Hoeffding interval:"),
        H.labelled_equations([
            ("(1)", r"$[P_{\mathrm{lo}}, P_{\mathrm{hi}}](s,a,s') = \{\, q \in [0,1] : n(s,a)\,"
                    r"\mathrm{kl}(\hat p(s' \mid s,a) \Vert q) \leq \beta \,\}$"),
            ("(2)", r"$r_{\mathrm{lo}}(s,a,s') = \hat r(s,a,s') - \sqrt{\beta \,/\, (2\, n(s,a,s'))}$"),
            ("(3)", r"$\beta = \ln\left( 2\, n_S^{2}\, n_A\, N \,/\, (\delta/2) \right) \approx %.1f$" % beta),
        ], tmp, "set", S),
        P("Here kl(<i>p</i> ‖ <i>q</i>) is the Bernoulli KL divergence, <i>n</i><sub>S</sub> = 66 states (64 cells "
          "plus pooled hole and goal states), <i>n</i><sub>A</sub> = 4 actions and <i>N</i> ≈ 10<super>6</super> "
          "transitions. β is the radius that makes all "
          "intervals hold at once: a union bound over every entry, both tails and every count an entry could reach "
          "(PPO collected the data adaptively, so <i>n</i>(<i>s</i>, <i>a</i>) is random), with δ/2 for transitions "
          "and δ/2 for rewards. Untried pairs get [0, 1]; cells never visited are treated as terminal with value 0, a "
          "valid lower bound because rewards are non-negative."),
        H.box([P("Event <i>E</i>: the true <i>P</i> and <i>r</i> lie in every interval. "
                 "Pr(<i>E</i>) ≥ 1 − δ over the data. The model set for a pair is", "box"),
               eq(r"$\mathcal{P}(s,a) = \{\, p \in \Delta(S) : P_{\mathrm{lo}}(s,a,\cdot) \leq p \leq "
                  r"P_{\mathrm{hi}}(s,a,\cdot) \,\}$", "Pset", size=10.5)], S),

        P("3. The certificate: a robust backward recursion", "h1"),
        P("The adversary picks the worst allowed action and the worst MDP in the set at every step, with the lower "
          "rewards:"),
        H.labelled_equations([
            ("(4)", r"$L_T \equiv 0, \qquad L_t(s) = \min_{a \in A_\Theta(s)} \;\min_{p \in \mathcal{P}(s,a)}\;"
                    r"\sum_{s'} p(s')\,\left[ r_{\mathrm{lo}}(s,a,s') + \gamma\, L_{t+1}(s') \right]$"),
            ("(5)", r"$B(\Theta) = L_0(s_0)$"),
        ], tmp, "rec", S),
        P("The inner minimum is a linear programme over an interval box intersected with the simplex, solved exactly "
          "by water-filling: start from <i>P</i><sub>lo</sub>, then pour the remaining mass 1 − Σ <i>P</i><sub>lo</sub> "
          "into the next states in increasing order of <i>r</i><sub>lo</sub> + γ<i>L</i><sub>t+1</sub>, each up to "
          "<i>P</i><sub>hi</sub>. Terminal states have <i>L</i> = 0."),
        P("Why it is sound. On <i>E</i>, take any policy whose action in each state is in <i>A</i><sub>Θ</sub>(<i>s</i>) "
          "(every θ ∈ Θ gives one, even if θ changes between steps). By backward induction its true value satisfies "
          "<i>V</i><sub>t</sub> ≥ <i>L</i><sub>t</sub>: the true next-state distribution is a feasible <i>p</i>, "
          "the true reward is at least <i>r</i><sub>lo</sub>, <i>V</i><sub>t+1</sub> ≥ <i>L</i><sub>t+1</sub> "
          "by induction, and the policy's action is feasible for the outer minimum. Hence"),
        eq(r"$\Pr_{\mathrm{data}}\left[\, \forall \theta \in \Theta:\; J(\pi_\theta) \geq B(\Theta) \,\right] "
           r"\geq 1 - \delta.$", "thm"),
        P("<i>E</i> concerns only the data and the true MDP, not Θ. So the bound holds for every box at once, including "
          "boxes chosen with the same data: a box built with the counts or the neural model can be certified "
          "afterwards with the confidence set. Two versions are reported: the <b>box bound</b> (all policies PSPO "
          "may pass through while adapting) and the <b>final-policy bound</b> (<i>A</i><sub>Θ</sub>(<i>s</i>) "
          "replaced by the adapted policy's own action)."),

        P("4. Results", "h1"),
        P("PSPO boxes built with the counts model, 10 seeds (the neural model's boxes give bounds within ±0.01). "
          "The point-estimate claim is the guarantee the counts model asserts, with no probability attached."),
        H.table([["Guarantee x", "Point-estimate claim", "Box bound (range)", "Final-policy bound",
                  "True source return"],
                 level_row("0.1", "0.1"), level_row("0.3", "0.3"), level_row("0.5", "0.5"),
                 level_row("full", "no degradation")], S, [0.18, 0.19, 0.25, 0.19, 0.19]),
        Spacer(1, 6),
        P(f"The figure's black bar (no degradation) is the box bound, {nb.mean():.3f} on average "
          f"({nb.min():.3f}–{nb.max():.3f} across seeds), against a true source return of 0.535: sound, but about a "
          "quarter of the return actually kept."),
        P("Why so loose", "h2"),
        P("With β ≈ 28, an entry of probability <i>p</i> seen <i>n</i> times may deviate by about "
          "√(2<i>p</i>β/<i>n</i>), and a next state never seen may still receive up to about β/<i>n</i>, including "
          "the hole. At every step the adversary moves "
          "this freed mass to the worst next states, and the loss compounds over the 30 or more steps of an episode. "
          "The bound tightens as 1/<i>n</i> shrinks: more data, a smaller union bound, or structural knowledge such "
          "as the known support of each transition. Below, fresh on-policy data from the seed-3 source policy:"),
        figure_scaling(scaling, tmp),
        P("Lower bound on the source policy's own return (seed 3) against the amount of Task-1 data; the true return "
          "is 0.520. The training log gives 0.10 from 1M transitions; a bound of 0.5 needs about 100M.", "caption"),
        P("Regenerate: confidence_posthoc_bounds.py and confidence_data_scaling.py in the pipeline's artifacts/runs, "
          "then this file's generator (generate_confidence_set_certificate_pdf.py).", "small"),
    ]
    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=2.1 * cm, rightMargin=2.1 * cm, topMargin=1.9 * cm,
                            bottomMargin=1.9 * cm, title=TITLE, author="CertifiedContinualLearning",
                            subject="Confidence-set certificate for PSPO")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"wrote {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    build(parser.parse_args().output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
