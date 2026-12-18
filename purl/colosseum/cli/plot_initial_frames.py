"""Initial frames of every task of a Colosseum sequence: one panel per task, drawn from the Colosseum instance.

    python -m purl.colosseum.cli.plot_initial_frames --sequence taxi_sequence

MiniGridRooms: walls (dark), the start cells (blue; the first start state's heading as an arrow) and the goal (green).
Taxi: walls (dark), the four landmark cells (numbered: the indices the actor sees) and one start state (uniform over
passenger landmark, destination landmark and taxi cell): taxi, passenger P and destination D. Coordinates are
Colosseum's (x right, y up). Writes <runs>/<sequence>/initial_frames.{png,pdf}.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from purl import paths

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from purl.colosseum.core.tasks import build_mdp  # noqa: E402

WALL, FREE = "#3b3b3b", "white"
START, GOAL = "#9ecae1", "#41ab5d"
LANDMARKS = ["#e41a1c", "#377eb8", "#ff7f00", "#984ea3"]
ARROW = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}  # UP, RIGHT, DOWN, LEFT


def draw_grid(ax, width: int, height: int, admissible: set) -> None:
    for x in range(width):
        for y in range(height):
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=FREE if (x, y) in admissible else WALL,
                                   edgecolor="#bbbbbb", linewidth=0.4))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def rooms_panel(ax, mdp, title: str) -> None:
    rooms_per_row = int(round(np.sqrt(mdp._n_rooms)))
    width = rooms_per_row * mdp._room_size + rooms_per_row - 1
    admissible = {tuple(c) for c in mdp._admissible_coordinate}
    draw_grid(ax, width, width, admissible)
    for n in mdp.starting_nodes:
        ax.add_patch(Rectangle((n.X, n.Y), 1, 1, facecolor=START, edgecolor="#bbbbbb", linewidth=0.4))
    gx, gy = mdp.goal_position
    ax.add_patch(Rectangle((gx, gy), 1, 1, facecolor=GOAL, edgecolor="#bbbbbb", linewidth=0.4))
    ax.text(gx + 0.5, gy + 0.5, "G", ha="center", va="center", fontsize=9, fontweight="bold", color="white")
    n0 = mdp.starting_nodes[0]
    dx, dy = ARROW[int(n0.Dir)]
    ax.annotate("", xy=(n0.X + 0.5 + 0.35 * dx, n0.Y + 0.5 + 0.35 * dy), xytext=(n0.X + 0.5 - 0.3 * dx, n0.Y + 0.5 - 0.3 * dy),
                arrowprops={"arrowstyle": "-|>", "lw": 1.6, "color": "#08306b"})
    ax.set_title(title, fontsize=9)


def taxi_panel(ax, mdp, title: str) -> None:
    size = int(mdp._size)
    admissible = {tuple(c) for c in mdp._admissible_coordinate}
    draw_grid(ax, size, size, admissible)
    locations = [tuple(loc) for loc in mdp.locations]
    for k, (x, y) in enumerate(locations):
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor=LANDMARKS[k], alpha=0.45, edgecolor="#bbbbbb", linewidth=0.4))
        ax.text(x + 0.12, y + 0.85, str(k), ha="left", va="top", fontsize=7, color=LANDMARKS[k], fontweight="bold")
    n0 = mdp.starting_nodes[0]
    ax.text(n0.XPass + 0.5, n0.YPass + 0.42, "P", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(n0.XDest + 0.5, n0.YDest + 0.42, "D", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.plot(n0.X + 0.5, n0.Y + 0.5, marker="s", markersize=9, color="#ffd700", markeredgecolor="black", zorder=5)
    ax.text(n0.X + 0.5, n0.Y + 0.5, "T", ha="center", va="center", fontsize=6, zorder=6)
    ax.set_title(title, fontsize=9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--sequences-file", type=Path,
                        default=Path(__file__).resolve().parents[1] / "settings" / "sequences.yaml")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    seq = yaml.safe_load(args.sequences_file.read_text(encoding="utf-8"))[args.sequence]
    out_dir = args.out_dir or paths.COLOSSEUM / "runs" / args.sequence
    out_dir.mkdir(parents=True, exist_ok=True)
    family = seq["family"]
    tasks = seq["tasks"]
    fig, axes = plt.subplots(1, len(tasks), figsize=(2.2 * len(tasks), 2.6))
    for ax, t in zip(np.atleast_1d(axes), tasks):
        mdp = build_mdp(family, int(t["seed"]), dict(seq["mdp"]))
        title = f"Task {tasks.index(t) + 1}: {t['name']} (seed {t['seed']}, id {t['task_num']:g})"
        (rooms_panel if family == "minigrid_rooms" else taxi_panel)(ax, mdp, title)
    legend = ("blue: start cells (arrow: first start state's heading), green G: goal, dark: walls"
              if family == "minigrid_rooms" else
              "coloured cells 0-3: landmarks (the indices the actor sees); T taxi, P passenger, D destination of one start state; dark: walls")
    fig.suptitle(f"{args.sequence}: initial frames. {legend}", fontsize=8, y=0.02, va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"initial_frames.{ext}", dpi=200, bbox_inches="tight")
    print(out_dir / "initial_frames.png")


if __name__ == "__main__":
    main()
