"""Initial frames of the three control-suite continual task sequences with the goal region highlighted (AAAI style).

Rows: MountainCar (right_flag, left_hill, valley_park), CartPole (left, right, centre_stop), Acrobot (up_left, up_right,
rest). Each panel is the Gymnasium render of the task's start state (the mean start: the exact start distributions are
small uniform ranges around it) with the task's goal set drawn in the scaled coordinates of the render:
- MountainCar: the goal is a position interval (valley_park also needs |v| <= 8e-4); shaded above the hill.
- CartPole: the goal is a cart-position interval with the pole upright (centre_stop also |x_dot| < 1.2); shaded on the track.
- Acrobot: the goal (and, for the swing-up tasks, the failure set) is drawn as the set of tip positions it contains.
Figure: one row per environment at exactly the requested width (AAAI text width 7.0 in), STIX fonts, TrueType embedding.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from purl import paths

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
import gymnasium as gym  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch, Polygon, Rectangle  # noqa: E402

GOAL = "#e07b00"      # one highlight for every goal region
FAIL = "#6e6e6e"      # Acrobot's failure set (hatched)
GOAL_ALPHA = 0.32


def aaai_style(dpi: int) -> None:
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                         "axes.titlesize": 8, "figure.dpi": 150, "savefig.dpi": dpi, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "savefig.bbox": None, "savefig.pad_inches": 0})


# ----------------------------------------------------------------------------- renders
def mountain_car(x0: float, show_flag: bool) -> np.ndarray:
    env = gym.make("MountainCar-v0", render_mode="rgb_array")
    env.reset(seed=0)
    env.unwrapped.state = np.array([x0, 0.0])
    if not show_flag:
        env.unwrapped.goal_position = 10.0  # the flag is drawn off-screen
    frame = env.render()
    env.close()
    return frame


def cart_pole(x0: float) -> np.ndarray:
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env.reset(seed=0)
    env.unwrapped.state = np.array([x0, 0.0, 0.0, 0.0])
    frame = env.render()
    env.close()
    return frame


def acrobot(theta1: float) -> np.ndarray:
    env = gym.make("Acrobot-v1", render_mode="rgb_array")
    env.reset(seed=0)
    env.unwrapped.state = np.array([theta1, 0.0, 0.0, 0.0])
    frame = env.render()
    env.close()
    return frame


# ----------------------------------------------------------------------------- overlays (render pixel coordinates)
MC_MIN, MC_MAX, MC_W, MC_H = -1.2, 0.6, 600, 400
MC_SCALE = MC_W / (MC_MAX - MC_MIN)
MC_RIBBON = 70  # pixels


def mc_hill(x: np.ndarray) -> np.ndarray:
    return np.sin(3 * x) * 0.45 + 0.55


def mc_goal_patch(low: float, high: float) -> Polygon:
    low, high = max(low, MC_MIN), min(high, MC_MAX)
    xs = np.linspace(low, high, 60)
    cols = (xs - MC_MIN) * MC_SCALE
    rows = MC_H - mc_hill(xs) * MC_SCALE  # the render is flipped: row 0 is the top
    top = rows - MC_RIBBON  # a ribbon of constant height above the hill (the car is 30 px tall)
    pts = np.concatenate([np.stack([cols, rows], 1), np.stack([cols[::-1], top[::-1]], 1)])
    return Polygon(pts, closed=True, facecolor=GOAL, alpha=GOAL_ALPHA, edgecolor=GOAL, linewidth=1.0)


CP_W, CP_H, CP_X_LIMIT = 600, 400, 2.4
CP_SCALE = CP_W / (2 * CP_X_LIMIT)
CP_CART_TOP = 100  # pixels from the bottom
CP_POLE_TOP = CP_CART_TOP + 30 / 4 + CP_SCALE * 1.0  # axle offset + pole length (2 * half-length)


def cp_goal_patch(low: float, high: float) -> Rectangle:
    low, high = max(low, -CP_X_LIMIT), min(high, CP_X_LIMIT)
    c0, c1 = low * CP_SCALE + CP_W / 2, high * CP_SCALE + CP_W / 2
    r_top, r_bottom = CP_H - (CP_POLE_TOP + 18), CP_H - (CP_CART_TOP - 22)
    return Rectangle((c0, r_top), c1 - c0, r_bottom - r_top, facecolor=GOAL, alpha=GOAL_ALPHA, edgecolor=GOAL,
                     linewidth=1.0)


AC_DIM, AC_BOUND = 500, 2.2
AC_SCALE = AC_DIM / (2 * AC_BOUND)


def ac_tip_mask(pred, n: int = 721) -> np.ndarray:
    """Pixel mask of the tip positions of every (theta1, theta2) that satisfies pred(h, x, theta1, theta2)."""
    t1, t2 = np.meshgrid(np.linspace(-np.pi, np.pi, n), np.linspace(-np.pi, np.pi, n), indexing="ij")
    h = -np.cos(t1) - np.cos(t1 + t2)
    x = np.sin(t1) + np.sin(t1 + t2)
    ok = pred(h, x, t1, t2)
    cols = np.clip((x[ok] * AC_SCALE + AC_DIM / 2).astype(int), 0, AC_DIM - 1)
    rows = np.clip((AC_DIM - (h[ok] * AC_SCALE + AC_DIM / 2)).astype(int), 0, AC_DIM - 1)
    mask = np.zeros((AC_DIM, AC_DIM), dtype=bool)
    mask[rows, cols] = True
    from scipy import ndimage

    return ndimage.binary_closing(ndimage.binary_dilation(mask, iterations=2), iterations=3)


def mask_rgba(mask: np.ndarray, color: str, alpha: float) -> np.ndarray:
    rgba = np.zeros((*mask.shape, 4))
    rgba[mask] = (*matplotlib.colors.to_rgb(color), alpha)
    return rgba


def mask_outline(ax, mask: np.ndarray, color: str, **kw) -> None:
    ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=1.0, **kw)


# ----------------------------------------------------------------------------- figure
MC_CROP = (slice(5, 400), slice(0, 600))     # rows, cols
CP_CROP = (slice(140, 335), slice(0, 600))
AC_CROP = (slice(12, 485), slice(10, 490))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", type=Path, default=paths.CONTROL / "control_initial_frames_20261113")
    p.add_argument("--basename", default="initial_frames_control")
    p.add_argument("--width", type=float, default=7.0, help="figure width in inches (AAAI text width 7.0)")
    p.add_argument("--dpi", type=int, default=600)
    args = p.parse_args()
    aaai_style(args.dpi)
    matplotlib.rcParams["hatch.color"] = FAIL
    matplotlib.rcParams["hatch.linewidth"] = 0.6

    panels = []  # (title, frame, crop, [patches], [masks])
    # MountainCar: default start x ~ U[-0.6, -0.4] (drawn at -0.5); valley_park starts at rest with x ~ U[0.2, 0.4].
    panels.append(("MountainCar 1: right flag", mountain_car(-0.5, True), MC_CROP, [mc_goal_patch(0.5, 0.6)], []))
    panels.append(("MountainCar 2: left hill", mountain_car(-0.5, False), MC_CROP, [mc_goal_patch(-1.2, -1.0)], []))
    panels.append(("MountainCar 3: park in the valley ($|v|\\approx 0$)", mountain_car(0.3, False), MC_CROP,
                   [mc_goal_patch(-0.65, -0.4)], []))
    # CartPole: starts at the centre (left, right) or at x ~ U[0.9, 1.5] (centre_stop, drawn at 1.2); pole upright.
    panels.append(("CartPole 1: left", cart_pole(0.0), CP_CROP, [cp_goal_patch(-2.4, -1.2)], []))
    panels.append(("CartPole 2: right", cart_pole(0.0), CP_CROP, [cp_goal_patch(1.2, 2.4)], []))
    panels.append(("CartPole 3: stop at the centre ($|\\dot{x}| < 1.2$)", cart_pole(1.2), CP_CROP,
                   [cp_goal_patch(-0.6, 0.6)], []))
    # Acrobot: hanging start (up tasks) or link 1 horizontal (rest). Goal / failure sets as tip positions.
    up_left = ac_tip_mask(lambda h, x, t1, t2: (h > 1.0) & (x < -0.3))
    up_right = ac_tip_mask(lambda h, x, t1, t2: (h > 1.0) & (x > 0.3))
    rest = ac_tip_mask(lambda h, x, t1, t2: (np.abs(t1) < 0.8) & (np.abs(t2) < 1.2))
    panels.append(("Acrobot 1: tip up on the left", acrobot(0.0), AC_CROP, [], [(up_left, "goal"), (up_right, "fail")]))
    panels.append(("Acrobot 2: tip up on the right", acrobot(0.0), AC_CROP, [], [(up_right, "goal"), (up_left, "fail")]))
    panels.append(("Acrobot 3: come to rest (small $\\dot\\theta$)", acrobot(np.pi / 2), AC_CROP, [], [(rest, "goal")]))

    # Layout: 3 x 3, row heights from the crops' aspect ratios, exact figure size.
    gap_w, left_right = 0.06, 0.03
    panel_w = (args.width * (1 - 2 * left_right) - 2 * gap_w * args.width) / 3
    aspects = []
    for r in range(3):
        rows, cols = panels[3 * r][2]
        aspects.append((rows.stop - rows.start) / (cols.stop - cols.start))
    title_h, legend_h, gap_h = 0.16, 0.22, 0.10
    heights = [panel_w * a for a in aspects]
    fig_h = sum(heights) + 3 * title_h + 2 * gap_h + legend_h + 0.08
    fig = plt.figure(figsize=(args.width, fig_h))
    y = 1 - 0.04 / fig_h
    for r in range(3):
        y -= title_h / fig_h
        h = heights[r] / fig_h
        for c in range(3):
            title, frame, crop, patches, masks = panels[3 * r + c]
            x0 = left_right + c * (panel_w + gap_w * args.width) / args.width
            ax = fig.add_axes([x0, y - h, panel_w / args.width, h])
            ax.imshow(frame, interpolation="lanczos")
            for patch in patches:
                ax.add_patch(patch)
            for mask, kind in masks:
                if kind == "goal":
                    ax.imshow(mask_rgba(mask, GOAL, GOAL_ALPHA), interpolation="nearest")
                    mask_outline(ax, mask, GOAL)
                else:
                    ax.contourf(mask.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
                    mask_outline(ax, mask, FAIL, linestyles="--")
            rows, cols = crop
            ax.set_xlim(cols.start, cols.stop)
            ax.set_ylim(rows.stop, rows.start)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.5), s.set_edgecolor("#9a9a9a")
            ax.set_title(title, pad=2)
        y -= h + gap_h / fig_h
    handles = [Patch(facecolor=GOAL, alpha=GOAL_ALPHA, edgecolor=GOAL, label="goal region"),
               Patch(facecolor="none", edgecolor=FAIL, hatch="////", linestyle="--", label="failure region (Acrobot)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.6, columnspacing=1.5)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = args.out_dir / f"{args.basename}.{ext}"
        fig.savefig(out)
        print("Saved", out)


if __name__ == "__main__":
    main()
