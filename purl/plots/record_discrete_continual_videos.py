#!/usr/bin/env python3
"""Videos of each method's final greedy policy on each task of the finite-MDP CartPole sequence.

    python record_discrete_continual_videos.py --out <dir> [--seed 0] [--episodes 5]

For every task one MP4: rows are the methods (plain SAC, LwF lambda 1 / 100, CLEAR, certified retention rho 0.9),
columns are episodes. Every method's actor is the one saved after the last task (``model_after_centre_stop.pt`` of
training seed ``--seed``), acting greedily with that task's one-hot id. Episode e of every method and task starts
from reset seed EPISODE_SEED + e, so the start states match across methods.

The environment is the exact finite MDP (``cartpole.continual_mdp``): each step samples the next cell from the
kernel table. A cell is drawn at its centre, so the cart moves in 0.4 m jumps (12 position bins on +-2.4 m) and the
pole angle in cell steps. An episode ends on the goal, on failure (pole beyond 12 degrees or cart beyond 2.4 m: the
evaluation task's absorbing failure state, shown red) or at the 200-step limit. Video at 25 frames per second,
one frame per step: half of real time (CartPole steps 0.02 s).
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from purl import paths  # noqa: E402

import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from purl.experiments import run_discrete_continual_rl as runner  # noqa: E402

RUNS = paths.CONTROL / "discrete_continual_sac"
METHODS = (
    ("SAC", "cartpole_plain_te0.5_1m_20261108"),
    ("SAC + LwF (λ 1)", "cartpole_lwf1_te0.5_1m_20261108"),
    ("SAC + LwF (λ 100)", "cartpole_lwf100_te0.5_1m_20261108"),
    ("SAC + CLEAR", "cartpole_clear_te0.5_1m_20261108"),
    ("SAC + certified (ρ 0.9)", "cartpole_certified0.9_te0.5_1m_20261108"),
)
EPISODE_SEED = 70_000
FONT = Path(__import__("matplotlib").__file__).parent / "mpl-data/fonts/ttf/DejaVuSans.ttf"
FPS, HOLD = 25, 40
PANEL_W, PANEL_H, LABEL_W, HEADER_H = 300, 150, 200, 64
INK, MUTED, GRID = (11, 11, 11), (82, 81, 78), (228, 227, 223)
SURFACE, GOAL_FILL, START_FILL = (252, 252, 251), (205, 236, 220), (226, 233, 246)
CART, POLE, GOOD, BAD = (42, 120, 214), (60, 60, 60), (0, 131, 0), (227, 73, 72)
GOALS = {"left": (-2.4, -1.2), "right": (1.2, 2.4), "centre_stop": (-0.6, 0.6)}
STARTS = {"left": (-0.05, 0.05), "right": (-0.05, 0.05), "centre_stop": (0.9, 1.5)}


def load_actor(run: str, seed: int, n_inputs: int, n_actions: int) -> torch.nn.Sequential:
    actor = torch.nn.Sequential(torch.nn.Linear(n_inputs, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                                torch.nn.ReLU(), torch.nn.Linear(64, n_actions))
    state = torch.load(RUNS / run / f"seed_{seed}" / "model_after_centre_stop.pt")
    actor.load_state_dict(state["actor"])
    if any(torch.isnan(p).any() for p in actor.parameters()):
        raise RuntimeError(f"{run}: the saved actor has NaN parameters")
    return actor


def rollout(suite, k: int, actor, features, episode: int) -> dict:
    env = suite.env(k)
    n_states = suite.n_states
    with torch.no_grad():
        greedy = actor(torch.as_tensor(features[k * n_states:(k + 1) * n_states])).argmax(1).numpy()
    state, _ = env.reset(seed=EPISODE_SEED + episode)
    cells, total, outcome = [state], 0.0, "time limit"
    for t in range(1, suite.horizon + 1):
        state, reward, terminated, truncated, info = env.step(int(greedy[state]))
        total += reward
        if info["failed"]:
            outcome = "failed"
            total += -suite.tasks[k].fail_cost * (suite.horizon - t)  # the remaining steps in the failure state
            break
        cells.append(state)
        if terminated:
            outcome = "goal"
            break
        if truncated:
            break
    return {"cells": cells, "outcome": outcome, "steps": t, "return": total}


def draw_panel(img: ImageDraw.ImageDraw, x0: int, y0: int, suite, task: str, ep: dict, frame: int,
               episode: int, font, small) -> None:
    img.rectangle([x0, y0, x0 + PANEL_W - 1, y0 + PANEL_H - 1], fill=SURFACE, outline=GRID)
    margin = 14
    to_px = lambda x: x0 + margin + (x + 2.4) / 4.8 * (PANEL_W - 2 * margin)  # noqa: E731
    ground = y0 + PANEL_H - 30
    lo, hi = GOALS[task]
    img.rectangle([to_px(lo), y0 + 22, to_px(hi), ground], fill=GOAL_FILL)
    slo, shi = STARTS[task]
    img.rectangle([to_px(slo), ground + 2, to_px(shi), ground + 8], fill=START_FILL, outline=CART)
    img.line([to_px(-2.4), ground, to_px(2.4), ground], fill=MUTED, width=2)
    for x in (-2.4, 2.4):
        img.line([to_px(x), ground - 8, to_px(x), ground + 8], fill=MUTED, width=2)
    step = min(frame, len(ep["cells"]) - 1)
    done = frame >= len(ep["cells"]) - 1
    x, _, theta, _ = suite.grid.mid[ep["cells"][step]]
    scale = (PANEL_W - 2 * margin) / 4.8
    cart_w, cart_h, pole_len = 0.5 * scale, 0.25 * scale, 1.0 * scale
    cx, top = to_px(x), ground - cart_h - 4
    failed = done and ep["outcome"] == "failed"
    img.rectangle([cx - cart_w / 2, top, cx + cart_w / 2, ground - 4], fill=BAD if failed else CART)
    img.line([cx, top, cx + pole_len * np.sin(theta), top - pole_len * np.cos(theta)],
             fill=BAD if failed else POLE, width=4)
    img.text((x0 + 6, y0 + 4), f"episode {episode + 1}   step {step}", fill=MUTED, font=small)
    if done:
        text, color = {"goal": (f"goal at step {ep['steps']}", GOOD), "failed": (f"failed at step {ep['steps']}", BAD),
                       "time limit": ("time limit (200 steps)", MUTED)}[ep["outcome"]]
        img.text((x0 + PANEL_W - 6, y0 + 4), text, fill=color, font=font, anchor="ra")


def record_task(suite, k: int, episodes: dict, out: Path, n_episodes: int, font, small, big) -> None:
    task = suite.tasks[k]
    width = LABEL_W + n_episodes * PANEL_W
    height = HEADER_H + len(METHODS) * PANEL_H
    width, height = width + width % 2, height + height % 2
    n_frames = max(len(ep["cells"]) for row in episodes.values() for ep in row) + HOLD
    path = out / f"cartpole_{task.name}.mp4"
    from imageio_ffmpeg import get_ffmpeg_exe

    proc = subprocess.Popen([get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                             "-pix_fmt", "yuv420p", "-crf", "20", str(path)], stdin=subprocess.PIPE)
    for frame in range(n_frames):
        image = Image.new("RGB", (width, height), SURFACE)
        draw = ImageDraw.Draw(image)
        draw.text((12, 10), f"CartPole task {k + 1}: {task.name}", fill=INK, font=big)
        draw.text((12, 38), f"{task.description}  Final greedy policies (after all three tasks), green = goal "
                            f"region, blue bar = start region.", fill=MUTED, font=small)
        for r, (label, _) in enumerate(METHODS):
            y0 = HEADER_H + r * PANEL_H
            draw.text((12, y0 + PANEL_H // 2), label, fill=INK, font=font, anchor="lm")
            for e, ep in enumerate(episodes[label]):
                draw_panel(draw, LABEL_W + e * PANEL_W, y0, suite, task.name, ep, frame, e, font, small)
        proc.stdin.write(image.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for {path}")
    print(f"wrote {path} ({n_frames} frames, {n_frames / FPS:.1f} s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="training seed whose final actors are shown")
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    suite = runner.load_suite("cartpole")
    features = runner.feature_table(suite, "onehot")
    font, small, big = (ImageFont.truetype(str(FONT), s) for s in (14, 12, 20))
    actors = {label: load_actor(run, args.seed, features.shape[1], suite.n_actions) for label, run in METHODS}
    rows = []
    for k, task in enumerate(suite.tasks):
        episodes = {label: [rollout(suite, k, actors[label], features, e) for e in range(args.episodes)]
                    for label, _ in METHODS}
        for label, eps in episodes.items():
            for e, ep in enumerate(eps):
                rows.append({"task": task.name, "method": label, "episode": e + 1, "reset_seed": EPISODE_SEED + e,
                             "outcome": ep["outcome"], "steps": ep["steps"], "return": ep["return"]})
            print(f"{task.name:12s} {label:24s} " + "  ".join(f"{ep['outcome']}@{ep['steps']}" for ep in eps))
        record_task(suite, k, episodes, args.out, args.episodes, font, small, big)
    with (args.out / "episodes.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
