"""Videos of the discrete-state policies acting in the continuous-state tasks (continuous_transfer_eval's suites).

For every suite and task: one episode of PURL's final policy (Certified-0.9, seed 0, the table after the last task)
side by side with fine-tuning's final policy (SAC on MountainCar / CartPole, PPO on Acrobot), both from the same start
state, rendered with the Gymnasium renderer at the continuous state and the goal region of plot_control_initial_frames
overlaid. The title of each panel shows the step and the outcome (goal reached / failed / running). MP4 (imageio +
ffmpeg) and GIF (Pillow) per task, into <out-dir>/videos/.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from purl import paths  # noqa: E402
import gymnasium as gym  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from purl.experiments import continuous_transfer_eval as ct  # noqa: E402
from purl.plots import plot_control_initial_frames as pf  # noqa: E402

GOAL_SPEC = {  # suite -> task -> overlay builder(ax)
    "mountaincar": {"right_flag": lambda: [pf.mc_goal_patch(0.5, 0.6)], "left_hill": lambda: [pf.mc_goal_patch(-1.2, -1.0)],
                    "valley_park": lambda: [pf.mc_goal_patch(-0.65, -0.4)]},
    "cartpole": {"left": lambda: [pf.cp_goal_patch(-2.4, -1.2)], "right": lambda: [pf.cp_goal_patch(1.2, 2.4)],
                 "centre_stop": lambda: [pf.cp_goal_patch(-0.6, 0.6)]},
}
FPS = {"mountaincar": 30, "cartpole": 50, "acrobot_ppo": 15}
CROP = {"mountaincar": pf.MC_CROP, "cartpole": (slice(100, 340), slice(0, 600)), "acrobot_ppo": pf.AC_CROP}


class Renderer:
    def __init__(self, suite: str) -> None:
        self.suite = suite
        self.env = gym.make({"mountaincar": "MountainCar-v0", "cartpole": "CartPole-v1", "acrobot_ppo": "Acrobot-v1"}[suite],
                            render_mode="rgb_array")
        self.env.reset(seed=0)

    def frame(self, state: np.ndarray, task: str) -> np.ndarray:
        u = self.env.unwrapped
        if self.suite == "mountaincar":
            u.state = np.array(state, dtype=np.float64)
            u.goal_position = 0.5 if task == "right_flag" else 10.0
        else:
            u.state = np.array(state, dtype=np.float64)
        return self.env.render()


def acrobot_masks(task: str):
    if task == "up_left":
        return [(pf.ac_tip_mask(lambda h, x, t1, t2: (h > 1.0) & (x < -0.3)), "goal"),
                (pf.ac_tip_mask(lambda h, x, t1, t2: (h > 1.0) & (x > 0.3)), "fail")]
    if task == "up_right":
        return [(pf.ac_tip_mask(lambda h, x, t1, t2: (h > 1.0) & (x > 0.3)), "goal"),
                (pf.ac_tip_mask(lambda h, x, t1, t2: (h > 1.0) & (x < -0.3)), "fail")]
    return [(pf.ac_tip_mask(lambda h, x, t1, t2: (np.abs(t1) < 0.8) & (np.abs(t2) < 1.2)), "goal")]


def episode(task: ct.ContinuousTask, greedy: np.ndarray, s0: np.ndarray, horizon: int):
    """States s_0..s_T and the outcome ('goal' at step t, 'fail' at step t, or 'timeout')."""
    s = s0.copy()[None]
    states, outcome = [s[0].copy()], ("running", None)
    for t in range(horizon + 1):
        if task.goal(s)[0]:
            outcome = ("goal", t); break
        if task.fail(s)[0]:
            outcome = ("fail", t); break
        if t == horizon:
            outcome = ("timeout", t); break
        s = task.step(s, greedy[task.cells(s)])
        states.append(s[0].copy())
    return states, outcome


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", type=Path, default=paths.CONTROL / "continuous_transfer_20261113")
    p.add_argument("--seed", type=int, default=0, help="run seed whose tables are shown")
    p.add_argument("--episode-seed", type=int, default=0)
    p.add_argument("--suites", nargs="+", default=list(ct.SUITES))
    p.add_argument("--gif", action="store_true", help="also write GIFs")
    p.add_argument("--arms", nargs="*", default=None, metavar="TITLE=RUN_DIR[:own|final]",
                   help="explicit arms instead of PURL vs fine-tuning from the metrics tree; each run's config sets its grid; "
                        "stage own = the table right after the task's own stage (default final)")
    p.add_argument("--episode-seeds", type=int, nargs="+", default=None, help="one video per episode seed (default: --episode-seed)")
    p.add_argument("--prefix", default="", help="file-name prefix")
    args = p.parse_args()
    matplotlib.rcParams.update({"font.family": "STIXGeneral", "font.size": 9})
    matplotlib.rcParams["hatch.color"] = pf.FAIL
    out = args.out_dir / "videos"
    out.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio

    import json

    for suite in args.suites:
        tasks, names = ct.build_suite(suite, "predicate")
        base = "PPO" if suite == "acrobot_ppo" else "SAC"
        # arms: (title, run dir, stage, continuous tasks on that run's grid)
        if args.arms:
            arms = []
            for spec in args.arms:
                title, rest = spec.split("=", 1)
                run_dir, _, stage = rest.partition(":")
                grid_suite = json.loads((Path(run_dir) / "config.json").read_text())["suite"]
                grid_tasks = tasks if grid_suite in ("acrobot", "cartpole") else ct.build_suite(grid_suite, "predicate")[0]
                arms.append((title, Path(run_dir), stage or "final", grid_tasks))
        else:
            arms = [("PURL (ρ=0.9)", ct.METRICS_RUNS / suite / "Certified-0.9", "final", tasks),
                    (f"Fine-tuning ({base})", ct.METRICS_RUNS / suite / base, "final", tasks)]
        renderer = Renderer(suite)
        for k, name in enumerate(names):
          for ep_seed in (args.episode_seeds or [args.episode_seed]):
            rng = np.random.default_rng(np.random.SeedSequence([ct.SEED_TAG, 77, ep_seed, k]))
            s0 = tasks[k].start(rng, 1)[0]
            runs = {}
            for title, run_dir, stage, grid_tasks in arms:
                table = np.load(run_dir / f"seed_{args.seed}" / f"probs_after_{names[-1] if stage == 'final' else name}.npy")
                runs[title] = episode(grid_tasks[k], table[k].argmax(1), s0, 200)
            T = max(len(r[0]) for r in runs.values())
            masks = acrobot_masks(name) if suite == "acrobot_ppo" else []
            rows, cols = CROP[suite]
            aspect = (rows.stop - rows.start) / (cols.stop - cols.start)
            fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8 * aspect + 0.5))
            fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.02, wspace=0.03)
            fig.suptitle(f"{ {'mountaincar': 'MountainCar', 'cartpole': 'CartPole', 'acrobot_ppo': 'Acrobot'}[suite]} task {k + 1}: {name}  "
                         f"(continuous state, seed {args.seed} policies, episode {ep_seed})", fontsize=10, y=0.985)
            images = [ax.imshow(np.zeros((rows.stop - rows.start, cols.stop - cols.start, 3), dtype=np.uint8), interpolation="lanczos",
                                extent=(cols.start, cols.stop, rows.stop, rows.start)) for ax in axes]
            for ax in axes:
                if suite == "mountaincar" or suite == "cartpole":
                    for patch in GOAL_SPEC[suite][name]():
                        ax.add_patch(patch)
                for mask, kind in masks:
                    if kind == "goal":
                        ax.imshow(pf.mask_rgba(mask, pf.GOAL, pf.GOAL_ALPHA), interpolation="nearest")
                        pf.mask_outline(ax, mask, pf.GOAL)
                    else:
                        ax.contourf(mask.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
                        pf.mask_outline(ax, mask, pf.FAIL, linestyles="--")
                ax.set_xlim(cols.start, cols.stop), ax.set_ylim(rows.stop, rows.start)
                ax.set_xticks([]), ax.set_yticks([])
            frames = []
            for t in range(T):
                for ax, im, (title, *_) in zip(axes, images, arms):
                    states, (status, t_end) = runs[title]
                    s = states[min(t, len(states) - 1)]
                    im.set_data(renderer.frame(s, name)[rows, cols])
                    done = t >= len(states) - 1
                    word = {"goal": "goal reached", "fail": "FAILED", "timeout": "time limit (no goal)", "running": ""}[status if done else "running"]
                    colour = {"goal": "#1a7f37", "fail": "#b3261e", "timeout": "#6e6e6e", "running": "black"}[status if done else "running"]
                    ax.set_title(f"{title}   step {min(t, len(states) - 1)}   {word}", color=colour, fontsize=9)
                fig.canvas.draw()
                frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
            plt.close(fig)
            # hold the last frame for a second
            frames += [frames[-1]] * FPS[suite]
            stem = out / (f"{args.prefix}{suite}_{k + 1}_{name}" + (f"_ep{ep_seed}" if args.episode_seeds else ""))
            imageio.mimwrite(str(stem) + ".mp4", frames, fps=FPS[suite], codec="libx264", quality=8, macro_block_size=1)
            if args.gif:
                Image.fromarray(frames[0]).save(str(stem) + ".gif", save_all=True, append_images=[Image.fromarray(f) for f in frames[1::2]],
                                                duration=int(2000 / FPS[suite]), loop=0)
            print(f"{stem.name}: " + ", ".join(f"{title}: {st} at step {te}" for title, (_, (st, te)) in runs.items()), flush=True)


if __name__ == "__main__":
    main()
