"""PPO inside a collection of certified boxes: projection, region selection, diagnostics and online SI.

PPO runs through the hook trainer ``crl_baselines.trainer.continual_ppo_train`` (an operation-for-operation copy of
``ppo_utils.ppo_train``). ``RegionHooks`` adds what ``ppo_train`` does with PGD bounds: the actor is projected onto a
box before training and after every optimiser step, with the project's projection ``project_to_interval_union`` (a
clamp onto the chosen box). With one box and the ``largest`` rule this reproduces ``ppo_train`` with
``actor_param_bounds_l/u`` bit for bit (tests), so the existing MaxLID runs are reproduced exactly.

With several certified candidates (every one verified for every retained task, ``candidates.verify_candidate``), the
rule chooses the box to project onto at every step:
- ``largest`` (E1): always the candidate with the largest mean width (a fixed box).
- ``closest`` (E2): the candidate needing the smallest squared-L2 projection of the proposed parameters (0 if the
  proposal lies in a candidate; the first such candidate is kept).
- ``best_objective`` (E3): if the proposal lies in a candidate it is kept; otherwise the candidate whose projection has
  the lowest PPO actor loss (clipped surrogate minus the entropy bonus) on the current minibatch, which PPO has already
  collected on the new task; no extra interaction and no data from earlier tasks.
- ``fixed_closest`` / ``fixed_best_objective`` (E4): the dynamic rule runs for the first ``lock_after`` optimiser steps
  (a warm-up, ~1% of a task), then the candidate it chose most often is kept for the rest of the task. (Locking at the
  first step is not meaningful: Adam's first step moves every coordinate by about lr, so the first proposal leaves
  every candidate and the one-step losses differ by noise.)
- ``fixed_index``: a candidate chosen before the task (e.g. by lookahead), kept throughout.
Every iterate lies in the chosen candidate after projection, so switching keeps the per-iterate guarantee: every
candidate carries all retained tasks' certificates.

Diagnostics per optimiser step: the norm of the proposed step, the projection's displacement, the clamped coordinates
and the chosen candidate. A step is "significantly altered" when the projection removes more than ``significant_ratio``
of the proposed step's norm.

``TransitionLog`` records the training transitions exactly as ``ppo_train(return_training_data=True)`` does (state,
action, terminated, truncated, safe flag), which the confidence set needs.
"""

from __future__ import annotations

import copy
import time

import gymnasium as gym
import numpy as np
import torch

from purl.frozenlake.core.methods.adapt_certified import forward
from purl.frozenlake.core.methods.adaptive_lid.importance import OnlineSI
from purl.frozenlake.core.methods.crl_baselines.trainer import (
    StepContext,
    TrainHooks,
    continual_ppo_train,
)
from purl.shared.projection import (
    project_to_interval_union,
    validate_and_prepare_param_interval_bounds,
)

SELECTION_RULES = ("largest", "closest", "best_objective", "fixed_closest", "fixed_best_objective", "fixed_index")


class TransitionLog(gym.Wrapper):
    """Logs (state, action, terminated, truncated, safe) of every step, as ppo_train's training_data."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._obs = None
        self.log: dict[str, list] = {"states": [], "actions": [], "terminated": [], "truncated": [], "safe": []}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._obs = obs
        return obs, info

    def step(self, action):
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        self.log["states"].append(self._obs.copy())
        self.log["actions"].append(action)
        self.log["terminated"].append(float(terminated))
        self.log["truncated"].append(float(truncated))
        is_safe = info.get("safe", None)
        if is_safe is None:  # as ppo_train
            is_safe = 1.0 if info.get("cost", 0) == 0 else 0.0
        self.log["safe"].append(float(is_safe))
        self._obs = next_obs
        return next_obs, reward, terminated, truncated, info

    def training_data(self) -> dict:
        return {k: np.array(v) for k, v in self.log.items()}


def _ppo_actor_loss(logits: torch.Tensor, ctx: StepContext) -> float:
    dist = torch.distributions.Categorical(logits=logits)
    ratio = torch.exp(dist.log_prob(ctx.actions) - ctx.old_logp)
    clip = ctx.cfg.clip_coef
    pg = torch.max(-ctx.adv * ratio, -ctx.adv * torch.clamp(ratio, 1.0 - clip, 1.0 + clip)).mean()
    return float(pg - ctx.cfg.ent_coef * dist.entropy().mean())


def _norm(tensors) -> float:
    return float(torch.sqrt(sum((t.double() ** 2).sum() for t in tensors)))


class RegionHooks(TrainHooks):
    """PGD onto one of several boxes, chosen by a selection rule, plus diagnostics and optional online SI."""

    def __init__(self, actor: torch.nn.Module, boxes: list[tuple[list[torch.Tensor], list[torch.Tensor]]] | None,
                 rule: str = "largest", sizes: list[float] | None = None, fixed_index: int | None = None,
                 track_si: bool = True, si_xi: float = 0.1, significant_ratio: float = 0.1, lock_after: int = 200):
        if rule not in SELECTION_RULES:
            raise ValueError(f"Unknown selection rule {rule!r}; expected one of {SELECTION_RULES}.")
        self.rule = rule
        self.significant_ratio = float(significant_ratio)
        self.lock_after = int(lock_after)
        self._warmup: list[int] = []
        self.si = OnlineSI(actor, xi=si_xi) if track_si else None
        params = list(actor.parameters())
        self.boxes = None
        if boxes:
            lows, ups = validate_and_prepare_param_interval_bounds(
                actor_params=params, actor_param_bounds_l=[list(b[0]) for b in boxes],
                actor_param_bounds_u=[list(b[1]) for b in boxes], device=params[0].device)
            self.boxes = list(zip(lows, ups))
            if sizes is None:
                sizes = [float(torch.cat([(u - l).flatten() for l, u in zip(lo, up)]).clamp(max=1e30).mean())
                         for lo, up in self.boxes]
            self.sizes = list(sizes)
            self.largest = int(np.argmax(sizes))
            if rule == "fixed_index":
                if fixed_index is None or not 0 <= fixed_index < len(self.boxes):
                    raise ValueError("fixed_index rule needs a valid candidate index.")
                self.locked: int | None = int(fixed_index)
            else:
                self.locked = self.largest if rule == "largest" else None
            self.current = self.locked if self.locked is not None else self.largest
            with torch.no_grad():  # as ppo_train: start inside the region
                init = self._project(params, self.current if self.locked is not None else None)
            self.initial_projection = {"n_projected": init.n_projected, "displacement_l2": init.displacement_l2}
        self._before: list[torch.Tensor] = []
        self.records = {"step_norm": [], "displacement": [], "clamped": [], "chosen": []}
        self.selection_seconds = 0.0

    # ---- helpers ----------------------------------------------------------------------------------------------------
    def _project(self, params, index: int | None):
        """Project onto box `index`, or onto the closest box when None; returns the ProjectionResult."""
        if index is None:
            res = project_to_interval_union(params, [b[0] for b in self.boxes], [b[1] for b in self.boxes])
            self.current = res.selected_set_index
            return res
        res = project_to_interval_union(params, [self.boxes[index][0]], [self.boxes[index][1]])
        self.current = index
        return res

    def _inside(self, params) -> list[bool]:
        return [all(bool(((p >= l) & (p <= u)).all()) for p, l, u in zip(params, lo, up)) for lo, up in self.boxes]

    def _best_objective(self, params, ctx: StepContext, among: list[int]) -> int:
        losses = []
        for k in among:
            lo, up = self.boxes[k]
            clamped = [torch.maximum(torch.minimum(p, u), l) for p, l, u in zip(params, lo, up)]
            losses.append(_ppo_actor_loss(forward(clamped, ctx.obs), ctx))
        return among[int(np.argmin(losses))]

    def _choose(self, params, ctx: StepContext) -> int | None:
        """Index to project onto (None: the closest box, via project_to_interval_union)."""
        if self.locked is not None:
            return self.locked
        rule = {"fixed_closest": "closest", "fixed_best_objective": "best_objective"}.get(self.rule, self.rule)
        if rule == "closest":
            return None
        inside = self._inside(params)
        if any(inside):
            return self.current if inside[self.current] else inside.index(True)
        return self._best_objective(params, ctx, list(range(len(self.boxes))))

    def _maybe_lock(self) -> None:
        """E4: after the warm-up, keep the candidate the dynamic rule chose most often (ties: the largest)."""
        if self.locked is not None or not self.rule.startswith("fixed_"):
            return
        self._warmup.append(self.current)
        if len(self._warmup) >= self.lock_after:
            counts = np.bincount(self._warmup, minlength=len(self.boxes))
            best = np.flatnonzero(counts == counts.max())
            self.locked = int(best[np.argmax([self.sizes[k] for k in best])])
            self.lock_record = {"after_steps": len(self._warmup), "counts": counts.tolist(), "locked": self.locked}

    # ---- hooks ------------------------------------------------------------------------------------------------------
    def transform_gradients(self, ctx: StepContext) -> None:
        self._before = [p.detach().clone() for p in ctx.actor_params]
        if self.si is not None:
            self.si.transform_gradients(ctx)

    def after_step(self, ctx: StepContext) -> None:
        params = ctx.actor_params
        if self.boxes is not None:
            with torch.no_grad():
                step_norm = _norm([p - b for p, b in zip(params, self._before)])
                t0 = time.time()
                index = self._choose(params, ctx)
                self.selection_seconds += time.time() - t0
                res = self._project(params, index)
            self.records["step_norm"].append(step_norm)
            self.records["displacement"].append(res.displacement_l2)
            self.records["clamped"].append(res.n_projected)
            self.records["chosen"].append(self.current)
            self._maybe_lock()
        if self.si is not None:
            self.si.after_step(ctx)  # after the projection: the path integral uses the change actually made

    # ---- summaries --------------------------------------------------------------------------------------------------
    def summary(self) -> dict:
        if self.boxes is None:
            return {"constrained": False}
        step = np.asarray(self.records["step_norm"])
        disp = np.asarray(self.records["displacement"])
        clamped = np.asarray(self.records["clamped"])
        chosen = np.asarray(self.records["chosen"])
        ratio = np.divide(disp, step, out=np.zeros_like(disp), where=step > 0)
        n = len(step)
        return {
            "constrained": True, "rule": self.rule, "candidates": len(self.boxes), "largest_candidate": self.largest,
            "initial_projection": self.initial_projection, "steps": n,
            "projected_step_fraction": float((clamped > 0).mean()) if n else 0.0,
            "significant_ratio": self.significant_ratio,
            "significant_step_fraction": float((ratio > self.significant_ratio).mean()) if n else 0.0,
            "mean_displacement": float(disp.mean()) if n else 0.0,
            "max_displacement": float(disp.max()) if n else 0.0,
            "mean_step_norm": float(step.mean()) if n else 0.0,
            "mean_displacement_over_step": float(ratio.mean()) if n else 0.0,
            "mean_clamped_coordinates": float(clamped.mean()) if n else 0.0,
            "switches": int((chosen[1:] != chosen[:-1]).sum()) if n > 1 else 0,
            "chosen_counts": {int(k): int(v) for k, v in zip(*np.unique(chosen, return_counts=True))},
            "final_candidate": int(self.current), "selection_seconds": self.selection_seconds,
            "lock": getattr(self, "lock_record", None),
            "mean_displacement_over_step_after_warmup": float(ratio[self.lock_after:].mean()) if n > self.lock_after
            else None,
        }

    def step_records(self) -> dict:
        return {k: np.asarray(v) for k, v in self.records.items()}


def train_task(env: gym.Env, eval_env: gym.Env, cfg, actor: torch.nn.Module, critic: torch.nn.Module,
               boxes=None, rule: str = "largest", sizes=None, fixed_index: int | None = None, track_si: bool = True,
               si_xi: float = 0.1, significant_ratio: float = 0.1, lock_after: int = 200, curve_callback=None) -> dict:
    """PPO on one task from copies of `actor` and `critic`, projected onto `boxes` (None: unconstrained)."""
    actor, critic = copy.deepcopy(actor), copy.deepcopy(critic)
    log_env = TransitionLog(env)
    hooks = RegionHooks(actor, boxes, rule=rule, sizes=sizes, fixed_index=fixed_index, track_si=track_si, si_xi=si_xi,
                        significant_ratio=significant_ratio, lock_after=lock_after)
    stats = continual_ppo_train(log_env, cfg, actor, critic, hooks=hooks, early_stop_eval_env=eval_env,
                                curve_callback=curve_callback)
    return {"actor": actor, "critic": critic, "training_data": log_env.training_data(),
            "si": hooks.si.importance() if hooks.si is not None else None, "projection": hooks.summary(),
            "step_records": hooks.step_records(), "interactions": stats.interactions,
            "gradient_steps": stats.gradient_steps, "seconds": stats.seconds, "final_eval": stats.final_eval}
