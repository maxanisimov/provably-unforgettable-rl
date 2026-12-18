"""Certified continual learning with adaptation-aware LIDs (Elmecker-Plakolm et al., "Provably Safe Model Updates").

The protocol of ``continual_certified.run_sequence --mode certified`` (same seeded actor, environments, fresh critics,
PPO settings, confidence sets, guarantees and exact evaluation), with the region built and used differently:

1. After task j's PPO run, task j's confidence set gives the guarantee LB_j = rho * certified lower value of theta_j.
2. The strategy's constructions (``adaptive_lid.lid_search``) search boxes around theta_j inside the box theta_j lies in;
   importance from the current task (empirical Fisher on its latest transitions, online SI of its PPO run) or, in the
   lookahead setting, from a small buffer of the next task biases the search (hard freezing or a soft objective term),
   and checkpoints of a search can be kept as further candidates.
3. Every candidate is rounded to float32, intersected with the outer box and verified for every retained task
   (``verify_candidate``); only verified candidates form the collection O_j. Each candidate lies inside the outer box,
   which carries the earlier tasks' certificates, and the verification recomputes them explicitly.
4. Task j+1's PPO projects onto a candidate of O_j after every step, chosen by the selection rule
   (``adaptive_lid.training``). Every iterate lies in a verified candidate, so every retained guarantee holds at every
   iterate (with probability >= 1 - K * delta over the confidence sets, as in continual_certified).

Task 1 is identical for every strategy (unconstrained PPO), so it is trained once per seed (``--prepare-task1``) and
cached; the cache records whether its actor equals the existing ``certified_box3000_rerun`` actor bit for bit.

``--scan`` is the two-task analysis: build task 1's candidates, then train task 2 separately inside each candidate
(fixed), to relate downstream return to candidate size, search step and importance-weighted size.

    .venv/bin/python -m purl.frozenlake.core.methods.continual_adaptive_lid \\
        --strategy hard_fisher --seed 0
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from purl.shared.adaptation_utils import load_yaml as _load_yaml
from purl.frozenlake.core.methods.adapt_certified import (
    _check_actor,
    _free_parameters,
    float32_deployment_check,
    forward,
    greedy_allowed,
    sampled_certificate,
    state_inputs,
)
from purl.frozenlake.core.methods.adaptive_lid import importance as imp
from purl.frozenlake.core.methods.adaptive_lid.lid_search import (
    Candidate,
    Construction,
    build_candidates,
    linear_gain,
    weighted_size,
)
from purl.frozenlake.core.methods.adaptive_lid.lookahead import (
    collect_lookahead_buffer,
)
from purl.frozenlake.core.methods.adaptive_lid.training import (
    SELECTION_RULES,
    train_task,
)
from purl.frozenlake.core.methods.continual_certified import (
    box_certificate,
    confidence_contains_truth,
    default_sequences_file,
    point_certificate,
    policy_returns,
    ppo_config,
    true_task,
)
from purl.frozenlake.core.methods.source_train import (
    build_actor_critic,
    make_env_from_layout,
    task_discount,
)
from purl.frozenlake.core.methods.task_models import (
    confidence_model,
    transition_counts,
)
from purl.frozenlake.core.orchestration.run_paths import runs_root, purl_settings_root

RUN_GROUP = "adaptive_lid"
REFERENCE_RUN = "certified_box3000_rerun"  # the existing MaxLID runs (greedy, confidence set, 3000 box steps)


def default_strategies_file() -> Path:
    return purl_settings_root() / "continual" / "adaptive_lid.yaml"


@dataclasses.dataclass
class Strategy:
    name: str
    constructions: list[Construction]
    selection: str = "largest"
    lookahead: dict = dataclasses.field(default_factory=dict)
    fisher_window: int = 20480
    si_xi: float = 0.1
    significant_ratio: float = 0.1
    lock_after: int = 200  # E4: warm-up steps of the dynamic rule before the region is fixed

    def __post_init__(self):
        if self.selection not in SELECTION_RULES + ("fixed_lookahead_gain",):
            raise ValueError(f"Unknown selection rule {self.selection!r}.")
        if self.selection == "fixed_lookahead_gain" and not self.needs_lookahead:
            raise ValueError("fixed_lookahead_gain needs a lookahead buffer (a lookahead construction).")

    @property
    def needs_lookahead(self) -> bool:
        return (any(c.needs_lookahead for c in self.constructions) or self.selection == "fixed_lookahead_gain"
                or bool(self.lookahead.get("collect", False)))


def load_strategy(name: str, path: Path, overrides: dict | None = None) -> Strategy:
    spec = _load_yaml(path)
    defaults, strategies = spec.get("defaults", {}), spec["strategies"]
    if name not in strategies:
        raise KeyError(f"Unknown strategy {name!r}; known: {sorted(strategies)}")
    cfg = {**defaults, **strategies[name]}
    cfg["lookahead"] = {**defaults.get("lookahead", {}), **strategies[name].get("lookahead", {})}
    overrides = overrides or {}
    cons = []
    for c in cfg["constructions"]:
        c = {**c, **{k: v for k, v in overrides.items() if k in Construction.__dataclass_fields__}}
        cons.append(Construction(**c))
    for k in ("transitions", "si_steps", "si_lr"):
        if k in overrides:
            cfg["lookahead"][k] = overrides[k]
    if "selection" in overrides:
        cfg["selection"] = overrides["selection"]
    return Strategy(name=name, constructions=cons, selection=cfg.get("selection", "largest"),
                    lookahead=cfg["lookahead"], fisher_window=int(cfg.get("fisher_window", 20480)),
                    si_xi=float(cfg.get("si_xi", 0.1)), significant_ratio=float(cfg.get("significant_ratio", 0.1)),
                    lock_after=int(cfg.get("lock_after", 200)))


def certified_settings(seq: dict) -> dict:
    cfg = {"policy": "greedy", "temperature": 1.0, "guaranteed_source_reward": None, **seq["certified"]}
    for key in ("box_weighting", "certificate_model", "guarantee_targets"):
        if cfg.get(key) not in (None, "uniform", "confidence"):
            raise NotImplementedError(f"continual_adaptive_lid supports the default {key} only.")
    return cfg


def _params64(actor) -> list[torch.Tensor]:
    return [p.detach().double() for p in actor.parameters()]


def oracle_gradient(actor, task: dict, horizon: int) -> list[torch.Tensor]:
    """Analysis only (never used by a method): gradient of the exact expected discounted return of softmax(f_theta) on a
    task's true model, at the actor's parameters."""
    params = [p.detach().double().clone().requires_grad_(True) for p in actor.parameters()]
    probs = torch.softmax(forward(params, task["x"]), -1)
    value = sampled_certificate(task["model"], probs, probs, task["live"], horizon)  # lo = hi = pi: the exact value
    return [g.detach() for g in torch.autograd.grad(value, params)]


def _task_env(seq: dict, task: dict, horizon: int, shaped: bool):
    dyn = {"is_slippery": bool(seq.get("is_slippery", False)), "success_rate": float(seq.get("success_rate", 1 / 3))}
    return make_env_from_layout(task["map"], horizon, shaped=shaped, task_num=float(task["task_num"]), **dyn)


def _counts_from_log(data: dict, task: dict, rollout_steps: int, tmp: Path) -> dict:
    torch.save(data, tmp)
    try:
        return transition_counts(tmp, len(task["map"]), len(task["map"][0]), int(rollout_steps))
    finally:
        tmp.unlink()


# ---------------------------------------------------------------------------------------------------------------------
# Task 1 (shared by every strategy)


def task1_cache_dir(outputs_root: Path, seq_name: str, seed: int) -> Path:
    return outputs_root / seq_name / RUN_GROUP / "_task1_cache" / f"seed_{seed}"


def prepare_task1(seq_name: str, seq: dict, seed: int, outputs_root: Path, actor_hidden: int | None = None) -> dict:
    """Train task 1 (unconstrained PPO from the seeded actor) with SI tracking and cache it."""
    torch.set_num_threads(1)
    horizon = int(seq["max_episode_steps"])
    task = seq["tasks"][0]
    torch.manual_seed(seed)
    width = int(seq["hidden"]) if actor_hidden is None else int(actor_hidden)
    actor, _ = build_actor_critic(obs_dim=3, hidden=width, activation=str(seq["activation"]))
    _check_actor(actor)
    torch.manual_seed(1000 * seed + 0)
    _, critic0 = build_actor_critic(obs_dim=3, hidden=int(seq["hidden"]), activation=str(seq["activation"]))
    cfg = ppo_config(seq["ppo_first"], seq, horizon, seed=1000 * seed)
    res = train_task(_task_env(seq, task, horizon, bool(seq["train_shaped"])), _task_env(seq, task, horizon, False),
                     cfg, actor, critic0, boxes=None, track_si=True)
    out = task1_cache_dir(outputs_root, seq_name, seed)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(res["actor"].state_dict(), out / "actor.pt")
    torch.save(res["training_data"], out / "training_data.pt")
    torch.save(res["si"], out / "si_importance.pt")
    ref = outputs_root / seq_name / REFERENCE_RUN / f"seed_{seed}" / "task1" / "actor.pt"
    matches = None
    if ref.exists() and actor_hidden is None:
        ref_state = torch.load(ref, map_location="cpu")
        matches = all(torch.equal(ref_state[k], v) for k, v in res["actor"].state_dict().items())
    meta = {"seed": seed, "interactions": res["interactions"], "gradient_steps": res["gradient_steps"],
            "ppo_seconds": res["seconds"], "actor_hidden": width, "matches_reference_actor": matches,
            "reference": str(ref)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"Task-1 cache written to {out}; actor equals {REFERENCE_RUN}'s bit for bit: {matches}", flush=True)
    return meta


def load_task1(seq: dict, seed: int, outputs_root: Path, seq_name: str) -> dict:
    d = task1_cache_dir(outputs_root, seq_name, seed)
    if not (d / "meta.json").exists():
        raise FileNotFoundError(f"No task-1 cache in {d}; run with --prepare-task1 first.")
    meta = json.loads((d / "meta.json").read_text())
    actor, _ = build_actor_critic(obs_dim=3, hidden=int(meta["actor_hidden"]), activation=str(seq["activation"]))
    actor.load_state_dict(torch.load(d / "actor.pt", map_location="cpu"))
    data = torch.load(d / "training_data.pt", map_location="cpu", weights_only=False)
    si = torch.load(d / "si_importance.pt", map_location="cpu")
    return {"actor": actor, "training_data": data, "si": si, "interactions": meta["interactions"],
            "gradient_steps": meta["gradient_steps"], "seconds": meta["ppo_seconds"],
            "projection": {"constrained": False}, "step_records": None, "cache": meta}


# ---------------------------------------------------------------------------------------------------------------------
# Importance, lookahead and candidate construction for one task


def compute_importances(strategy: Strategy, theta, res: dict, buffer: dict | None, gamma_train: float,
                        seed: int, j: int, constructions: list[Construction]) -> tuple[dict, dict]:
    """{(source, kind): (scores, direction)} for the constructions' needs, and the seconds spent per estimator."""
    needed = {(c.source, c.importance) for c in constructions if c.kind != "maxlid"}
    out, seconds = {}, {}
    data = res["training_data"]
    for source, kind in sorted(needed):
        t0 = time.time()
        if source == "current":
            if kind == "fisher":
                w = int(strategy.fisher_window)
                scores = imp.empirical_fisher(theta, data["states"][-w:], data["actions"][-w:])
            elif kind == "si":
                scores = res["si"]
            elif kind == "random":
                scores = imp.random_importance(theta, seed=1_000_003 * seed + j)
            else:
                raise ValueError(f"No current-task {kind} importance.")
            out[(source, kind)] = (scores, None)
        else:
            if buffer is None:
                raise RuntimeError("A lookahead construction needs a lookahead buffer.")
            if kind == "fisher":
                out[(source, kind)] = (imp.empirical_fisher(theta, buffer["states"], buffer["actions"]), None)
            elif kind == "gradient":
                g = imp.policy_gradient(theta, buffer, gamma_train)
                out[(source, kind)] = ([t.abs() for t in g], g)
            elif kind == "si":
                la = strategy.lookahead
                out[(source, kind)] = (imp.lookahead_si(theta, buffer, gamma_train, steps=int(la.get("si_steps", 50)),
                                                        lr=float(la.get("si_lr", 1e-3))), None)
            elif kind == "random":
                out[(source, kind)] = (imp.random_importance(theta, seed=1_000_033 * seed + j), None)
        seconds[f"{source}_{kind}"] = time.time() - t0
    return out, seconds


def _region_boxes(region: list[Candidate] | None):
    if not region:
        return None, None
    return [(c.lower, c.upper) for c in region], [float(c.meta["mean_width"]) for c in region]


# ---------------------------------------------------------------------------------------------------------------------
# The sequence


def run_sequence(seq_name: str, seq: dict, strategy: Strategy, seed: int, out_dir: Path, outputs_root: Path,
                 keep_training_data: bool = False, n_tasks: int | None = None) -> dict:
    torch.set_num_threads(1)
    horizon = int(seq["max_episode_steps"])
    gamma = task_discount(seq, horizon)
    tasks = seq["tasks"][: n_tasks or len(seq["tasks"])]
    K = len(tasks)
    cert_cfg = certified_settings(seq)
    delta = float(cert_cfg["confidence_delta"])
    true = [true_task(t, seq, gamma) for t in tasks]
    la_cfg = strategy.lookahead
    returns_greedy, returns_sampled = np.full((K, K), np.nan), np.full((K, K), np.nan)
    region: list[Candidate] | None = None  # O_{j-1}; None = unconstrained
    fixed_index = None
    certs: list[dict] = []
    per_task: list[dict] = []
    buffer = None  # lookahead buffer of the task about to be trained
    t_start = time.time()
    actor = None
    for j, task in enumerate(tasks):
        task_dir = out_dir / f"task{j + 1}"
        task_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n===== {seq_name} seed {seed} [{strategy.name}]: task {j + 1}/{K} ({task['name']}) =====", flush=True)
        rec: dict = {"task": j + 1, "name": task["name"], "task_num": float(task["task_num"])}
        if j == 0:
            res = load_task1(seq, seed, outputs_root, seq_name)
            rec["task1_cache"] = res["cache"]
        else:
            torch.manual_seed(1000 * seed + j)
            _, critic0 = build_actor_critic(obs_dim=3, hidden=int(seq["hidden"]), activation=str(seq["activation"]))
            cfg = ppo_config(seq["ppo_later"], seq, horizon, seed=1000 * seed + j)
            lookahead_used = buffer["transitions"] if buffer is not None else 0
            if lookahead_used and bool(la_cfg.get("charge_to_ppo_budget", True)):
                cfg = dataclasses.replace(cfg, total_timesteps=int(cfg.total_timesteps) - int(lookahead_used))
            boxes, sizes = _region_boxes(region)
            rule = strategy.selection
            if rule == "fixed_lookahead_gain":
                rule = "fixed_index" if boxes else "largest"
            res = train_task(_task_env(seq, task, horizon, bool(seq["train_shaped"])),
                             _task_env(seq, task, horizon, False), cfg, actor, critic0, boxes=boxes,
                             rule=rule, sizes=sizes, fixed_index=fixed_index, track_si=True,
                             si_xi=strategy.si_xi, significant_ratio=strategy.significant_ratio,
                             lock_after=strategy.lock_after)
            rec["lookahead_transitions"] = int(lookahead_used)
        actor = res["actor"]
        rec.update(ppo_steps=int(res["interactions"]), gradient_steps=int(res["gradient_steps"]),
                   ppo_seconds=float(res["seconds"]), projection=res["projection"])
        torch.save(actor.state_dict(), task_dir / "actor.pt")
        if res.get("step_records") is not None:
            np.savez_compressed(task_dir / "projection_steps.npz", **res["step_records"])
        theta32 = [p.detach().clone() for p in actor.parameters()]
        theta = [t.double() for t in theta32]

        # The candidate the actor ended in: the outer box for this task's search.
        outer_index = None
        if region:
            inside = [all(bool(((t >= l) & (t <= u)).all()) for t, l, u in zip(theta32, c.lower, c.upper))
                      for c in region]
            final = res["projection"].get("final_candidate")
            outer_index = final if final is not None and inside[final] else (inside.index(True) if any(inside) else None)
            rec["actor_inside_region"] = outer_index is not None
            if outer_index is None:
                raise RuntimeError("The trained actor lies in no verified candidate; the guarantee would not hold.")
            rec["outer_candidate"] = int(outer_index)
            rec["displacement_from_previous_theta"] = float(torch.sqrt(sum(
                ((a - b.double()) ** 2).sum() for a, b in zip(theta, prev_theta))))
        for i in range(K):
            returns_greedy[i, j], returns_sampled[i, j] = policy_returns(actor, true[i], horizon, 1.0)
        print("Exact greedy returns after task {}: {}".format(
            j + 1, ", ".join(f"T{i + 1} {returns_greedy[i, j]:.4f}" for i in range(K))), flush=True)

        # Earlier tasks' greedy guarantees at the new float32 actor (certified action sets of the outer candidate).
        if region:
            outer = region[outer_index]
            for c in certs:
                if c["guaranteed"] > 0:
                    allowed = greedy_allowed([t.double() for t in outer.lower], [t.double() for t in outer.upper],
                                             c["x"], pad=cert_cfg["pad"])
                    c["float32_checks"].append({"after_task": j + 1,
                                                **float32_deployment_check(actor, allowed, c["x"])})

        # Confidence set and guarantee of task j.
        rollout = int(seq["ppo_first" if j == 0 else "ppo_later"]["rollout_steps"])
        counts = _counts_from_log(res["training_data"], task, rollout, task_dir / "_log.pt")
        if keep_training_data and j > 0:  # task 1's log stays in the shared cache
            torch.save(res["training_data"], task_dir / "training_data.pt")
        torch.save({k: v for k, v in counts.items()}, task_dir / "transition_counts.pt")
        cmodel = confidence_model(counts, gamma, delta)
        clive = (~cmodel["terminal"]).nonzero()[:, 0]
        cx = state_inputs(cmodel, clive, float(task["task_num"]))
        own = point_certificate(cmodel, clive, cx, theta, horizon, cert_cfg)
        guaranteed = float(cert_cfg["retain_fraction"]) * own
        containment = confidence_contains_truth(cmodel, true[j], task["map"])
        rec.update(transitions=int(counts["transitions"]), observed_cells=int(len(clive)),
                   confidence_lower_value_at_theta=own, guaranteed=guaranteed, **containment)
        print(f"Task {j + 1}: certified lower value {own:.4f} vs exact {returns_greedy[j, j]:.4f}; "
              f"contains the true MDP: {containment['contains_true_mdp']}", flush=True)
        cert = {"task": j + 1, "model": cmodel, "live": clive, "x": cx, "guaranteed": max(guaranteed, 0.0),
                "float32_checks": []}

        # Lookahead buffer of the next task (separate setting): the current actor acts in its training environment.
        last = j == K - 1
        constructions = strategy.constructions
        if last and strategy.needs_lookahead:  # no next task: the final region is built without lookahead
            constructions = [Construction(kind="maxlid")]
        buffer = None
        la_seconds = 0.0
        if strategy.needs_lookahead and not last:
            t0 = time.time()
            n = int(la_cfg["transitions"])
            buffer = collect_lookahead_buffer(actor, _task_env(seq, tasks[j + 1], horizon, bool(seq["train_shaped"])),
                                              n, seed=7_000_000 + 1000 * seed + j,
                                              temperature=float(la_cfg.get("temperature", 1.0)))
            la_seconds = time.time() - t0
            rec["lookahead"] = {"for_task": j + 2, "transitions": n, "episodes": int(buffer["episodes"]),
                                "behaviour_policy": buffer["behaviour_policy"], "seconds": la_seconds}
        gamma_train = float(ppo_config(seq["ppo_later"], seq, horizon, seed=0).gamma)
        t0 = time.time()
        importances, imp_seconds = compute_importances(strategy, theta, res, buffer, gamma_train, seed, j,
                                                       constructions)
        rec["importance_seconds"] = imp_seconds

        # Candidates for the next task.
        checks = [{k: c[k] for k in ("model", "live", "x", "guaranteed")} for c in certs]
        checks.append({"model": cmodel, "live": clive, "x": cx, "guaranteed": max(guaranteed, 0.0)})
        prev_theta = theta32
        if guaranteed > 0:
            outer32 = None if not region else (region[outer_index].lower, region[outer_index].upper)
            built = build_candidates(theta, {"model": cmodel, "live": clive, "x": cx, "guaranteed": guaranteed},
                                     constructions, importances, outer32, checks, horizon, cert_cfg, seed,
                                     exact=(true[j]["model"], true[j]["live"], true[j]["x"]))
            new_region = built["candidates"]
            rec.update(lid_attempts=built["attempts"], lid_degenerate=built["degenerate"],
                       certification_success=built["certification_success"])
        else:  # nothing to retain on task j: every candidate of the previous collection stays valid
            print(f"Task {j + 1}: certified lower value 0, nothing to retain; the region is unchanged.")
            new_region = region
            rec.update(lid_attempts=[], lid_degenerate=False, certification_success=None)
        rec["lid_seconds"] = time.time() - t0
        certs.append(cert)

        # Selection made before the next task (lookahead E4) and analysis-only measures of every candidate.
        fixed_index = None
        if new_region:
            if strategy.selection == "fixed_lookahead_gain" and buffer is not None:
                g = imp.policy_gradient(theta, buffer, gamma_train)
                gains = [linear_gain(theta, [t.double() for t in c.lower], [t.double() for t in c.upper], g,
                                     float(cert_cfg["max_width"]) / 2) for c in new_region]
                fixed_index = int(np.argmax(gains))
                rec["fixed_lookahead_gains"] = gains
            relevant = [~f for f in _free_parameters(theta, cx)]
            oracle = oracle_gradient(actor, true[j + 1], horizon) if not last else None
            cand_recs = []
            for k, c in enumerate(new_region):
                lo, up = [t.double() for t in c.lower], [t.double() for t in c.upper]
                m = {kk: v for kk, v in c.meta.items() if isinstance(v, (int, float, str, bool, type(None), list))}
                m["index"] = k
                for (source, kind), (scores, direction) in importances.items():
                    m[f"weighted_size_{source}_{kind}"] = weighted_size(theta, lo, up, scores, relevant,
                                                                        float(cert_cfg["max_width"]), direction)
                if oracle is not None:  # analysis only: the next task's true model, never used by a method
                    m["oracle_next_task_linear_gain"] = linear_gain(theta, lo, up, oracle,
                                                                    float(cert_cfg["max_width"]) / 2)
                m["true_model_values"] = [None if cc["guaranteed"] <= 0 else box_certificate(
                    true[cc["task"] - 1]["model"], true[cc["task"] - 1]["live"], true[cc["task"] - 1]["x"],
                    (c.lower, c.upper), horizon, cert_cfg) for cc in certs]
                cand_recs.append(m)
            rec["candidates"] = cand_recs
            torch.save({"candidates": [{"lower": c.lower, "upper": c.upper, "meta": cand_recs[k]}
                                       for k, c in enumerate(new_region)], "fixed_index": fixed_index},
                       task_dir / "region.pt")
            print(f"Task {j + 1}: {len(new_region)} verified candidate(s); "
                  + "; ".join(f"[{k}] {r['label']}/{r['kind']}@{r['search_step']} gm-width "
                              f"{r['geometric_mean_width']:.3f} movable {r['movable']}" for k, r in
                              enumerate(cand_recs[:12])), flush=True)
        region = new_region
        per_task.append(rec)

    guaranteed = [c["guaranteed"] for c in certs]
    holds = all(returns_greedy[i, j] >= guaranteed[i] - 1e-9 for i in range(K) for j in range(i, K))
    result = {
        "sequence": seq_name, "seed": seed, "strategy": strategy.name, "mode": "certified", "policy": "greedy",
        "selection": strategy.selection,
        "constructions": [dataclasses.asdict(c) for c in strategy.constructions],
        "lookahead": la_cfg if strategy.needs_lookahead else None,
        "retain_fraction": float(cert_cfg["retain_fraction"]), "gamma": gamma, "horizon": horizon,
        "confidence_delta_per_task": delta, "joint_confidence": 1.0 - K * delta,
        "returns": returns_greedy.tolist(), "returns_greedy": returns_greedy.tolist(),
        "returns_sampled": returns_sampled.tolist(), "guaranteed": guaranteed, "guarantee_holds": holds,
        "float32_checks": {c["task"]: c["float32_checks"] for c in certs},
        "tasks": per_task, "seconds": time.time() - t_start,
        "actor_parameters": int(sum(p.numel() for p in actor.parameters())),
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=1, default=_json_default), encoding="utf-8")
    print(f"\nSaved {out_dir / 'result.json'}; guarantee holds: {holds}", flush=True)
    return result


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


# ---------------------------------------------------------------------------------------------------------------------
# Two-task scan: task 2 trained separately inside every candidate of task 1


def run_scan(seq_name: str, seq: dict, strategy: Strategy, seed: int, out_dir: Path, outputs_root: Path,
             max_candidates: int | None = None, part: tuple[int, int] = (0, 1)) -> dict:
    """Train task 2 inside each of task 1's candidates (fixed region), from the same start and seeds. ``part`` = (i, n)
    trains only the candidates whose index is i mod n (the candidates are rebuilt identically in every part)."""
    torch.set_num_threads(1)
    horizon = int(seq["max_episode_steps"])
    gamma = task_discount(seq, horizon)
    tasks = seq["tasks"][:2]
    cert_cfg = certified_settings(seq)
    delta = float(cert_cfg["confidence_delta"])
    true = [true_task(t, seq, gamma) for t in tasks]
    res = load_task1(seq, seed, outputs_root, seq_name)
    actor = res["actor"]
    theta32 = [p.detach().clone() for p in actor.parameters()]
    theta = [t.double() for t in theta32]
    counts = _counts_from_log(res["training_data"], tasks[0], int(seq["ppo_first"]["rollout_steps"]),
                              out_dir / "_log.pt")
    cmodel = confidence_model(counts, gamma, delta)
    clive = (~cmodel["terminal"]).nonzero()[:, 0]
    cx = state_inputs(cmodel, clive, float(tasks[0]["task_num"]))
    guaranteed = float(cert_cfg["retain_fraction"]) * point_certificate(cmodel, clive, cx, theta, horizon, cert_cfg)
    buffer = None
    gamma_train = float(ppo_config(seq["ppo_later"], seq, horizon, seed=0).gamma)
    if strategy.needs_lookahead:
        buffer = collect_lookahead_buffer(actor, _task_env(seq, tasks[1], horizon, bool(seq["train_shaped"])),
                                          int(strategy.lookahead["transitions"]), seed=7_000_000 + 1000 * seed,
                                          temperature=float(strategy.lookahead.get("temperature", 1.0)))
    importances, _ = compute_importances(strategy, theta, res, buffer, gamma_train, seed, 0, strategy.constructions)
    checks = [{"model": cmodel, "live": clive, "x": cx, "guaranteed": guaranteed}]
    built = build_candidates(theta, {**checks[0]}, strategy.constructions, importances, None, checks, horizon,
                             cert_cfg, seed, exact=(true[0]["model"], true[0]["live"], true[0]["x"]))
    cands = built["candidates"]
    if max_candidates and len(cands) > max_candidates:  # evenly spaced, always keeping the last (largest)
        keep = sorted(set(np.linspace(0, len(cands) - 1, max_candidates).round().astype(int).tolist()))
        cands = [cands[k] for k in keep]
    oracle = oracle_gradient(actor, true[1], horizon)
    relevant = [~f for f in _free_parameters(theta, cx)]
    rows = []
    for k, c in enumerate(cands):
        if k % part[1] != part[0]:
            continue
        torch.manual_seed(1000 * seed + 1)
        _, critic0 = build_actor_critic(obs_dim=3, hidden=int(seq["hidden"]), activation=str(seq["activation"]))
        cfg = ppo_config(seq["ppo_later"], seq, horizon, seed=1000 * seed + 1)
        if buffer is not None and bool(strategy.lookahead.get("charge_to_ppo_budget", True)):
            cfg = dataclasses.replace(cfg, total_timesteps=int(cfg.total_timesteps) - int(buffer["transitions"]))
        t0 = time.time()
        out = train_task(_task_env(seq, tasks[1], horizon, bool(seq["train_shaped"])),
                         _task_env(seq, tasks[1], horizon, False), cfg, actor, critic0, boxes=[(c.lower, c.upper)],
                         rule="largest", track_si=False)
        lo, up = [t.double() for t in c.lower], [t.double() for t in c.upper]
        g1, s1 = policy_returns(out["actor"], true[0], horizon, 1.0)
        g2, s2 = policy_returns(out["actor"], true[1], horizon, 1.0)
        row = {k2: v for k2, v in c.meta.items() if isinstance(v, (int, float, str, bool, type(None)))}
        row.update(index=k, task1_greedy=g1, task1_sampled=s1, task2_greedy=g2, task2_sampled=s2,
                   guaranteed=guaranteed, ppo_seconds=time.time() - t0,
                   oracle_next_task_linear_gain=linear_gain(theta, lo, up, oracle, float(cert_cfg["max_width"]) / 2),
                   **{f"projection_{k2}": v for k2, v in out["projection"].items()
                      if isinstance(v, (int, float, bool))})
        for (source, kind), (scores, direction) in importances.items():
            row[f"weighted_size_{source}_{kind}"] = weighted_size(theta, lo, up, scores, relevant,
                                                                  float(cert_cfg["max_width"]), direction)
        rows.append(row)
        print(f"[scan] candidate {k} ({row['label']} {row['kind']}@{row['search_step']}, gm-width "
              f"{row['geometric_mean_width']:.3f}): task 2 {g2:.4f}, task 1 {g1:.4f} >= {guaranteed:.4f}", flush=True)
    result = {"sequence": seq_name, "seed": seed, "strategy": strategy.name, "guaranteed_task1": guaranteed,
              "part": list(part), "candidates": len(cands), "attempts": built["attempts"], "rows": rows,
              "lookahead_transitions": 0 if buffer is None else int(buffer["transitions"]),
              "guarantee_holds": all(r["task1_greedy"] >= guaranteed - 1e-9 for r in rows)}
    name = "scan.json" if part == (0, 1) else f"scan_part{part[0]}of{part[1]}.json"
    (out_dir / name).write_text(json.dumps(result, indent=1, default=_json_default), encoding="utf-8")
    print(f"Saved {out_dir / name}", flush=True)
    return result


# ---------------------------------------------------------------------------------------------------------------------


def _parse_overrides(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, value = item.split("=", 1)
        out[key] = yaml.safe_load(value)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Certified continual learning with adaptation-aware LIDs.")
    parser.add_argument("--sequence", default="slippery_5x5_sequence")
    parser.add_argument("--sequences-file", type=Path, default=default_sequences_file())
    parser.add_argument("--strategies-file", type=Path, default=default_strategies_file())
    parser.add_argument("--strategy", default="maxlid")
    parser.add_argument("--set", nargs="*", default=[], help="Overrides: construction fields (fraction=0.2, lam=1, "
                        "checkpoint_every=300, ...), lookahead transitions/si_steps/si_lr, selection.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--outputs-root", type=Path, default=runs_root())
    parser.add_argument("--prepare-task1", action="store_true", help="Train and cache task 1 for this seed.")
    parser.add_argument("--scan", action="store_true", help="Two-task scan: task 2 inside each task-1 candidate.")
    parser.add_argument("--scan-max-candidates", type=int, default=None)
    parser.add_argument("--scan-part", default="0/1", help="i/n: train only the candidates with index i mod n.")
    parser.add_argument("--n-tasks", type=int, default=None, help="Use only the first n tasks of the sequence.")
    parser.add_argument("--total-timesteps-override", type=int, default=None)
    parser.add_argument("--keep-training-data", action="store_true")
    args = parser.parse_args()
    seq = _load_yaml(args.sequences_file)[args.sequence]
    if args.total_timesteps_override is not None:
        for key in ("ppo_first", "ppo_later"):
            seq[key]["total_timesteps"] = args.total_timesteps_override
    if args.prepare_task1:
        prepare_task1(args.sequence, seq, args.seed, args.outputs_root)
        return
    overrides = _parse_overrides(args.set)
    strategy = load_strategy(args.strategy, args.strategies_file, overrides)
    run_name = args.run_name or (args.strategy + "".join(f"_{k}{v}" for k, v in overrides.items()))
    sub = "scan" if args.scan else "runs"
    out_dir = args.outputs_root / args.sequence / RUN_GROUP / sub / run_name / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    part = tuple(int(v) for v in args.scan_part.split("/"))
    result_name = ("scan.json" if part == (0, 1) else f"scan_part{part[0]}of{part[1]}.json") if args.scan \
        else "result.json"
    if (out_dir / result_name).exists():
        raise FileExistsError(f"{out_dir / result_name} already exists; refusing to overwrite it.")
    (out_dir / ("settings.yaml" if not args.scan else f"settings_part{part[0]}of{part[1]}.yaml")).write_text(yaml.safe_dump(
        {"sequence": seq, "strategy": {**dataclasses.asdict(strategy)}, "overrides": overrides}, sort_keys=False),
        encoding="utf-8")
    if args.scan:
        run_scan(args.sequence, seq, strategy, args.seed, out_dir, args.outputs_root, args.scan_max_candidates,
                 part=part)
    else:
        run_sequence(args.sequence, seq, strategy, args.seed, out_dir, args.outputs_root,
                     keep_training_data=args.keep_training_data, n_tasks=args.n_tasks)


if __name__ == "__main__":
    main()
