"""Certified continual learning on a sequence of FrozenLake tasks: PPO-PGD inside intersected certified orthotopes.

Tasks 1..K share one ReLU MLP actor on (row, col, task id). For each task j in turn:
1. PPO trains on task j, starting from theta_{j-1}, and projects the actor onto C_{j-1} = B_1 ∩ ... ∩ B_{j-1} after
   every gradient step (PGD; a box projection is a clamp). Task 1 trains unconstrained from a random initialisation.
2. The transitions PPO collected on task j give a confidence set for task j's MDP (``task_models.confidence_model``):
   simultaneous intervals on every transition probability and reward, holding with probability >= 1 - delta.
3. Task j's guaranteed return is LB_j = rho * (certified lower value of theta_j's greedy policy over that set).
4. The certified box B_j is grown around theta_j inside C_{j-1} (``adapt_certified.certify_source`` with ``outer``):
   every greedy policy in B_j earns at least LB_j on task j under every MDP of the set. C_j = C_{j-1} ∩ B_j = B_j.
Every later actor theta_j, ..., theta_K lies in C_j, so with probability at least 1 - K * delta (union bound over the
tasks' confidence sets) every task i keeps an expected discounted return of at least LB_i after every later task.

``--policy greedy`` (default) certifies the greedy policy argmax f_theta: the box keeps theta_j's greedy actions
(retain_fraction 1). ``--policy sampled`` certifies the stochastic policy softmax(f_theta / temperature) instead: interval
bounds give per-cell action-probability intervals over the box, and the certificate is the robust value over them and
over the confidence set. That certificate is continuous in the box, so the guarantee must sit below theta_j's own
certified value (retain_fraction < 1, settings ``certified_sampled``) for the box to have any width.

The returns reported are exact: the deployed float32 actor's greedy and sampled policies evaluated on each task's true
model (``returns`` is the certified policy's). The true models also check every certificate (``true_*``) and whether
each confidence set contains its true MDP.

``--box-weighting fisher`` (opt-in; the default is the unweighted search) weights the box search's log-volume objective
per parameter by (F_p + eps)^(-power), F the exact Fisher diagonal of theta_j's policy under task j's training states and
eps = floor * median F (``adapt_certified.state_distribution_fisher`` / ``fisher_box_weights``): the box then prefers to
grow along parameters task j's policy is insensitive to. Every box is still certified exactly, so the guarantee is the
same; only the box's shape changes.

``--box-growth icn`` (opt-in; the default ``volume`` is the log-volume growth above) builds each task's box with
InterContiNet's region search instead (Wolczyk et al., 2022, arXiv:2206.07996; ``adapt_certified._shrink_box_icn``): a
symmetric box theta_j +- eps starting at the largest radii that fit inside C_{j-1}, shrunk by minimising the
interval-bound worst-case cross-entropy of theta_j's greedy actions until it passes the exact certificate. The
guarantee is the same, since every box must pass the same check; regions record their zero-width parameters.

``--certificate-model exact`` (opt-in) certifies every task against its true MDP instead of the confidence set: the
known-dynamics setting, where the guarantee holds with probability 1 but the learner's MDP is not unknown any more.
``--guarantee-targets t1,...,tK`` (opt-in) sets task j's guarantee to the absolute target t_j, capped at what the
default would guarantee (retain_fraction times the certified value of theta_j): a target below it relaxes the
guarantee and frees room for later tasks; a target above it cannot be certified and is capped (recorded per task).
``--extra-transitions N`` (opt-in) rolls out the trained actor's sampled policy for N more environment steps after
PPO on task j and adds them to the training transitions behind task j's confidence set (``rollout_counts``): more data
tightens the set, and so the certified lower value of theta_j, without changing training. A box search that finds
no certified box retries from smaller initial boxes and, failing that, certifies the point theta
(``certify_with_fallback``); searches that succeed are unchanged.

``--mode unconstrained`` runs the same sequence without boxes (plain sequential PPO fine-tuning), as a reference.
``--mode ewc`` is the EWC baseline: task 1 trains with plain PPO, and every later task adds the penalty
(lambda / 2) sum_k sum_p F_k,p (theta_p - theta*_k,p)^2 over all earlier tasks k (``utils.ewc_ppo``), with each task's
Fisher diagonal estimated from its own training states.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from purl.shared.adaptation_utils import load_yaml as _load_yaml
# The generic certification code lives in purl/certified_crl (the reusable package). It is imported here
# under the names this module always had, so existing imports from this module keep working.
from purl.certified_crl.bounds import greedy_allowed, probability_bounds  # noqa: F401
from purl.certified_crl.box_search import (  # noqa: F401
    certify_source,
    certify_with_fallback,
    fisher_box_weights,
    state_distribution_fisher,
)
from purl.certified_crl.networks import check_actor as _check_actor  # noqa: F401
from purl.certified_crl.networks import float32_deployment_check, forward  # noqa: F401
from purl.certified_crl.tabular import (  # noqa: F401
    box_certificate,
    exact_return,
    greedy_certificate,
    point_certificate,
    sampled_certificate,
)
from purl.frozenlake.core.methods.adapt_certified import (
    state_inputs,
    tabular_model,
)
from purl.frozenlake.core.methods.source_train import (
    build_actor_critic,
    make_env_from_layout,
    task_discount,
    training_gamma,
)
from purl.frozenlake.core.methods.task_models import (
    confidence_model,
    transition_counts,
)
from purl.frozenlake.core.orchestration.run_paths import runs_root, purl_settings_root
from purl.shared.ewc_ppo import EWCPPOConfig, compute_ewc_state, ewc_ppo_train
from purl.shared.ppo_utils import PPOConfig, ppo_train


def default_sequences_file() -> Path:
    return purl_settings_root() / "continual" / "sequences.yaml"


def ppo_config(ppo: dict, env_cfg: dict, horizon: int, seed: int) -> PPOConfig:
    gamma = task_discount(env_cfg, horizon)
    return PPOConfig(
        seed=seed,
        total_timesteps=int(ppo["total_timesteps"]),
        eval_episodes=int(ppo["eval_episodes"]),
        rollout_steps=int(ppo["rollout_steps"]),
        update_epochs=int(ppo["update_epochs"]),
        minibatch_size=int(ppo["minibatch_size"]),
        gamma=training_gamma(ppo, env_cfg, horizon),
        eval_gamma=gamma,
        gae_lambda=float(ppo["gae_lambda"]),
        clip_coef=float(ppo["clip_coef"]),
        ent_coef=float(ppo["ent_coef"]),
        vf_coef=float(ppo["vf_coef"]),
        lr=float(ppo["lr"]),
        max_grad_norm=float(ppo["max_grad_norm"]),
        device="cpu",
    )


def true_task(task: dict, seq: dict, gamma: float) -> dict:
    """Exact model of a task with its live cells and the actor's inputs there."""
    model = tabular_model(task["map"], float(seq["success_rate"]) if seq.get("is_slippery") else None, gamma=gamma)
    live = (~model["terminal"]).nonzero()[:, 0]
    return {"model": model, "live": live, "x": state_inputs(model, live, float(task["task_num"]))}


def training_start_distribution(seq: dict, j: int) -> np.ndarray | None:
    """Reset distribution of task j's TRAINING environment, or None (FrozenLake's own: the map's S cell).

    With `other_start_mass: p > 0` in the sequence, task j starts at its own S cell with probability 1 - p and at each
    other task's S cell with probability p / (K - 1). Evaluation, optima and certificates keep the single start of
    task j; the four_rooms_cover sequences make the goal unreachable from the other starts, so those episodes return 0
    under every policy and the mixed-start return is (1 - p) times the own-start return."""
    p = float(seq.get("other_start_mass", 0.0))
    if p <= 0.0:
        return None
    tasks = seq["tasks"]
    starts = ["".join(t["map"]).index("S") for t in tasks]
    if not 0.0 < p < 1.0 or len(set(starts)) != len(starts):
        raise ValueError("other_start_mass needs 0 < p < 1 and a different S cell for every task.")
    dist = np.zeros(len("".join(tasks[j]["map"])))
    for i, s in enumerate(starts):
        dist[s] += (1.0 - p) if i == j else p / (len(tasks) - 1)
    return dist


def policy_returns(actor: torch.nn.Sequential, task: dict, horizon: int, temperature: float) -> tuple[float, float]:
    """Exact expected discounted returns of the float32 actor's greedy policy and of its policy sampled at the
    temperature, on a task's true model."""
    with torch.no_grad():
        logits = actor(task["x"].float())
    greedy = exact_return(task["model"], torch.nn.functional.one_hot(logits.argmax(-1), 4).double(), task["live"],
                          horizon)
    sampled = exact_return(task["model"], torch.softmax(logits / temperature, -1).double(), task["live"], horizon)
    return greedy, sampled


def rollout_counts(actor: torch.nn.Sequential, task: dict, task_num: float, horizon: int, n_transitions: int,
                   seed: int, temperature: float = 1.0, batch: int = 65_536) -> dict:
    """Transition counts of `n_transitions` extra environment steps of the trained actor's sampled policy
    softmax(f_theta / temperature), the behaviour policy PPO itself collects data with, in the same format as
    ``task_models.transition_counts`` (cells, then the pooled HOLE and GOAL; reward 1 on reaching the goal).

    Episodes start in S and end at a hole, at the goal or after `horizon` steps, as in the environment. Next states are
    drawn from the task's true kernel, which is FrozenLake's own transition table (``tabular_model`` reads
    ``env.unwrapped.P``), so this is the environment's transition distribution, vectorised over `batch` parallel
    episodes; the learner still sees only the sampled transitions. Unlike the PPO log, the transition at a time-limit
    truncation is kept: its next state is known here."""
    model = task["model"]
    nrow, ncol = model["nrow"], model["ncol"]
    n_cells = nrow * ncol
    hole, goal = n_cells, n_cells + 1
    terminal = model["terminal"].numpy()
    cells = np.arange(n_cells)
    is_goal = cells == model["goal"]
    pooled = np.where(terminal & is_goal, goal, np.where(terminal, hole, cells))
    with torch.no_grad():
        logits = actor(state_inputs(model, torch.arange(n_cells), task_num).float())
    probs = torch.softmax(logits.double() / temperature, -1).numpy()
    act_cdf = np.cumsum(probs, -1)
    next_cdf = np.cumsum(model["P"].numpy(), -1)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7_919_311]))
    n_states = n_cells + 2
    counts = np.zeros(n_states * 4 * n_states, dtype=np.int64)
    state = np.full(batch, model["start"])
    t = np.zeros(batch, dtype=np.int64)
    collected = 0
    while collected < n_transitions:
        take = min(batch, n_transitions - collected)
        s = state[:take]
        a = (rng.random(take)[:, None] > act_cdf[s]).sum(1)
        s2 = (rng.random(take)[:, None] > next_cdf[s, a]).sum(1)
        counts += np.bincount(s * 4 * n_states + a * n_states + pooled[s2], minlength=counts.size)
        t[:take] += 1
        done = terminal[s2] | (t[:take] >= horizon)
        state[:take] = np.where(done, model["start"], s2)
        t[:take] = np.where(done, 0, t[:take])
        collected += take
    n = counts.reshape(n_states, 4, n_states).astype(np.float64)
    r_sum = np.zeros_like(n)
    r_sum[:, :, goal] = n[:, :, goal]
    observed = np.zeros(n_states, dtype=bool)
    observed[:n_cells] = n[:n_cells].sum((1, 2)) > 0
    return {"n": torch.tensor(n), "r_sum": torch.tensor(r_sum), "start": int(model["start"]),
            "observed": torch.tensor(observed), "nrow": nrow, "ncol": ncol, "transitions": int(n.sum()), "dropped": 0}


def merge_counts(a: dict, b: dict) -> dict:
    """Pooled transition counts of two logs of the same task (same start cell)."""
    if a["start"] != b["start"] or (a["nrow"], a["ncol"]) != (b["nrow"], b["ncol"]):
        raise ValueError("merge_counts: the logs come from different tasks.")
    return {**a, "n": a["n"] + b["n"], "r_sum": a["r_sum"] + b["r_sum"], "observed": a["observed"] | b["observed"],
            "transitions": a["transitions"] + b["transitions"], "dropped": a["dropped"] + b["dropped"]}


def confidence_contains_truth(cmodel: dict, true: dict, map_: list[str]) -> dict:
    """Does the confidence set contain the true MDP? Checked on every non-terminal cell of the set, with the true
    next-state distribution pooled as the set pools it (holes into HOLE, the goal into GOAL)."""
    P_true, R_true = true["model"]["P"], true["model"]["reward"]
    cells = "".join(map_)
    n_cells = len(cells)
    hole, goal = n_cells, n_cells + 1
    pool = torch.zeros(n_cells, n_cells + 2, dtype=torch.float64)
    for c, ch in enumerate(cells):
        pool[c, hole if ch == "H" else goal if ch == "G" else c] = 1.0
    live = (~cmodel["terminal"]).nonzero()[:, 0]
    p = torch.einsum("sap,pq->saq", P_true[live], pool)
    r_next = torch.zeros(n_cells + 2, dtype=torch.float64)
    r_next[goal] = 1.0  # FrozenLake pays 1 exactly on entering the goal
    tol = 1e-12
    p_ok = bool(((p >= cmodel["P_lo"][live] - tol) & (p <= cmodel["P_hi"][live] + tol)).all())
    r_ok = bool((cmodel["R_lo"][live] <= r_next + tol).all())
    assert torch.allclose((p * r_next).sum(-1), R_true[live])
    return {"transitions_inside": p_ok, "rewards_inside": r_ok, "contains_true_mdp": p_ok and r_ok}


def run_sequence(seq_name: str, seq: dict, seed: int, mode: str, out_dir: Path, policy: str = "greedy",
                 actor_hidden: int | None = None, critic_protocol: str = "fresh", record_curves: bool = False) -> dict:
    """`actor_hidden` sets the actor's hidden width alone (default: the sequence's `hidden`); every task's fresh critic
    keeps the sequence's width, as in the baselines' parameter-matched runs.
    `critic_protocol`: "fresh" (default) gives every task a new critic built under torch.manual_seed(1000 * seed + j);
    "persistent" keeps ONE critic for the whole sequence: task 1's fresh critic, then each task warm-starts from the
    critic trained through the previous task (the task id is a critic input). Task 1 is identical under both."""
    if critic_protocol not in ("fresh", "persistent"):
        raise ValueError(f"Unknown critic_protocol {critic_protocol!r}; expected 'fresh' or 'persistent'.")
    shared_critic = None  # persistent protocol: the critic trained through the previous task
    # record_curves: exact returns on every task of the actor snapshots PPO keeps at its periodic evaluations (every 10
    # rollouts, as the baselines' curves); snapshots are copies taken after each evaluation and draw no random numbers,
    # so training is unchanged. Same format as continual_baselines: curves[task (1-based), step within task, greedy, sampled].
    curves: dict = {"task": [], "step": [], "greedy": [], "sampled": []}
    torch.set_num_threads(1)
    horizon = int(seq["max_episode_steps"])
    gamma = task_discount(seq, horizon)
    dyn = {"is_slippery": bool(seq.get("is_slippery", False)), "success_rate": float(seq.get("success_rate", 1 / 3))}
    tasks = seq["tasks"]
    K = len(tasks)
    cert_cfg = {"box_weighting": "uniform", "fisher_power": 1.0, "fisher_floor": 1.0,
                "certificate_model": "confidence", "guarantee_targets": None, "extra_transitions": 0,
                "box_growth": "volume", "icn_init_logit": 6.9, "icn_bisect_steps": 30,
                **seq["certified"],
                "policy": policy, "temperature": 1.0, "guaranteed_source_reward": None}
    if cert_cfg["box_weighting"] not in ("uniform", "fisher"):
        raise ValueError(f"Unknown box_weighting {cert_cfg['box_weighting']!r}; expected 'uniform' or 'fisher'.")
    if cert_cfg["box_growth"] not in ("volume", "icn"):
        raise ValueError(f"Unknown box_growth {cert_cfg['box_growth']!r}; expected 'volume' or 'icn'.")
    if cert_cfg["box_growth"] == "icn" and cert_cfg["box_weighting"] != "uniform":
        raise ValueError("box_growth 'icn' does not combine with box_weighting 'fisher'.")
    if cert_cfg["certificate_model"] not in ("confidence", "exact"):
        raise ValueError(f"Unknown certificate_model {cert_cfg['certificate_model']!r}.")
    if cert_cfg["guarantee_targets"] is not None and len(cert_cfg["guarantee_targets"]) != len(tasks):
        raise ValueError("guarantee_targets needs one target per task.")
    if policy == "sampled":
        cert_cfg.update(seq["certified_sampled"])
    tau = float(cert_cfg["temperature"])
    delta = float(cert_cfg["confidence_delta"])
    true = [true_task(t, seq, gamma) for t in tasks]

    torch.manual_seed(seed)
    actor_width = int(seq["hidden"]) if actor_hidden is None else int(actor_hidden)
    actor, _ = build_actor_critic(obs_dim=3, hidden=actor_width, activation=str(seq["activation"]))
    _check_actor(actor)
    box32 = None  # current region C_j as float32 (lower, upper); None = unconstrained
    # returns[i, j]: task i after training on task j (every i, also i > j), greedy and sampled at the temperature
    returns_greedy, returns_sampled = np.full((K, K), np.nan), np.full((K, K), np.nan)
    returns = returns_greedy if policy == "greedy" else returns_sampled  # the certified policy's
    per_task: list[dict] = []
    certs: list[dict] = []  # per certified task: confidence model, live cells, inputs, guaranteed return
    ewc_states: list = []  # mode ewc: Fisher diagonal and anchor weights of every earlier task
    t_start = time.time()
    for j, task in enumerate(tasks):
        task_dir = out_dir / f"task{j + 1}"
        task_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n===== {seq_name} seed {seed} [{mode}]: task {j + 1}/{K} ({task['name']}, id {task['task_num']}) =====",
              flush=True)
        env_kw = dict(task_num=float(task["task_num"]), **dyn)
        start_dist = training_start_distribution(seq, j)
        train_kw = env_kw if start_dist is None else dict(env_kw, start_dist=start_dist)
        train_env = make_env_from_layout(task["map"], horizon, shaped=bool(seq["train_shaped"]), **train_kw)
        eval_env = make_env_from_layout(task["map"], horizon, shaped=False, **env_kw)
        torch.manual_seed(1000 * seed + j)
        _, critic0 = build_actor_critic(obs_dim=3, hidden=int(seq["hidden"]), activation=str(seq["activation"]))
        if critic_protocol == "persistent" and shared_critic is not None:
            critic0 = shared_critic  # warm start from the previous task's trained critic (ppo_train copies it)
        cfg = ppo_config(seq["ppo_first"] if j == 0 else seq["ppo_later"], seq, horizon, seed=1000 * seed + j)
        t0 = time.time()
        if mode == "ewc" and ewc_states:
            ewc_cfg = EWCPPOConfig(**dataclasses.asdict(cfg), ewc_lambda=float(seq["ewc"]["ewc_lambda"]),
                                   ewc_apply_to_critic=False)
            actor, trained_critic, data = ewc_ppo_train(  # type: ignore[misc]
                train_env, ewc_cfg, ewc_states=ewc_states, actor_warm_start=actor, critic_warm_start=critic0,
                early_stop_eval_env=eval_env, return_training_data=True,
            )
        else:
            out = ppo_train(  # type: ignore[misc]
                train_env, cfg, actor_warm_start=actor, critic_warm_start=critic0,
                actor_param_bounds_l=None if box32 is None else box32[0],
                actor_param_bounds_u=None if box32 is None else box32[1],
                early_stop_eval_env=eval_env, return_training_data=True,
                track_eval_params=record_curves, return_eval_checkpoint_records=record_curves,
            )
            actor, trained_critic, data = out[:3]
            if record_curves:
                snapshot = copy.deepcopy(actor)
                for rec_ in out[3]:
                    if rec_["eval_phase"] != "periodic":
                        continue
                    snapshot.load_state_dict({k: v for k, v in rec_["params"].items() if k != "log_std"})
                    g_s = [policy_returns(snapshot, true[i], horizon, tau) for i in range(K)]
                    curves["task"].append(j + 1)
                    curves["step"].append(int(rec_["timestep"]))
                    curves["greedy"].append([g for g, _ in g_s])
                    curves["sampled"].append([s for _, s in g_s])
        ppo_seconds = time.time() - t0
        shared_critic = trained_critic
        if mode == "ewc":
            ewc_states.append(compute_ewc_state(actor, np.asarray(data["states"], dtype=np.float32),
                                                fisher_sample_size=int(seq["ewc"]["fisher_sample_size"]),
                                                seed=1000 * seed + j))
        torch.save(actor.state_dict(), task_dir / "actor.pt")
        torch.save(data, task_dir / "training_data.pt")
        rec: dict = {"task": j + 1, "name": task["name"], "task_num": float(task["task_num"]),
                     "ppo_steps": int(len(data["states"])), "ppo_seconds": ppo_seconds}
        if box32 is not None:
            rec["actor_inside_region"] = all(bool(((p.detach() >= l) & (p.detach() <= u)).all())
                                             for p, l, u in zip(actor.parameters(), *box32))
        for i in range(K):
            returns_greedy[i, j], returns_sampled[i, j] = policy_returns(actor, true[i], horizon, tau)
        for name, R in (("greedy", returns_greedy), (f"sampled (tau {tau:g})", returns_sampled)):
            print("Exact {} returns after task {}: {}".format(
                name, j + 1, ", ".join(f"T{i + 1} {R[i, j]:.4f}" for i in range(K))), flush=True)

        # Earlier tasks' greedy guarantees at the new actor: float32 greedy actions inside each task's certified sets.
        for i, c in enumerate(certs):
            if box32 is not None and c["guaranteed"] > 0 and policy == "greedy":
                allowed = greedy_allowed(*([t.double() for t in b] for b in box32), c["x"], pad=cert_cfg["pad"])
                check = float32_deployment_check(actor, allowed, c["x"])
                c["float32_checks"].append({"after_task": j + 1, **check})

        # Confidence set of task j from its training transitions, and the certified lower value of theta_j.
        counts = transition_counts(task_dir / "training_data.pt", len(task["map"]), len(task["map"][0]),
                                   int(cfg.rollout_steps))
        if start_dist is not None:  # mixed training starts: the certified start is task j's own S, not the modal one
            counts["start"] = int(true[j]["model"]["start"])
        training_transitions = int(counts["transitions"])
        extra = int(cert_cfg["extra_transitions"])
        if extra > 0:  # extra rollouts of the trained policy, used only for task j's confidence set
            counts = merge_counts(counts, rollout_counts(actor, true[j], float(task["task_num"]), horizon, extra,
                                                         seed=1000 * seed + j))
        cmodel = confidence_model(counts, gamma, delta)
        clive = (~cmodel["terminal"]).nonzero()[:, 0]
        cx = state_inputs(cmodel, clive, float(task["task_num"]))
        theta = [p.detach().double() for p in actor.parameters()]
        own_lb = point_certificate(cmodel, clive, cx, theta, horizon, cert_cfg)
        containment = confidence_contains_truth(cmodel, true[j], task["map"])
        rec.update(transitions=int(counts["transitions"]), training_transitions=training_transitions,
                   extra_transitions=extra, observed_cells=int(len(clive)),
                   confidence_delta=delta, confidence_log_term=float(cmodel["log_term"]),
                   confidence_lower_value_at_theta=own_lb, true_return_at_theta=float(returns[j, j]), **containment)
        print(f"Confidence set (delta {delta}): {counts['transitions']} transitions, {len(clive)} observed cells; "
              f"certified {policy} lower value of theta_{j + 1} {own_lb:.4f} vs exact {returns[j, j]:.4f}; "
              f"contains the true MDP: {containment['contains_true_mdp']}", flush=True)

        # The model the certificate is computed under: the confidence set (default) or the true MDP.
        if cert_cfg["certificate_model"] == "exact":
            mcert, mlive, mx = true[j]["model"], true[j]["live"], true[j]["x"]
            own_cert = point_certificate(mcert, mlive, mx, theta, horizon, cert_cfg)
        else:
            mcert, mlive, mx, own_cert = cmodel, clive, cx, own_lb

        if mode == "certified":
            guaranteed = float(cert_cfg["retain_fraction"]) * own_cert
            task_cfg = cert_cfg
            if cert_cfg["guarantee_targets"] is not None:
                requested = float(cert_cfg["guarantee_targets"][j])
                rec["guarantee_target"] = {"requested": requested, "certifiable": guaranteed,
                                           "applied": min(requested, guaranteed), "capped": requested > guaranteed}
                guaranteed = min(requested, guaranteed)
                task_cfg = {**cert_cfg, "guaranteed_source_reward": guaranteed}
                print(f"Task {j + 1}: guarantee target {requested:.4f}, certifiable {rec['guarantee_target']['certifiable']:.4f}"
                      f" -> guaranteed {guaranteed:.4f}", flush=True)
            if guaranteed > 0:
                outer = None if box32 is None else tuple([t.double() for t in b] for b in box32)
                weights = None
                if cert_cfg["box_weighting"] == "fisher":
                    fisher = state_distribution_fisher(theta, torch.as_tensor(np.asarray(data["states"])))
                    weights = fisher_box_weights(fisher, cert_cfg["fisher_power"], cert_cfg["fisher_floor"])
                    flat_f = torch.cat([f.reshape(-1) for f in fisher])
                    flat_w = torch.cat([w.reshape(-1) for w in weights])
                    rec["box_weights"] = {"fisher_median": float(flat_f.median()), "fisher_max": float(flat_f.max()),
                                          "weight_max_over_min": float(flat_w.max() / flat_w.min())}
                out = certify_with_fallback(theta, mcert, mlive, mx, horizon, task_cfg,
                                            exact=(true[j]["model"], true[j]["live"], true[j]["x"]), outer=outer,
                                            weights=weights)
                new_box = (out["lower32"], out["upper32"])
                if box32 is not None:  # explicit intersection; the search already kept B_j inside C_{j-1}
                    new_box = ([torch.maximum(a, b) for a, b in zip(new_box[0], box32[0])],
                               [torch.minimum(a, b) for a, b in zip(new_box[1], box32[1])])
                box32 = new_box
                guaranteed = float(out["target_reward"])
                rec["certificate"] = {k: v for k, v in out["certificate"].items()
                                      if isinstance(v, (int, float, str, bool))}
            else:
                print(f"Task {j + 1}: certified lower value 0, nothing to retain; the region is unchanged.")
            certs.append({"task": j + 1, "model": mcert, "live": mlive, "x": mx, "guaranteed": max(guaranteed, 0.0),
                          "float32_checks": []})
            # Re-certify every task so far on the new region, under its confidence set and under its true model.
            widths = torch.cat([(u - l).flatten().double() for l, u in zip(*box32)]) if box32 is not None else None
            rec["region"] = None if widths is None else {
                "geometric_mean_width": float(widths.clamp_min(1e-300).log().mean().exp()),
                "median_width": float(widths.median()), "min_width": float(widths.min()),
                "unbounded": int(torch.isinf(widths).sum()), "zero_width": int((widths == 0).sum())}
            rec["region_certificates"] = []
            for i, c in enumerate(certs):
                if box32 is None or c["guaranteed"] <= 0:
                    continue
                conf_value = box_certificate(c["model"], c["live"], c["x"], box32, horizon, cert_cfg)
                true_value = box_certificate(true[i]["model"], true[i]["live"], true[i]["x"], box32, horizon, cert_cfg)
                rec["region_certificates"].append({"task": i + 1, "guaranteed": c["guaranteed"],
                                                   "confidence_set_value": conf_value, "true_model_value": true_value})
                if conf_value < c["guaranteed"] - 1e-12:
                    raise RuntimeError(f"Region C_{j + 1} fails task {i + 1}'s certificate.")
                print(f"Region C_{j + 1}, task {i + 1}: certified {conf_value:.4f} >= guaranteed {c['guaranteed']:.4f} "
                      f"(true-model robust value {true_value:.4f})", flush=True)
            if box32 is not None:
                print(f"Region C_{j + 1}: geometric-mean width {rec['region']['geometric_mean_width']:.4f}, "
                      f"median {rec['region']['median_width']:.4f}, min {rec['region']['min_width']:.2e}", flush=True)
        per_task.append(rec)
        torch.save({"box": box32}, task_dir / "region.pt")

    guaranteed = [c["guaranteed"] for c in certs] if mode == "certified" else [None] * K
    holds = None
    if mode == "certified":
        holds = all(returns[i, j] >= guaranteed[i] - 1e-9 for i in range(K) for j in range(i, K))
    result = {
        "sequence": seq_name, "seed": seed, "mode": mode, "policy": policy, "temperature": tau,
        "retain_fraction": float(cert_cfg["retain_fraction"]),
        "box_weighting": {k: cert_cfg[k] for k in ("box_weighting", "fisher_power", "fisher_floor")},
        "box_growth": {k: cert_cfg[k] for k in ("box_growth", "icn_init_logit", "icn_bisect_steps")},
        "certificate_model": cert_cfg["certificate_model"], "guarantee_targets": cert_cfg["guarantee_targets"],
        "extra_transitions": int(cert_cfg["extra_transitions"]),
        "gamma": gamma, "horizon": horizon,
        "success_rate": dyn["success_rate"], "confidence_delta_per_task": delta,
        "joint_confidence": 1.0 if cert_cfg["certificate_model"] == "exact" else 1.0 - K * delta,
        "returns": returns.tolist(), "returns_greedy": returns_greedy.tolist(),
        "returns_sampled": returns_sampled.tolist(), "guaranteed": guaranteed, "guarantee_holds": holds,
        "float32_checks": {c["task"]: c["float32_checks"] for c in certs} if mode == "certified" else None,
        "tasks": per_task, "seconds": time.time() - t_start, "actor_hidden": actor_width,
        "critic_protocol": critic_protocol,
        **({"other_start_mass": float(seq["other_start_mass"])} if "other_start_mass" in seq else {}),
        **({"curves": curves} if record_curves else {}),
        "actor_parameters": int(sum(p.numel() for p in actor.parameters())),
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nSaved {out_dir / 'result.json'}; guarantee holds: {holds}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Certified continual learning over a FrozenLake task sequence.")
    parser.add_argument("--sequence", default="slippery_5x5_sequence")
    parser.add_argument("--sequences-file", type=Path, default=default_sequences_file())
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=["certified", "unconstrained", "ewc"], default="certified")
    parser.add_argument("--record-curves", action="store_true",
                        help="Store learning curves: exact returns on every task at PPO's periodic evaluations.")
    parser.add_argument("--critic-protocol", choices=["fresh", "persistent"], default="fresh",
                        help="fresh: a new critic per task (default); persistent: one critic for the whole sequence.")
    parser.add_argument("--ewc-lambda", type=float, default=None, help="Override ewc.ewc_lambda (mode ewc).")
    parser.add_argument("--policy", choices=["greedy", "sampled"], default="greedy",
                        help="Certify the greedy policy, or the policy sampled at the certified_sampled temperature.")
    parser.add_argument("--temperature", type=float, default=None, help="Override certified_sampled.temperature.")
    parser.add_argument("--retain-fraction", type=float, default=None,
                        help="Override the retain fraction of the chosen policy's certificate.")
    parser.add_argument("--actor-hidden", type=int, default=None,
                        help="Hidden width of the actor only (default: the sequence's hidden); critics keep it.")
    parser.add_argument("--run-name", default=None,
                        help="Output folder under the sequence (default: the mode, plus _sampled_tau<T> if sampled).")
    parser.add_argument("--outputs-root", type=Path, default=runs_root())
    parser.add_argument("--total-timesteps-override", type=int, default=None)
    parser.add_argument("--box-steps-override", type=int, default=None)
    parser.add_argument("--box-weighting", choices=["uniform", "fisher"], default=None,
                        help="Weight the box search per parameter by task j's Fisher (default: unweighted).")
    parser.add_argument("--fisher-power", type=float, default=None, help="w_p = (F_p + eps)^-power (default 1).")
    parser.add_argument("--fisher-floor", type=float, default=None, help="eps = floor * median F (default 1).")
    parser.add_argument("--certificate-model", choices=["confidence", "exact"], default=None,
                        help="Certify against the confidence set (default) or the true MDP (known dynamics).")
    parser.add_argument("--guarantee-targets", default=None,
                        help="Comma-separated absolute guarantee per task, capped at the default guarantee.")
    parser.add_argument("--box-growth", choices=["volume", "icn"], default=None,
                        help="Box search: log-volume growth (default) or InterContiNet's radius shrinking.")
    parser.add_argument("--extra-transitions", type=int, default=None,
                        help="Extra rollout transitions of each trained policy added to its confidence set (default 0).")
    args = parser.parse_args()
    seq = _load_yaml(args.sequences_file)[args.sequence]
    if args.total_timesteps_override is not None:
        for key in ("ppo_first", "ppo_later"):
            seq[key]["total_timesteps"] = args.total_timesteps_override
    if args.box_steps_override is not None:
        seq["certified"]["box_steps"] = args.box_steps_override
    for key, value in (("box_weighting", args.box_weighting), ("fisher_power", args.fisher_power),
                       ("fisher_floor", args.fisher_floor)):
        if value is not None:
            seq["certified"][key] = value
    if args.certificate_model is not None:
        seq["certified"]["certificate_model"] = args.certificate_model
    if args.guarantee_targets is not None:
        seq["certified"]["guarantee_targets"] = [float(t) for t in args.guarantee_targets.split(",")]
    if args.extra_transitions is not None:
        seq["certified"]["extra_transitions"] = args.extra_transitions
    if args.box_growth is not None:
        seq["certified"]["box_growth"] = args.box_growth
    profile = seq["certified"] if args.policy == "greedy" else seq["certified_sampled"]
    if args.temperature is not None:
        seq["certified_sampled"]["temperature"] = args.temperature
    if args.retain_fraction is not None:
        profile["retain_fraction"] = args.retain_fraction
    if args.ewc_lambda is not None:
        seq["ewc"]["ewc_lambda"] = args.ewc_lambda
    run_name = args.run_name or (f"ewc_lambda{float(seq['ewc']['ewc_lambda']):g}" if args.mode == "ewc"
                                 else args.mode if args.policy == "greedy"
                                 else f"{args.mode}_sampled_tau{float(seq['certified_sampled']['temperature']):g}")
    if args.run_name is None and seq["certified"].get("box_weighting", "uniform") == "fisher":
        run_name += (f"_fisher_p{float(seq['certified'].get('fisher_power', 1.0)):g}"
                     f"_f{float(seq['certified'].get('fisher_floor', 1.0)):g}")
    if args.run_name is None and seq["certified"].get("certificate_model", "confidence") == "exact":
        run_name += "_exactmodel"
    if args.run_name is None and seq["certified"].get("guarantee_targets") is not None:
        run_name += "_targets"
    if args.run_name is None and seq["certified"].get("box_growth", "volume") == "icn":
        run_name += "_icn"
    if args.run_name is None and args.critic_protocol == "persistent":
        run_name += "_sharedcritic"
    out_dir = args.outputs_root / args.sequence / run_name / f"seed_{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "settings.yaml").write_text(yaml.safe_dump(seq, sort_keys=False), encoding="utf-8")
    run_sequence(args.sequence, seq, args.seed, args.mode, out_dir, policy=args.policy, actor_hidden=args.actor_hidden,
                 critic_protocol=args.critic_protocol, record_curves=args.record_curves)


if __name__ == "__main__":
    main()
