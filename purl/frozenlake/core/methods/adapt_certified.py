"""Adapt a source policy to the downstream FrozenLake task inside a certified orthotope (PPO-PGD).

The certificate is the submartingale certificate of CertifiedContinualLearning's notebook
``projects/safe_crl/notebooks/certified_reward_retention_frozenlake.ipynb`` with retention fraction rho = 1, specialised
to how this pipeline scores policies: greedily, on deterministic FrozenLake.

For a box Theta of actor parameters, interval bounds through the network give, in every source cell s, the set A(s) of
actions that can be the greedy action for some theta in Theta. The certificate is the robust lower value over those
action sets,

    L_T = 0,    L_t(s) = min_{a in A(s)} [ r(s, a) + L_{t+1}(next(s, a)) ],

which satisfies the submartingale condition for every greedy policy in Theta (also for one that changes between steps).
The box is certified when L_0(s_0) equals the source policy's greedy total reward: every greedy policy in the box then
collects at least the source reward, so the source task cannot degrade.

The box is grown as in the notebook: maximise the box's log-volume with an augmented Lagrangian, check the current box
soundly every few steps, and keep the largest box that passed. The differentiable surrogate asks that, in every cell of
the source policy's certified region, actions outside a target set (moves towards the goal along a shortest path) are
beaten by a target action over the whole box. Only the exact check decides certification.

With ``policy: sampled`` the certificate is instead the notebook's own: for the policy that samples from
softmax(f / temperature), interval bounds give per-cell action-probability intervals, the certificate is the robust lower
value over them, and a box is certified when that value is at least an absolute target (``guaranteed_source_reward``).
The box is the greedy method's certified box, scaled around theta_1 by the largest factor whose sampled certificate
meets the target. Scaling around theta_1 gives nested boxes, so the certificate only falls as the scale grows, and
bisection finds the factor. Growing the box directly against the sampled certificate fails at low temperature: the
certificate drops from about 1 to 0 within a few percent of growth, and its gradient vanishes there. A target of 0
means no box. On slippery maps the certificate is smooth in the box (slips average over actions), so there the box is
grown directly: the augmented Lagrangian maximises log-volume subject to the sampled certificate itself, keeping a
fraction box_margin of the slack between the source policy's own expected return and the target.

On slippery maps the model is a transition matrix and the certificate averages over slips. The box then targets a
guarantee x below the source policy's own greedy reward: the target action sets are the kappa-optimal actions (within
kappa of the source policy's action under its own Q-values), with kappa the largest value whose robust value still meets
x, found by bisection.

When the task's return is discounted (``discount: horizon`` in the task settings, gamma = 1 - 1/T for episode length T),
every backup is r(s, a) + gamma E[L_{t+1}(S')]: the certificate then bounds the expected discounted return
sum_{t < T} gamma^t r_t. The exact and Monte Carlo evaluations use the same gamma, and so does PPO's training.

The certificate can also use a model estimated from the source run's training data (``--dynamics-model counts |
confidence | neural``, see ``task_models``) instead of the exact one. The certificate it claims is then checked against
the exact model too (``true_certified_lower_bound``, ``certificate_holds``): only the confidence set promises that it
holds, with probability at least 1 - delta over the data.

Two rounding issues are handled explicitly. The bounds are padded outwards in float64. PPO trains a float32 network, so
the box is rounded inwards to float32 and certified again, and the adapted actor is checked at its own parameters
against a sound bound on its float32 rounding error.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import os

os.environ["SDL_AUDIODRIVER"] = "dummy"  # disable ALSA warnings on headless servers
import numpy as np
import torch
import yaml
from gymnasium.envs.toy_text.frozen_lake import FrozenLakeEnv

from purl.shared.adaptation_utils import load_yaml as _load_yaml
from purl.frozenlake.core.methods.task_models import estimated_model
from purl.frozenlake.core.methods.source_train import (
    build_actor_critic,
    dynamics_kwargs,
    make_env_from_layout,
    task_discount,
    training_gamma,
)
from purl.frozenlake.core.orchestration.run_paths import (
    default_adapt_certified_settings_file,
    default_adapt_ppo_settings_file,
    default_downstream_envs_file,
    default_outputs_root,
    default_source_envs_file,
    default_train_source_settings_file,
    resolve_default_source_run_dir,
    seed_run_dir,
)
from purl.shared.ppo_utils import PPOConfig, evaluate, ppo_train

# The generic certification code lives in purl/certified_crl (the reusable package). It is imported here
# under the names this module always had, so existing imports from this module keep working.
from purl.certified_crl.bounds import gap_bounds, greedy_allowed, probability_bounds  # noqa: E402, F401
from purl.certified_crl.box_search import (  # noqa: E402, F401
    _icn_growth,
    _shrink_box_icn,
    certify_source,
    fisher_box_weights,
    grow_certified_orthotope,
    grow_sampled_orthotope,
    icn_worst_case_ce,
    scale_box_to_sampled_target,
    state_distribution_fisher,
)
from purl.certified_crl.box_search import grow_box as _grow_box  # noqa: E402, F401
from purl.certified_crl.networks import (  # noqa: E402, F401
    _layers,
    _zero_unused_inputs,
    float32_deployment_check,
    float32_logit_error,
    forward,
    to_float32_box,
)
from purl.certified_crl.networks import check_actor as _check_actor  # noqa: E402, F401
from purl.certified_crl.networks import free_parameters as _free_parameters  # noqa: E402, F401
from purl.certified_crl.tabular import (  # noqa: E402, F401
    backup,
    exact_return,
    greedy_certificate,
    interval_min,
    kappa_action_sets,
    sampled_certificate,
    shortest_distances,
    source_q_values,
    target_action_sets,
)

DEFAULT_CERTIFIED_CFG = {
    "retain_fraction": 1.0,  # rho: certified source reward >= rho * source greedy reward
    "box_steps": 3000,
    "box_lr": 0.02,
    "box_margin": 0.05,  # surrogate keeps this fraction of the source policy's logit margins
    "init_half_width": 1.0e-5,
    "max_width": 10.0,
    "certify_every": 10,
    "pad": 1.0e-10,
    # Stop PPO at the first periodic greedy downstream evaluation with at least this reward (None: train to the end).
    # Every iterate lies in the certified box, so stopping early cannot cost source reward.
    "early_stop_reward_threshold": 1.0,
    # "greedy": certify the greedy policy's source reward (the pipeline's evaluation). "sampled": certify the expected
    # source reward of the policy that samples at `temperature`, against the absolute `guaranteed_source_reward`
    # (default: retain_fraction times the source policy's own expected reward at that temperature).
    "policy": "greedy",
    "temperature": 0.02,
    "guaranteed_source_reward": None,
}


# ---------------------------------------------------------------------------------------------------------------------
# Model, inputs and interval bounds


def tabular_model(env_map: list[str], success_rate: float | None = None, gamma: float = 1.0) -> dict:
    """Exact model of a FrozenLake map. Deterministic (success_rate None): next state, reward and terminal flags.
    Slippery: transition matrix P[s, a, s'] and expected reward r[s, a] instead of the next-state table.
    `gamma` discounts the return that every certificate and exact evaluation on this model bounds or computes."""
    if success_rate is not None:
        return {**_stochastic_model(env_map, float(success_rate)), "gamma": float(gamma)}
    env = FrozenLakeEnv(desc=env_map, is_slippery=False)
    n_states = env.observation_space.n
    nxt = np.zeros((n_states, 4), dtype=np.int64)
    rew = np.zeros((n_states, 4))
    for s in range(n_states):
        for a in range(4):
            outcomes = env.unwrapped.P[s][a]
            if len(outcomes) != 1:
                raise ValueError("adapt_certified supports deterministic FrozenLake maps only (is_slippery=False).")
            _, s_next, reward, _ = outcomes[0]
            nxt[s, a], rew[s, a] = s_next, reward
    cells = "".join(env_map)
    return {
        "next": torch.tensor(nxt),
        "reward": torch.tensor(rew, dtype=torch.float64),
        "terminal": torch.tensor([c in "HG" for c in cells]),
        "start": cells.index("S"),
        "goal": cells.index("G"),
        "nrow": len(env_map),
        "ncol": len(env_map[0]),
        "gamma": float(gamma),
    }


def _stochastic_model(env_map: list[str], success_rate: float) -> dict:
    env = FrozenLakeEnv(desc=env_map, is_slippery=True, success_rate=success_rate)
    n_states = env.observation_space.n
    P = np.zeros((n_states, 4, n_states))
    rew = np.zeros((n_states, 4))
    for s in range(n_states):
        for a in range(4):
            for prob, s_next, reward, _ in env.unwrapped.P[s][a]:
                P[s, a, s_next] += prob
                rew[s, a] += prob * reward
    cells = "".join(env_map)
    return {
        "P": torch.tensor(P, dtype=torch.float64),
        "reward": torch.tensor(rew, dtype=torch.float64),
        "terminal": torch.tensor([c in "HG" for c in cells]),
        "start": cells.index("S"),
        "goal": cells.index("G"),
        "nrow": len(env_map),
        "ncol": len(env_map[0]),
    }


def state_inputs(model: dict, states: torch.Tensor, task_num: float) -> torch.Tensor:
    """Observations exactly as CoordObsWrapper feeds them to the float32 network, held in float64."""
    r, c = states // model["ncol"], states % model["ncol"]
    x = torch.stack([r / (model["nrow"] - 1), c / (model["ncol"] - 1), torch.full(r.shape, float(task_num))], -1)
    return x.float().double()


# ---------------------------------------------------------------------------------------------------------------------
# Certified region of the source policy and the orthotope search


# ---------------------------------------------------------------------------------------------------------------------
# Entry point

_FROM_SETTINGS = object()  # argparse would run `type` on a string default, so the sentinel is not a string


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Downstream adaptation inside a certified orthotope (submartingale certificate, greedy source reward).",
    )
    parser.add_argument("--pipeline", "--layout", type=str, dest="layout", default="diagonal_60x60")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--activation", type=str, choices=["relu"], default="relu")
    parser.add_argument("--source-env-file", type=Path, default=default_source_envs_file())
    parser.add_argument("--downstream-env-file", type=Path, default=default_downstream_envs_file())
    parser.add_argument("--source-settings-file", type=Path, default=default_train_source_settings_file())
    parser.add_argument("--adapt-settings-file", type=Path, default=default_adapt_ppo_settings_file())
    parser.add_argument("--certified-settings-file", type=Path, default=default_adapt_certified_settings_file())
    parser.add_argument("--outputs-root", type=Path, default=default_outputs_root())
    parser.add_argument("--source-run-dir", type=Path, default=None)
    parser.add_argument("--run-subdir", type=str, default="downstream_certified")
    parser.add_argument("--total-timesteps-override", type=int, default=None)
    parser.add_argument(
        "--early-stop-reward-threshold",
        type=lambda v: None if v.lower() == "none" else float(v),
        default=_FROM_SETTINGS,
        help="Override the settings' early-stop reward threshold; 'none' trains for the full budget.",
    )
    parser.add_argument("--policy", choices=["greedy", "sampled"], default=None,
                        help="Override the settings: certify the greedy policy or the policy sampled at --temperature.")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--dynamics-model", choices=["exact", "counts", "confidence", "neural"], default="exact",
                        help="Model of the source task the certificate uses: exact, or estimated from the source "
                             "run's training data (see task_models).")
    parser.add_argument("--confidence-delta", type=float, default=0.05,
                        help="Confidence-set model: failure probability of its simultaneous intervals.")
    parser.add_argument("--guaranteed-source-reward", type=float, default=None,
                        help="Sampled policy: absolute certified lower bound on the expected source reward (0: no box).")
    args = parser.parse_args()
    torch.set_num_threads(1)

    source_cfg = _load_yaml(args.source_env_file)[args.layout]
    downstream_cfg = _load_yaml(args.downstream_env_file)[args.layout]
    source_ppo_cfg = _load_yaml(args.source_settings_file)[args.layout]["ppo"]
    adapt_cfg = _load_yaml(args.adapt_settings_file)[args.layout]
    adapt_ppo_cfg = adapt_cfg["ppo"]
    certified_layout_cfg = _load_yaml(args.certified_settings_file).get(args.layout, {}) or {}
    cert_cfg = {**DEFAULT_CERTIFIED_CFG, **(certified_layout_cfg.get("certified", {}) or {})}
    if args.early_stop_reward_threshold is not _FROM_SETTINGS:
        cert_cfg["early_stop_reward_threshold"] = args.early_stop_reward_threshold
    early_stop_threshold = cert_cfg["early_stop_reward_threshold"]
    for key in ("policy", "temperature", "guaranteed_source_reward"):
        if getattr(args, key) is not None:
            cert_cfg[key] = getattr(args, key)
    policy, tau = str(cert_cfg["policy"]), float(cert_cfg["temperature"])

    source_task_num = float(adapt_cfg.get("source_task_num", 0.0))
    downstream_task_num = float(adapt_cfg.get("downstream_task_num", 1.0))
    warm_critic = bool(adapt_cfg.get("warm_start", {}).get("critic", True))
    train_shaped = bool(adapt_cfg.get("train_shaped", False))
    source_map: list[str] = source_cfg["env1_map"]
    downstream_map: list[str] = downstream_cfg["env2_map"]
    max_episode_steps = int(source_cfg["max_episode_steps"])
    downstream_max_episode_steps = int(downstream_cfg.get("max_episode_steps", max_episode_steps))
    src_gamma, dst_gamma = (task_discount(source_cfg, max_episode_steps),
                            task_discount(downstream_cfg, downstream_max_episode_steps))
    src_dyn, dst_dyn = dynamics_kwargs(source_cfg), dynamics_kwargs(downstream_cfg)

    source_run_dir = (
        args.source_run_dir
        if args.source_run_dir is not None
        else resolve_default_source_run_dir(args.outputs_root, args.layout, args.seed)
    )
    source_env_for_dim = make_env_from_layout(source_map, max_episode_steps, task_num=source_task_num, shaped=False,
                                              **src_dyn)
    obs_dim = int(source_env_for_dim.observation_space.shape[0])  # type: ignore[index]
    source_env_for_dim.close()
    source_actor, source_critic = build_actor_critic(obs_dim=obs_dim, hidden=int(source_ppo_cfg["hidden"]),
                                                     activation=args.activation)
    source_actor.load_state_dict(torch.load(source_run_dir / "actor.pt", map_location="cpu"))
    if warm_critic:
        source_critic.load_state_dict(torch.load(source_run_dir / "critic.pt", map_location="cpu"))
    _check_actor(source_actor)

    # Certificate inputs: the exact source model and every live source cell, with the source task id.
    model = tabular_model(source_map, src_dyn["success_rate"] if src_dyn["is_slippery"] else None, gamma=src_gamma)
    live = (~model["terminal"]).nonzero()[:, 0]
    x = state_inputs(model, live, source_task_num)
    downstream_model = tabular_model(downstream_map, dst_dyn["success_rate"] if dst_dyn["is_slippery"] else None,
                                     gamma=dst_gamma)
    live_d = (~downstream_model["terminal"]).nonzero()[:, 0]
    x_d = state_inputs(downstream_model, live_d, downstream_task_num)
    theta = [p.detach().double() for p in source_actor.parameters()]
    if args.dynamics_model == "exact":
        cmodel, clive, cx = model, live, x
    else:  # certify with a model estimated from the source run's training data; check against the exact model
        cmodel = estimated_model(args.dynamics_model, source_run_dir / "training_data.pt", len(source_map),
                                 len(source_map[0]), int(source_ppo_cfg["rollout_steps"]), src_gamma,
                                 delta=args.confidence_delta, seed=args.seed)
        clive = (~cmodel["terminal"]).nonzero()[:, 0]
        cx = state_inputs(cmodel, clive, source_task_num)
        print(f"Certificate model: {cmodel['name']}, from {cmodel['transitions']} source transitions; "
              f"{len(clive)} of {len(live)} live source cells observed")
    out = certify_source(theta, cmodel, clive, cx, max_episode_steps, cert_cfg, exact=(model, live, x))
    certificate, box, lower32, upper32 = out["certificate"], out["box"], out["lower32"], out["upper32"]
    allowed32, box_extra, target_reward = out["allowed32"], out["box_extra"], out["target_reward"]
    certificate["dynamics_model"] = args.dynamics_model
    if policy == "greedy" and allowed32 is not None:
        certificate["source_actor_float32_check"] = float32_deployment_check(source_actor, allowed32, cx)
        print(f"Source actor float32 check: {certificate['source_actor_float32_check']}")

    ppo_cfg = PPOConfig(
        seed=int(adapt_ppo_cfg.get("seed", args.seed)),
        total_timesteps=int(args.total_timesteps_override or adapt_ppo_cfg["total_timesteps"]),
        eval_episodes=int(adapt_ppo_cfg.get("eval_episodes", 1)),
        rollout_steps=int(adapt_ppo_cfg["rollout_steps"]),
        update_epochs=int(adapt_ppo_cfg["update_epochs"]),
        minibatch_size=int(adapt_ppo_cfg["minibatch_size"]),
        gamma=training_gamma(adapt_ppo_cfg, downstream_cfg, downstream_max_episode_steps),
        eval_gamma=dst_gamma,
        gae_lambda=float(adapt_ppo_cfg["gae_lambda"]),
        clip_coef=float(adapt_ppo_cfg["clip_coef"]),
        ent_coef=float(adapt_ppo_cfg["ent_coef"]),
        vf_coef=float(adapt_ppo_cfg["vf_coef"]),
        lr=float(adapt_ppo_cfg["lr"]),
        max_grad_norm=float(adapt_ppo_cfg["max_grad_norm"]),
        device=args.device,
        early_stop=bool(adapt_ppo_cfg.get("early_stop", False)),
        early_stop_deterministic_total_reward_threshold=adapt_ppo_cfg.get("early_stop_deterministic_total_reward_threshold"),
        early_stop_deterministic_eval_episodes=int(adapt_ppo_cfg.get("early_stop_deterministic_eval_episodes", 1)),
        early_stop_reward_threshold=(None if early_stop_threshold is None else float(early_stop_threshold)),
    )
    train_env = make_env_from_layout(downstream_map, max_episode_steps, task_num=downstream_task_num, shaped=train_shaped,
                                     **dst_dyn)
    early_stop_eval_env = make_env_from_layout(downstream_map, max_episode_steps, task_num=downstream_task_num,
                                               shaped=False, **dst_dyn)  # periodic greedy downstream evaluation
    actor, critic, training_data = ppo_train(  # type: ignore[misc]
        train_env,
        ppo_cfg,
        actor_warm_start=source_actor,
        critic_warm_start=(source_critic if warm_critic else None),
        actor_param_bounds_l=lower32,
        actor_param_bounds_u=upper32,
        early_stop_eval_env=early_stop_eval_env,
        return_training_data=True,
    )
    steps_trained = int(len(training_data["states"]))
    print(f"PPO trained for {steps_trained} environment steps (early-stop reward threshold: {early_stop_threshold})")
    certificate["ppo_steps_trained"] = steps_trained
    if lower32 is not None:
        certificate["adapted_actor_inside_box"] = all(bool(((p.detach() >= l) & (p.detach() <= u)).all())
                                                      for p, l, u in zip(actor.parameters(), lower32, upper32))
        print(f"Adapted actor inside the certified box: {certificate['adapted_actor_inside_box']}")
    if policy == "greedy" and allowed32 is not None:
        certificate["adapted_actor_float32_check"] = float32_deployment_check(actor, allowed32, cx)
        print(f"Adapted actor float32 check: {certificate['adapted_actor_float32_check']}")
    # Exact expected rewards of the deployed float32 policy sampled at the temperature, on both tasks.
    with torch.no_grad():
        sampled = {name: exact_return(m, torch.softmax(actor(inp.float()) / tau, -1), lv, steps)
                   for name, m, lv, inp, steps in (("source", model, live, x, max_episode_steps),
                                                   ("downstream", downstream_model, live_d, x_d,
                                                    downstream_max_episode_steps))}
    certificate["deployed_sampled_rewards"] = {"temperature": tau, **sampled}
    # Exact expected rewards of the deployed float32 greedy policy on both tasks (what the pipeline's evaluation estimates).
    with torch.no_grad():
        greedy_r = {name: exact_return(m, torch.nn.functional.one_hot(actor(inp.float()).argmax(-1), 4), lv, steps)
                    for name, m, lv, inp, steps in (("source", model, live, x, max_episode_steps),
                                                    ("downstream", downstream_model, live_d, x_d,
                                                     downstream_max_episode_steps))}
    certificate["deployed_greedy_rewards"] = greedy_r
    if policy == "greedy":
        certificate["deployed_meets_guarantee"] = bool(greedy_r["source"] >= target_reward - 1e-9)
    print(f"Deployed greedy policy: exact expected source reward {greedy_r['source']:.4f}, "
          f"downstream {greedy_r['downstream']:.4f}")
    if policy == "sampled":
        certificate["deployed_meets_guarantee"] = bool(sampled["source"] >= target_reward)
    print(f"Deployed policy sampled at temperature {tau}: exact expected source reward {sampled['source']:.4f}, "
          f"downstream {sampled['downstream']:.4f}")

    eval_episodes = int(adapt_cfg.get("downstream_eval", {}).get("episodes", 1))
    mc_greedy = not (policy == "sampled" and tau == 1.0)  # the Monte Carlo evaluation samples only at temperature 1
    results = {"monte_carlo_policy": "greedy" if mc_greedy else "sampled at temperature 1"}
    for name, env_map, steps, task_num, dyn, gamma in (
            ("source", source_map, max_episode_steps, source_task_num, src_dyn, src_gamma),
            ("downstream", downstream_map, downstream_max_episode_steps, downstream_task_num, dst_dyn, dst_gamma)):
        env = make_env_from_layout(env_map, steps, task_num=task_num, shaped=False, **dyn)
        mean_r, std_r, fail = evaluate(env, actor, episodes=eval_episodes, deterministic=mc_greedy, device=args.device,
                                       gamma=gamma)
        env.close()
        results.update({f"{name}_mean_reward": float(mean_r), f"{name}_std_reward": float(std_r),
                        f"{name}_failure_rate": float(fail)})
        print(f"{name.capitalize()} eval ({eval_episodes} ep): mean_reward={mean_r:.3f}, std={std_r:.3f}, "
              f"failure_rate={fail:.3f}")

    run_dir = seed_run_dir(args.outputs_root, args.layout, args.seed) / args.run_subdir
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(actor.state_dict(), run_dir / "actor.pt")
    torch.save(critic.state_dict(), run_dir / "critic.pt")
    torch.save({"lower": lower32, "upper": upper32, "live_states": clive, **box_extra}, run_dir / "certified_box.pt")
    torch.save(training_data, run_dir / "training_data.pt")
    run_settings = {
        "layout": args.layout,
        "seed": int(args.seed),
        "source_task_num": source_task_num,
        "downstream_task_num": downstream_task_num,
        "source_gamma": src_gamma,
        "downstream_gamma": dst_gamma,
        "eval_episodes": eval_episodes,
        "warm_start_critic": warm_critic,
        "train_shaped": train_shaped,
        "activation": args.activation,
        "total_timesteps": int(ppo_cfg.total_timesteps),
        "certified": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in cert_cfg.items()},
        "early_stop_reward_threshold": (None if early_stop_threshold is None else float(early_stop_threshold)),
        "source_checkpoint_dir": str(source_run_dir),
        "outputs_root": str(args.outputs_root),
        "run_subdir": args.run_subdir,
        "dynamics_model": args.dynamics_model,
        "confidence_delta": args.confidence_delta,
    }
    summary = {"run_settings": run_settings, "run_results": results, "certificate": certificate,
               **run_settings, **results}
    (run_dir / "run_summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False), encoding="utf-8")
    print(f"Saved run to {run_dir}")


if __name__ == "__main__":
    main()
