"""Certified continual RL (PURL) on the continuous MountainCar sequence, without the true MDP.

Tasks (one-hot task ID, ``continuous_tasks.ID_SEQUENCE``): right_flag -> left_hill -> valley_park.
For each task k, using only interaction with the (black-box) Gymnasium environments:

1. **Train** (PPO-PGD). PPO from the previous parameters (task 1: from scratch); after every
   optimiser step the actor is projected onto C_{k-1}, the intersection of the certified
   boxes of all earlier tasks (float32 bounds rounded inwards; the critic is free). The
   training reward is shaped with a potential built from *data* (``learned_potential``).
2. **Confidence set** from N transitions of the trained policy (default 1M):
   Lipschitz enclosure of the velocity increments g_a (``learned_dynamics``) and a DKW /
   Clopper-Pearson start model, failure probability delta per task.
3. **Certificate** B_phi trained on the nominal (midpoint) model of the confidence set.
4. **Certify**: sound lower bound J_k^ach on the expected discounted return of the task-k
   policy under every MDP of the confidence set (uniform partition, piecewise correction).
5. **Retention box**: target L_k = J_min + rho (J_k^ach - J_min), J_min = -1/(1-gamma). Bisection
   on s for the box B_k = [theta_k -+ s max(|theta_k|, 1e-3)] cap C_{k-1} with certified
   return >= L_k over the whole box (re-solved correction). Weights of other tasks' ID
   inputs are multiplied by 0 on task k and are left free. C_k = C_{k-1} cap B_k.

Every later iterate stays in C_k, so J_k(theta) >= L_k for all later parameters with
probability >= 1 - delta (under the structural assumption). The true MDP is only used
afterwards (``evaluate_continual.py``).

``--lwf LAMBDA`` runs Learning without Forgetting (Li & Hoiem 2016; the SB3 implementation of
``purl/experiments/ppo_continual_baselines.py``): at each new
task the actor is frozen and every PPO minibatch adds
LAMBDA * sum_{j<k} CE(softmax(f_old(s, e_j)/T), softmax(f(s, e_j)/T)) on its own states relabelled
with each earlier task ID (T = 2, no stored data); otherwise as ``--unconstrained``.

``--unconstrained`` runs the reference without projection or certification (stage 1 is
copied from the certified run of the same seed).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from purl.bellman_certificate import correction, verify
from purl.bellman_certificate import interval as iv
from purl.bellman_certificate import learned_dynamics as ld
from purl.bellman_certificate import mountain_car as mc
from purl.bellman_certificate.cert_task import (
    TRIVIAL_BOUND,
    CertTask,
    continual_task,
)
from purl.bellman_certificate.certificate_training import (
    BellmanData,
    CertNet,
    margins_numpy,
    train_certificate,
)
from purl.bellman_certificate.networks import MLP, ParamBox, policy_probs
from purl.bellman_certificate.rollouts import mc_values, rollout, sample_actions
from purl.bellman_certificate.sb3_policy import export_policy, policy_kwargs
from purl.discrete_state_envs.mountain_car import continuous_tasks as ct

TASKS = [t.name for t in ct.ID_SEQUENCE]  # right_flag, left_hill, valley_park
ENV_IDS = {"right_flag": ct.RIGHT_FLAG_ID, "left_hill": ct.LEFT_HILL_ID,
           "valley_park": ct.VALLEY_PARK_ID}
SHAPING = {"right_flag": 30.0, "left_hill": 30.0, "valley_park": -30.0}
J_MIN = -1.0 / (1.0 - mc.GAMMA)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ shaping from data


def learned_potential(datasets, n_bins: int = 360):
    """Normalised height U(x) in [0, 1] from data: U' = -g_1 (the no-push increment), with
    g_1 the binned mean of observed increments (interpolated where there is no data)."""
    xs, ys = [], []
    for d in datasets:
        x, a, y = ld.increment_samples(d)
        xs.append(x[a == 1])
        ys.append(y[a == 1])
    x, y = np.concatenate(xs), np.concatenate(ys)
    edges = np.linspace(mc.MIN_POS, mc.MAX_POS, n_bins + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins)
    tot = np.bincount(idx, y, minlength=n_bins)
    have = cnt > 0
    g = np.interp(centres, centres[have], tot[have] / cnt[have])
    u = -np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(centres))])
    u = (u - u.min()) / (u.max() - u.min())
    return centres, u, float(have.mean())


class PotentialShaping(gym.Wrapper):
    """F = gamma phi(s') - phi(s), phi = k (0.5 (v / v_max)^2 + U(x)), phi = 0 at termination."""

    def __init__(self, env, k: float, grid, height, gamma: float = mc.GAMMA):
        super().__init__(env)
        self.k, self.grid, self.height, self.gamma = k, grid, height, gamma

    def _phi(self, s):
        x, v = float(s[0]), float(s[1])
        return self.k * (0.5 * (v / mc.MAX_SPEED) ** 2 + float(np.interp(x, self.grid, self.height)))

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self._last = self._phi(obs)
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        phi = 0.0 if term else self._phi(obs)
        shaped = r + self.gamma * phi - self._last
        self._last = phi
        return obs, shaped, term, trunc, info


# ------------------------------------------------------------------------ parameters


def uniform_policy(k: int) -> MLP:
    """Zero network with task-ID inputs: uniform action probabilities (exploration)."""
    sizes = [(32, 2 + len(TASKS)), (32, 32), (mc.N_ACTIONS, 32)]
    return MLP([np.zeros(s) for s in sizes], [np.zeros(s[0]) for s in sizes],
               mc.CENTER.copy(), mc.HALF_WIDTH.copy(), n_tasks=len(TASKS), task=k)


def task_column_masks(net: MLP):
    """Flat masks of the first-layer weights on each task-ID input."""
    w0 = net.weights[0]
    masks = []
    for j in range(net.n_tasks):
        m = np.zeros(net.n_params, bool)
        sel = np.zeros(w0.shape, bool)
        sel[:, 2 + j] = True
        m[: w0.size] = sel.ravel()
        masks.append(m)
    return masks


def retention_box(net: MLP, k: int, scale: float, c_lo, c_hi):
    """B_k(scale) cap C_{k-1}; other tasks' ID columns are unconstrained (+-inf)."""
    theta = net.flat_params()
    r = scale * np.maximum(np.abs(theta), 1e-3)
    lo = np.maximum(iv.down(theta - r), c_lo)
    hi = np.minimum(iv.up(theta + r), c_hi)
    assert np.all(lo <= theta) and np.all(theta <= hi), "theta_k must lie in C_{k-1}"
    for j, m in enumerate(task_column_masks(net)):
        if j != k:
            lo[m], hi[m] = -np.inf, np.inf
    return lo, hi


def param_box(net: MLP, lo, hi) -> ParamBox:
    """ParamBox for certification; unconstrained (infinite) entries multiply an exact zero
    input for this task, so they are replaced by their current values."""
    theta = net.flat_params()
    lo = np.where(np.isfinite(lo), lo, theta)
    hi = np.where(np.isfinite(hi), hi, theta)
    nl, nh = net.with_flat_params(lo), net.with_flat_params(hi)
    return ParamBox(nl.weights, nh.weights, nl.biases, nh.biases)


def float32_inward(lo, hi):
    lo32 = lo.astype(np.float32)
    lo32 = np.where(lo32.astype(np.float64) < lo, np.nextafter(lo32, np.float32(np.inf)), lo32)
    hi32 = hi.astype(np.float32)
    hi32 = np.where(hi32.astype(np.float64) > hi, np.nextafter(hi32, np.float32(-np.inf)), hi32)
    return lo32, hi32


# ------------------------------------------------------------------------------- PPO


def train_ppo(task: str, k: int, seed: int, timesteps: int, shaping_k: float, potential,
              init_model: Path | None, c_bounds, out: Path, lwf=None, ent_coef: float = 0.0):
    """lwf: (lambda, temperature) for Learning without Forgetting, or None; ent_coef: PPO entropy bonus."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    grid, height = potential
    wrapper = (lambda e: PotentialShaping(e, shaping_k, grid, height)) if shaping_k else None
    venv = make_vec_env(ENV_IDS[task], n_envs=16, seed=seed, wrapper_class=wrapper,
                        env_kwargs={"task_id": True})
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=mc.GAMMA)
    algo = PPO
    if lwf is not None:
        from purl.experiments import (
            ppo_continual_baselines as cb,
        )

        algo = cb.ContinualPPO  # SB3 PPO.train with an extra-loss hook (bitwise PPO without it)
    model = algo("MlpPolicy", venv, n_steps=16, gae_lambda=0.98, gamma=mc.GAMMA, n_epochs=4,
                 ent_coef=ent_coef, policy_kwargs=policy_kwargs(), seed=seed, verbose=0, device="cpu")
    if init_model is not None:
        old = PPO.load(init_model, device="cpu")
        model.policy.load_state_dict(old.policy.state_dict())
    if lwf is not None:  # freezes the actor reached after task k-1; adds the loss from task 2 on
        cb.LwFPPO(model, len(TASKS), 2, *lwf).start_task(k)
    projected = c_bounds is not None
    if projected:
        lo, hi = c_bounds
        actor = [m for m in model.policy.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)]
        actor.append(model.policy.action_net)
        bounds, i = [], 0
        for lin in actor:
            for p in (lin.weight, lin.bias):
                n = p.numel()
                l32, h32 = float32_inward(lo[i:i + n], hi[i:i + n])
                bounds.append((p, torch.tensor(l32.reshape(p.shape)), torch.tensor(h32.reshape(p.shape))))
                i += n
        assert i == lo.size

        def project(*_):
            with torch.no_grad():
                for p, pl, ph in bounds:
                    p.copy_(torch.maximum(torch.minimum(p, ph), pl))

        project()
        model.policy.optimizer.register_step_post_hook(project)
    t0 = time.time()
    model.learn(total_timesteps=timesteps)
    model.save(out / "ppo_model.zip")
    net = export_policy(model)
    net.save(out / "policy_full.npz")
    in_c = None
    if projected:
        th = net.flat_params()
        in_c = bool(np.all((th >= c_bounds[0]) & (th <= c_bounds[1])))
        assert in_c, "projected parameters left C_{k-1}"
    return net, dict(train_time_s=time.time() - t0, timesteps=timesteps, seed=seed,
                     shaping=shaping_k, projected=projected, in_constraint_set=in_c,
                     lwf=None if lwf is None else dict(lam=lwf[0], temperature=lwf[1]),
                     ent_coef=ent_coef)


# --------------------------------------------------------------------- certification


def estimate_values(policy: MLP, task: CertTask, seed: int, n_uniform=100_000, n_onpolicy=50_000,
                    rollouts=16, max_steps=1000):
    """Monte Carlo values on the nominal model (training targets only). Rollouts are cut at
    max_steps: gamma^1000 / (1 - gamma) < 0.005."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(mc.STATE_LOW, mc.STATE_HIGH, size=(int(n_uniform * 1.2) + 10, 2))
    uni = s[~task.is_terminal(s[:, 0], s[:, 1])][:n_uniform]
    x0, v0 = task.start.sample(2000, rng)
    vis = []
    x, v = x0.copy(), v0.copy()
    active = np.ones(x.size, bool)
    for _ in range(max_steps):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        st = np.stack([x[idx], v[idx]], 1)
        vis.append(st)
        a = sample_actions(policy_probs(policy, st), rng)
        x2, v2, done = task.step(x[idx], v[idx], a)
        x[idx], v[idx] = x2, v2
        active[idx[done]] = False
    vis = np.concatenate(vis)
    vis = vis[rng.choice(vis.shape[0], min(n_onpolicy, vis.shape[0]), replace=False)]
    vu, _, unf_u = mc_values(policy, uni, rollouts, seed=seed + 1, task=task, max_steps=max_steps)
    vv, _, unf_v = mc_values(policy, vis, rollouts, seed=seed + 2, task=task, max_steps=max_steps)
    ep = rollout(policy, *task.start.sample(20_000, rng), rng, max_steps=max_steps, task=task)
    return uni, vu, vis, vv, dict(nominal_return=float(ep["disc_return"].mean()),
                                  nominal_success=float(ep["reached"].mean()),
                                  unfinished=[unf_u, unf_v])


def train_cert(policy: MLP, task: CertTask, values, seed: int, steps=(20000, 20000),
               n_bellman=400_000):
    uni, vu, vis, vv = values
    rng = np.random.default_rng(seed)
    reg_s, reg_t = np.concatenate([uni, vis]), np.concatenate([vu, vv])
    bell = BellmanData.build(np.concatenate([rng.uniform(mc.STATE_LOW, mc.STATE_HIGH,
                                                         (n_bellman, 2)), vis]), policy, task)
    probe = BellmanData.build(rng.uniform(mc.STATE_LOW, mc.STATE_HIGH, (300_000, 2)), policy, task)
    net = CertNet((32, 32))
    t0 = time.time()
    train_certificate(net, reg_s, reg_t, bell, steps=steps[0], kappa=0.0, eps=0.0, w_reg=1.0,
                      w_bell=0.0, w_res=30.0, seed=seed, verbose=False, task=task)
    train_certificate(net, reg_s, reg_t, bell, steps=steps[1], lr=3e-4, kappa=0.0, eps=0.0,
                      w_reg=1.0, w_under=1.0, w_bell=0.0, w_neg_res=100.0, w_top=100.0,
                      top_frac=0.002, w_init=1.0, seed=seed + 1, verbose=False, task=task)
    m = margins_numpy(net, probe)
    return net.to_mlp(), dict(train_time_s=time.time() - t0, probe_margin_min=float(m.min()),
                              probe_margin_q=np.quantile(m, [1e-3, 1e-2, 0.1, 0.5]).tolist())


def certify(cert: MLP, policy: MLP, task: CertTask, grid: int, corr_iters: int, corr_tol: float,
            slack_tol: float = 0.0, max_regions: int = 0):
    """Uniform grid x grid partition, optionally refined where the verification slack
    (nominal-model margin at the centre minus the sound bound) exceeds slack_tol."""
    t0 = time.time()
    ver = verify.Verifier(cert, policy, task=task)
    boxes = verify.uniform_boxes(grid, grid, task)
    st = verify.evaluate(ver, boxes)
    st.tree = verify.Tree(boxes, (grid, grid))
    st.node = np.arange(boxes.shape[0])
    if slack_tol > 0 and max_regions > st.n:
        st = verify.refine_slack(ver, st, slack_tol, max_regions)
    t_env = time.time() - t0
    graph = correction.build_graph(st, task)
    c, info = correction.solve_correction(st, graph, max_iter=corr_iters, tol=corr_tol)
    b = correction.corrected_initial_bound(cert, st, c, task=task)
    res = dict(certified_return=b["expected"], bound=b, eta=st.eta_cert(), n_regions=int(st.n),
               env_time_s=t_env, correction=info, time_s=time.time() - t0)
    return ver, st, graph, c, res


def certify_box(ver, st, graph, net_k: MLP, lo, hi, c0, corr_iters, corr_tol,
                target: float = np.inf, block: int = 25):
    """Certified return over the parameter box. Every iterate of the correction is sound and
    the bound only improves, so the iteration stops as soon as the bound reaches `target`."""
    t0 = time.time()
    pbox = param_box(net_k, lo, hi)
    pl, pu = verify.probs_parallel(ver, st.boxes, pbox)
    t_pol = time.time() - t0
    m = ver.margin(st.env, pl, pu)
    c, done_iters = c0, 0
    while True:
        n = min(block, corr_iters - done_iters)
        c, info = correction.solve_correction(st, graph, max_iter=n, tol=corr_tol, c0=c,
                                              m_lo=m, pl=pl, pu=pu)
        done_iters += info["iterations"]
        b = correction.corrected_initial_bound(ver.cert, st, c, task=ver.task)
        converged = info["last_decrease"] < corr_tol
        if b["expected"] >= target or converged or done_iters >= corr_iters:
            break
    return b["expected"], c, dict(eta=float(max(0.0, -m.min())), time_s=time.time() - t0,
                                  policy_bound_time_s=t_pol, iterations=done_iters,
                                  converged=bool(converged), bound=b)


def bisect_box(ver, st, graph, net_k, k, target, c_lo, c_hi, c_point, args):
    rows = []

    def run(s):
        lo, hi = retention_box(net_k, k, s, c_lo, c_hi)
        J, c, info = certify_box(ver, st, graph, net_k, lo, hi, c_point, args.corr_iters,
                                 args.corr_tol, target)
        rows.append(dict(scale=s, certified_return=J, **{k_: v for k_, v in info.items()
                                                          if k_ != "bound"}))
        log(f"    box scale {s:.3g}: J >= {J:.3f} (target {target:.3f}) {info['time_s']:.0f}s")
        return J >= target, J

    s, good, bad = args.box_s0, None, None
    ok, J = run(s)
    if ok:
        good = (s, J)
        while bad is None and s < 1.0:
            s *= 4.0
            ok, J = run(s)
            if ok:
                good = (s, J)
            else:
                bad = s
    else:
        bad = s
        while good is None and s > 1e-8:
            s /= 4.0
            ok, J = run(s)
            if ok:
                good = (s, J)
            else:
                bad = s
    if good is None:
        return 0.0, None, rows
    while bad is not None and bad / good[0] > args.box_rtol:
        s = float(np.sqrt(good[0] * bad))
        ok, J = run(s)
        if ok:
            good = (s, J)
        else:
            bad = s
    return good[0], good[1], rows


# ------------------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rho", type=float, default=0.8)
    ap.add_argument("--n-transitions", type=int, default=1_000_000)
    ap.add_argument("--n-explore", type=int, default=20_000)
    ap.add_argument("--lipschitz", type=float, default=0.01)
    ap.add_argument("--delta", type=float, default=0.01, help="failure probability per task")
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--grid", type=int, default=1000)
    ap.add_argument("--cert-steps", type=int, default=20000, help="per training stage")
    ap.add_argument("--n-value-states", type=int, default=100_000)
    ap.add_argument("--value-rollouts", type=int, default=16)
    ap.add_argument("--slack-tol", type=float, default=0.01)
    ap.add_argument("--max-regions", type=int, default=3_000_000)
    ap.add_argument("--corr-iters", type=int, default=600)
    ap.add_argument("--corr-tol", type=float, default=1e-3)
    ap.add_argument("--box-s0", type=float, default=1e-3)
    ap.add_argument("--box-rtol", type=float, default=1.25)
    ap.add_argument("--box-last", action="store_true", help="also certify a box for the last task")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--unconstrained", action="store_true")
    ap.add_argument("--certified-dir", help="certified run of this seed (for --unconstrained)")
    ap.add_argument("--lwf", type=float, default=None, help="LwF lambda (implies --unconstrained)")
    ap.add_argument("--lwf-temperature", type=float, default=2.0)
    ap.add_argument("--ent-coef", type=float, default=0.0,
                    help="PPO entropy bonus from task 2 on (task 1 always trains with 0)")
    ap.add_argument("--init-from", help="copy the finished task-1 stage (model, certificate, box, C_1) "
                                        "of this earlier certified run instead of training it")
    args = ap.parse_args()
    if args.lwf is not None:
        args.unconstrained = True
    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    verify.set_workers(args.workers)
    correction.set_threads(args.workers + 1)  # the worker cores are idle during the correction
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else dict(stages={})
    if args.init_from and not (out / f"task1_{TASKS[0]}" / "done").exists():
        src = Path(args.init_from)
        shutil.copytree(src / f"task1_{TASKS[0]}", out / f"task1_{TASKS[0]}", dirs_exist_ok=True)
        if (src / "C_1.npz").exists():
            shutil.copy(src / "C_1.npz", out / "C_1.npz")
        stage1 = json.loads((src / "summary.json").read_text())["stages"][TASKS[0]]
        summary["stages"][TASKS[0]] = dict(stage1, copied_from=str(src))
        summary_path.write_text(json.dumps(summary, indent=2))
        log(f"task 1 copied from {src}")

    c_lo = c_hi = None
    prev_model = None
    datasets = []  # this learner's earlier transition data (for the shaping potential)
    for k, task in enumerate(TASKS):
        d = out / f"task{k + 1}_{task}"
        d.mkdir(exist_ok=True)
        stage = summary["stages"].get(task, {})
        seed_k = 1000 * args.seed + 10 * k
        if (d / "done").exists():  # resume: stage complete
            prev_model = d / "ppo_model.zip"
            for f in ("explore.npz", "transitions.npz"):
                if (d / f).exists():
                    datasets.append(ld.TransitionData.load(d / f))
            if (out / f"C_{k + 1}.npz").exists():
                cz = np.load(out / f"C_{k + 1}.npz")
                c_lo, c_hi = cz["lo"], cz["hi"]
            log(f"=== task {k + 1} ({task}) already done")
            continue
        log(f"=== seed {args.seed} task {k + 1} ({task}) ===")

        # 1. exploration batch + learned shaping potential, PPO(-PGD)
        if not (d / "ppo_model.zip").exists():
            if args.unconstrained and k == 0:
                src = Path(args.certified_dir) / d.name
                for f in ("ppo_model.zip", "policy_full.npz", "potential.npz", "explore.npz"):
                    shutil.copy(src / f, d / f)
                stage["ppo"] = dict(copied_from=str(src))
            else:
                if not (d / "explore.npz").exists():
                    ex = ld.collect_transitions(lambda t=task: ct.make_continuous_task(t),
                                                uniform_policy(k), args.n_explore, seed=seed_k + 1)
                    ex.save(d / "explore.npz")
                ex = ld.TransitionData.load(d / "explore.npz")
                if args.unconstrained:  # same shaping as the certified run of this seed
                    pz = np.load(Path(args.certified_dir) / d.name / "potential.npz")
                    grid, height, cover = pz["grid"], pz["height"], float("nan")
                else:
                    grid, height, cover = learned_potential(datasets + [ex])
                np.savez(d / "potential.npz", grid=grid, height=height)
                log(f"  potential from data (bin coverage {cover:.2f}); PPO ...")
                net, info = train_ppo(task, k, seed_k, args.timesteps, SHAPING[task],
                                      (grid, height), prev_model,
                                      None if (args.unconstrained or c_lo is None) else (c_lo, c_hi), d,
                                      None if args.lwf is None else (args.lwf, args.lwf_temperature),
                                      args.ent_coef if k >= 1 else 0.0)
                stage["ppo"] = dict(info, potential_bin_coverage=cover)
                log(f"  PPO done in {info['train_time_s']:.0f}s")
        net = MLP.load(d / "policy_full.npz")
        net_k = net.for_task(k)
        net_k.save(d / "policy.npz")
        prev_model = d / "ppo_model.zip"
        if (d / "explore.npz").exists():
            datasets.append(ld.TransitionData.load(d / "explore.npz"))

        if args.unconstrained:
            summary["stages"][task] = stage
            summary_path.write_text(json.dumps(summary, indent=2))
            (d / "done").touch()
            continue

        # 2. confidence set from N transitions of the trained policy
        if not (d / "transitions.npz").exists():
            t0 = time.time()
            data = ld.collect_transitions(lambda t=task: ct.make_continuous_task(t), net_k,
                                          args.n_transitions, seed=seed_k + 2)
            data.save(d / "transitions.npz")
            stage["collect_time_s"] = time.time() - t0
        data = ld.TransitionData.load(d / "transitions.npz")
        datasets.append(data)
        x, a, y = ld.increment_samples(data)
        dyn = ld.LipschitzIncrements.fit(x, a, y, lipschitz=args.lipschitz)
        dyn.save(d / "dynamics.npz")
        start = ld.start_model(data, delta_x=args.delta / 2, delta_v=args.delta / 2)
        ctask = continual_task(task, dyn, start)
        n_ep = data.starts.shape[0]
        stage["confidence_set"] = dict(
            dynamics=dyn.summary(), n_transitions=int(data.a.size), n_usable=int(a.size),
            n_starts=start.n, dkw_eps=start.eps_dkw(), p_v_nonzero=start.p_v_nonzero(),
            delta=args.delta, data_success_rate=float(data.terminated.sum() / max(n_ep - 64, 1)))
        log(f"  confidence set: {json.dumps(stage['confidence_set']['dynamics']['width_median'])} "
            f"median widths; {start.n} starts, DKW eps {start.eps_dkw():.4f}")

        # 3. certificate on the nominal model
        if not (d / "cert.npz").exists():
            t0 = time.time()
            uni, vu, vis, vv, vinfo = estimate_values(net_k, ctask, seed_k + 3, args.n_value_states,
                                                      args.n_value_states // 2, args.value_rollouts)
            log(f"  nominal-model values ({time.time() - t0:.0f}s): {json.dumps(vinfo)}")
            cert, cinfo = train_cert(net_k, ctask, (uni, vu, vis, vv), seed_k + 4,
                                     steps=(args.cert_steps, args.cert_steps))
            cert.save(d / "cert.npz")
            stage["values"], stage["certificate"] = vinfo, cinfo
            log(f"  certificate trained ({cinfo['train_time_s']:.0f}s), probe margin min "
                f"{cinfo['probe_margin_min']:.3f}")
        cert = MLP.load(d / "cert.npz")

        # 4. certified return of the trained policy
        ver, st, graph, c_point, cres = certify(cert, net_k, ctask, args.grid, args.corr_iters,
                                                args.corr_tol, args.slack_tol, args.max_regions)
        J_ach = cres["certified_return"]
        L = J_MIN + args.rho * (J_ach - J_MIN)
        stage["certify"] = cres
        stage["J_ach"], stage["L"] = J_ach, L
        log(f"  certified J_ach >= {J_ach:.3f} (eta {cres['eta']:.3g}, {cres['time_s']:.0f}s); "
            f"retention target L = {L:.3f}")
        summary["stages"][task] = stage
        summary_path.write_text(json.dumps(summary, indent=2))

        # 5. retention box B_k, C_k = C_{k-1} cap B_k
        if c_lo is None:
            c_lo = np.full(net.n_params, -np.inf)
            c_hi = np.full(net.n_params, np.inf)
        if k < len(TASKS) - 1 or args.box_last:
            if J_ach <= TRIVIAL_BOUND + 1e-9:
                log("  trivial certificate: nothing to retain, B_k = whole space")
                s_best, J_box, rows = np.inf, J_ach, []
                b_lo = np.full(net.n_params, -np.inf)
                b_hi = np.full(net.n_params, np.inf)
            else:
                s_best, J_box, rows = bisect_box(ver, st, graph, net_k, k, L, c_lo, c_hi, c_point,
                                                 args)
                assert J_box is not None, "no box certified (even tiny ones)"
                b_lo, b_hi = retention_box(net_k, k, s_best, c_lo, c_hi)
            np.savez(d / "box.npz", lo=b_lo, hi=b_hi, theta=net.flat_params())
            c_lo, c_hi = np.maximum(c_lo, b_lo), np.minimum(c_hi, b_hi)
            np.savez(out / f"C_{k + 1}.npz", lo=c_lo, hi=c_hi)
            stage["box"] = dict(scale=s_best, certified_return=J_box, target=L, bisection=rows)
            log(f"  retention box: scale {s_best:.4g}, certified J >= {J_box:.3f} >= L = {L:.3f}")
        summary["stages"][task] = stage
        summary_path.write_text(json.dumps(summary, indent=2))
        (d / "done").touch()
        del st, graph, ver
    verify.set_workers(0)
    log("done")


if __name__ == "__main__":
    main()
