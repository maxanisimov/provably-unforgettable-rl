"""Certified boxes of actor parameters on tabular models: the box search and the certification of one task.

``grow_box`` maximises a (weighted) log-volume of a box around ``theta`` by an augmented Lagrangian over surrogate
constraints, keeping only boxes that ``certified`` accepts. ``grow_certified_orthotope`` (greedy policies) and
``grow_sampled_orthotope`` (policies sampled at a temperature) wire it to the tabular certificates;
``certify_source`` certifies one task's actor at a guaranteed return (``retain_fraction`` times its own certified
value, or ``guaranteed_source_reward``), assuming non-negative returns. ``certify_with_fallback`` retries a failed
search from smaller initial boxes and falls back to the point ``theta``. The InterContiNet (ICN) helpers and Fisher
weights are optional box-growth variants."""

from __future__ import annotations

import math
import time

import torch
from .bounds import gap_bounds, greedy_allowed, probability_bounds
from .networks import forward, free_parameters, to_float32_box
from .tabular import (
    exact_return,
    greedy_certificate,
    kappa_action_sets,
    sampled_certificate,
    target_action_sets,
)


def grow_box(theta, x, violation, certified, n_constraints, cfg, log=print, outer=None, weights=None, frozen=None,
              extra_objective=None):
    """Augmented-Lagrangian log-volume search; keeps the largest box that passed certified(lower, upper). With `outer`
    = (lower, upper) around theta, the box is clipped to it: the search, its volume and certification all see the clip.

    `weights` (optional, one non-negative tensor per parameter, e.g. ``fisher_box_weights``) replaces the objective,
    the mean log width over the relevant parameters, by the weighted mean sum_p w_p log width_p / sum_p w_p: the search
    then prefers widening the parameters with large weights, and the best certified box is the one with the largest
    weighted objective. Soundness is unaffected (every kept box passed `certified`). Without weights the search is
    exactly the unweighted one. ``best["log_width"]`` is always the unweighted mean log width, ``best["objective"]``
    the searched one.

    Adaptation-aware options (``adaptive_lid``); each defaults to the search above, bit for bit. `frozen` (one bool
    tensor per parameter) pins those coordinates to theta in every box, searched and certified (width 0), and leaves
    them out of the objective and of ``log_width``. `extra_objective(lower, upper)` is a differentiable scalar added to
    the searched objective (e.g. an importance-weighted displacement term): it changes which certified box is kept,
    never what is certified. cfg keys: ``checkpoint_every`` certifies the current box every that many steps and keeps
    every box that passes in ``best["checkpoints"]`` (clones; the optimiser is untouched); ``early_stop_patience``
    then stops the search once the best certified checkpoint objective has not improved by more than
    ``early_stop_tol`` for that many consecutive checkpoints; ``init_log_jitter`` adds N(0, jitter^2) noise (generator
    seeded by ``init_seed``) to the initial log half-widths, for multiple searches from different starts."""
    free = free_parameters(theta, x)
    relevant = [~f for f in free]
    if frozen is not None:
        frozen = [fr.to(torch.bool) & r for fr, r in zip(frozen, relevant)]  # unbounded parameters stay unbounded
        searched = [r & ~fr for r, fr in zip(relevant, frozen)]
    else:
        searched = relevant
    n_relevant = sum(int(r.sum()) for r in searched)
    if n_relevant == 0:
        raise ValueError("Every relevant parameter is frozen; there is nothing to search.")
    alpha = None if weights is None else [torch.where(r, w.to(p.dtype), 0.0) for w, r, p in zip(weights, searched, theta)]
    if alpha is not None and (any(bool((a < 0).any()) for a in alpha) or float(sum(a.sum() for a in alpha)) <= 0):
        raise ValueError("Box weights must be non-negative with a positive total over the relevant parameters.")
    total_alpha = None if alpha is None else sum(a.sum() for a in alpha)
    log_a = [torch.full_like(p, math.log(cfg["init_half_width"]), requires_grad=True) for p in theta]
    log_b = [torch.full_like(p, math.log(cfg["init_half_width"]), requires_grad=True) for p in theta]
    jitter = float(cfg.get("init_log_jitter") or 0.0)
    if jitter:
        gen = torch.Generator().manual_seed(int(cfg.get("init_seed") or 0))
        with torch.no_grad():
            for v in log_a + log_b:
                v.add_(jitter * torch.randn(v.shape, generator=gen, dtype=v.dtype))

    def box(pinned: bool):
        lower = [torch.where(f, p if pinned else -math.inf, p - la.exp()) for p, la, f in zip(theta, log_a, free)]
        upper = [torch.where(f, p if pinned else math.inf, p + lb.exp()) for p, lb, f in zip(theta, log_b, free)]
        if frozen is not None:
            lower = [torch.where(fr, p, l) for p, l, fr in zip(theta, lower, frozen)]
            upper = [torch.where(fr, p, u) for p, u, fr in zip(theta, upper, frozen)]
        if outer is not None:
            lower = [torch.maximum(l, o) for l, o in zip(lower, outer[0])]
            upper = [torch.minimum(u, o) for u, o in zip(upper, outer[1])]
        return lower, upper

    def mean_log_width(lower, upper):
        return sum(torch.log(torch.where(r, u - l, 1.0)).sum() for l, u, r in zip(lower, upper, searched)) / n_relevant

    def search_objective(lower, upper):
        if alpha is None:
            value = mean_log_width(lower, upper)
        else:
            value = sum((torch.log(torch.where(r, u - l, 1.0)) * a).sum()
                        for l, u, r, a in zip(lower, upper, searched, alpha)) / total_alpha
        return value if extra_objective is None else value + extra_objective(lower, upper)

    opt = torch.optim.Adam(log_a + log_b, lr=cfg["box_lr"])
    multiplier, penalty = torch.zeros(n_constraints, dtype=torch.float64), 1.0
    best = {"objective": -math.inf, "log_width": -math.inf}
    plain = alpha is None and extra_objective is None  # the searched objective is the mean log width itself
    every = int(cfg.get("checkpoint_every") or 0)
    patience = int(cfg.get("early_stop_patience") or 0)
    tol = float(cfg.get("early_stop_tol") or 0.0)
    checkpoints, ckpt_best, stale, stopped_at = [], -math.inf, 0, None
    t0 = time.time()
    for step in range(int(cfg["box_steps"])):
        lower, upper = box(pinned=True)  # the free weights are pinned here: they cannot change the source logits
        g = violation(lower, upper)
        objective = search_objective(lower, upper)
        loss = -objective + ((multiplier + penalty * g).clamp_min(0) ** 2 - multiplier ** 2).sum() / (2 * penalty)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for v in log_a + log_b:
                v.clamp_(max=math.log(cfg["max_width"] / 2))
            multiplier = (multiplier + penalty * g.detach()).clamp_min(0)
            penalty = min(penalty * 1.002, 1e3)
            if (step + 1) % int(cfg["certify_every"]) == 0:
                lower, upper = box(pinned=False)
                obj = float(search_objective(lower, upper))
                if obj > best["objective"]:
                    ok, extra = certified(lower, upper)
                    if ok:
                        lw = obj if plain else float(mean_log_width(lower, upper))
                        best = {"objective": obj, "log_width": lw, "lower": [l.clone() for l in lower],
                                "upper": [u.clone() for u in upper], "step": step + 1, "extra": extra}
            if every and (step + 1) % every == 0:
                lower, upper = box(pinned=False)
                obj = float(search_objective(lower, upper))
                ok, extra = certified(lower, upper)
                if ok:
                    checkpoints.append({"step": step + 1, "objective": obj,
                                        "log_width": obj if plain else float(mean_log_width(lower, upper)),
                                        "lower": [l.clone() for l in lower], "upper": [u.clone() for u in upper],
                                        "extra": extra})
                improved = ok and obj > ckpt_best + tol
                ckpt_best = max(ckpt_best, obj) if ok else ckpt_best
                stale = 0 if improved else stale + 1
                if patience and stale >= patience:
                    stopped_at = step + 1
        if stopped_at is not None:
            log(f"[certified box] early stop at step {stopped_at}: no certified improvement in {patience} checkpoints")
            break
        if step % 500 == 0 or step == int(cfg["box_steps"]) - 1:
            name = "mean log width" if alpha is None else "weighted mean log width"
            log(f"[certified box] step {step}: {name} {float(objective.detach()):.3f}, max violation "
                f"{float(g.max()):.3f}, best certified {best['objective']:.3f} ({time.time() - t0:.0f} s)")
    if "lower" not in best:
        raise RuntimeError("No certified box found; try a smaller init_half_width.")
    best.update(seconds=time.time() - t0, relevant=relevant, n_constraints=n_constraints,
                weighted=alpha is not None)
    if frozen is not None or extra_objective is not None or every:
        best.update(frozen=frozen, searched=searched, checkpoints=checkpoints, stopped_at=stopped_at)
    return best

def icn_worst_case_ce(theta: list[torch.Tensor], x: torch.Tensor):
    """InterContiNet's worst-case cross-entropy (Wolczyk et al., 2022, arXiv:2206.07996, Thm 3.1) over a box, with the
    labels y = theta's greedy actions on the certificate's cells x: loss(lower, upper) = mean over cells of
    log sum_b exp(-D_l[y, b]), where D_l[y, b] <= f_y - f_b on the whole box (``gap_bounds``; D_l[y, y] = 0). It upper-
    bounds the cross-entropy of every network in the box, like the paper's per-logit interval bound, but through the
    tighter pairwise logit-difference bounds that the certificate itself uses."""
    with torch.no_grad():
        labels = forward(theta, x).argmax(-1)
    rows = torch.arange(len(labels))

    def loss(lower, upper):
        D_l, _ = gap_bounds(lower, upper, x)
        return torch.logsumexp(-D_l[rows, labels], dim=-1).mean()

    return loss

def _shrink_box_icn(theta, x, loss_fn, certified, n_constraints, cfg, log=print, outer=None):
    """InterContiNet-style region search (Wolczyk et al., 2022, arXiv:2206.07996, Sec. 4, Alg. 1, the radii phase), as
    an alternative to grow_box's log-volume growth. The centre stays at theta (PPO-PGD has already trained it inside
    the previous region; the paper's centre phase is not used).
    - Symmetric box theta +- eps with eps = sigmoid(nu) * cap, the paper's Eq. 5 with a fixed centre: cap is the largest
      radius inside the previous region, min(theta - outer_l, outer_u - theta), and at most max_width / 2 (the paper's
      maximum radius for the first task, where there is no previous region). nu starts at ``icn_init_logit``
      (sigmoid ~ 1: "initialize eps as largest possible within the previous interval").
    - Adam (lr ``box_lr``) on nu minimises the worst-case loss ``loss_fn`` (``icn_worst_case_ce``), which shrinks the
      radii; every ``certify_every`` steps, from step 0, the box is checked with ``certified`` and the first box that
      passes is returned. This replaces the paper's stopping rule (worst-case accuracy >= acc_thresh * accuracy) by the
      exact certificate, so the guarantee is the same as with grow_box.
    - If no box passes within ``box_steps`` steps, a scale s in [0, 1] of the final radii is bisected
      (``icn_bisect_steps``) and the largest certified scale found is kept. s = 0 is the point theta, whose certificate
      is never below the target, so a certified box is always returned.
    Free parameters (inputs that are 0 in every cell) are handled as in grow_box: pinned at theta for the loss,
    unbounded (then clipped to `outer`) in the certified box. Returns grow_box's record."""
    free = free_parameters(theta, x)
    relevant = [~f for f in free]
    half = cfg["max_width"] / 2
    if outer is None:
        cap = [torch.where(r, torch.full_like(p, half), 0.0) for p, r in zip(theta, relevant)]
    else:
        cap = [torch.where(r, torch.minimum(torch.minimum(p - ol, ou - p), torch.full_like(p, half)).clamp_min(0.0), 0.0)
               for p, r, ol, ou in zip(theta, relevant, *outer)]
    nu = [torch.full_like(p, float(cfg.get("icn_init_logit", 6.9)), requires_grad=True) for p in theta]

    def radii():
        return [torch.sigmoid(v) * c for v, c in zip(nu, cap)]

    def box(eps, pinned: bool, scale: float = 1.0):
        lower = [torch.where(f, p if pinned else -math.inf, p - scale * e) for p, e, f in zip(theta, eps, free)]
        upper = [torch.where(f, p if pinned else math.inf, p + scale * e) for p, e, f in zip(theta, eps, free)]
        if outer is not None:
            lower = [torch.maximum(l, o) for l, o in zip(lower, outer[0])]
            upper = [torch.minimum(u, o) for u, o in zip(upper, outer[1])]
        return lower, upper

    opt = torch.optim.Adam(nu, lr=cfg["box_lr"])
    steps, every = int(cfg["box_steps"]), int(cfg["certify_every"])
    found, fallback_scale, loss_value = None, None, float("nan")
    t0 = time.time()
    for step in range(steps + 1):
        if step % every == 0:
            with torch.no_grad():
                lower, upper = box(radii(), pinned=False)
                ok, extra = certified(lower, upper)
            if ok:
                found = (step, lower, upper, extra)
                break
        if step == steps:
            break
        loss = loss_fn(*box(radii(), pinned=True))
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_value = float(loss.detach())
        if step % 500 == 0:
            log(f"[icn box] step {step}: worst-case loss {loss_value:.4f} ({time.time() - t0:.0f} s)")
    if found is None:
        with torch.no_grad():
            eps = radii()
            ok, extra = certified(*box(eps, pinned=False, scale=0.0))
            if not ok:
                raise RuntimeError("The point theta fails the certificate: the target is above its certified value.")
            lo, hi, keep = 0.0, 1.0, (0.0, extra)
            for _ in range(int(cfg.get("icn_bisect_steps", 30))):
                mid = 0.5 * (lo + hi)
                ok, extra = certified(*box(eps, pinned=False, scale=mid))
                if ok:
                    lo, keep = mid, (mid, extra)
                else:
                    hi = mid
            fallback_scale = keep[0]
            lower, upper = box(eps, pinned=False, scale=fallback_scale)
            found = (steps, lower, upper, keep[1])
    step, lower, upper, extra = found
    with torch.no_grad():
        widths = torch.cat([(u - l)[r] for l, u, r in zip(lower, upper, relevant)])
        log_width = float(widths.log().mean()) if len(widths) else 0.0
        zero_width = int((widths == 0).sum())
    log(f"[icn box] certified at step {step}" + ("" if fallback_scale is None else f" (fallback scale {fallback_scale:.4g})")
        + f": mean log width {log_width:.3f}, {zero_width} zero-width parameters ({time.time() - t0:.0f} s)")
    return {"objective": log_width, "log_width": log_width, "lower": [l.clone() for l in lower],
            "upper": [u.clone() for u in upper], "step": step, "extra": extra, "seconds": time.time() - t0,
            "relevant": relevant, "n_constraints": n_constraints, "weighted": False, "growth": "icn",
            "fallback_scale": fallback_scale, "zero_width": zero_width, "icn_loss": loss_value}

def state_distribution_fisher(theta: list[torch.Tensor], states: torch.Tensor) -> list[torch.Tensor]:
    """Exact diagonal Fisher of the categorical policy softmax(f_theta), under the empirical distribution of `states`
    [N, d] (e.g. the task's training states): F_p = E_s sum_a pi(a|s) (d log pi(a|s) / d theta_p)^2. The expectation over
    actions is exact (no sampling, no random numbers); states are deduplicated and weighted by their frequency, so a
    FrozenLake training log of 10^6 visits costs one backward pass per (distinct cell, action)."""
    params = [p.detach().double().clone().requires_grad_(True) for p in theta]
    unique, counts = torch.unique(states.double(), dim=0, return_counts=True)
    freq = counts.double() / counts.sum()
    fisher = [torch.zeros_like(p) for p in params]
    for s, w in zip(unique, freq):
        log_pi = torch.log_softmax(forward(params, s[None]), -1)[0]
        pi = log_pi.exp().detach()
        for a in range(len(log_pi)):
            grads = torch.autograd.grad(log_pi[a], params, retain_graph=a < len(log_pi) - 1)
            for f, g in zip(fisher, grads):
                f.add_(w * pi[a] * g ** 2)
    return fisher

def fisher_box_weights(fisher: list[torch.Tensor], power: float = 1.0, floor: float = 1.0) -> list[torch.Tensor]:
    """Box-search weights from a Fisher diagonal: w_p = (F_p + eps)^(-power), eps = floor * median_p F_p (the mean if the
    median is 0). Parameters the task's policy is insensitive to (F_p << eps) get the largest weight, 1 / eps^power, so
    the weighted search (grow_box) prefers widening them; eps caps that preference, and power 0 is the unweighted
    search."""
    flat = torch.cat([f.reshape(-1) for f in fisher]).double()
    eps = float(floor) * float(flat.median())
    if eps <= 0:
        eps = float(floor) * float(flat.mean())
    eps = max(eps, 1e-300)
    return [(f.double() + eps) ** (-float(power)) for f in fisher]

def _icn_growth(cfg: dict, weights, frozen, extra_objective) -> bool:
    """Whether cfg selects the InterContiNet search (``box_growth: icn``) instead of grow_box (``volume``, default)."""
    growth = cfg.get("box_growth", "volume")
    if growth not in ("volume", "icn"):
        raise ValueError(f"Unknown box_growth {growth!r}; expected 'volume' or 'icn'.")
    if growth == "icn" and (weights is not None or frozen is not None or extra_objective is not None):
        raise ValueError("box_growth 'icn' does not take weights, frozen or extra_objective (grow_box options).")
    return growth == "icn"

def grow_certified_orthotope(theta, model, live, x, horizon, target_reward, cfg, log=print, target=None, outer=None,
                             weights=None, frozen=None, extra_objective=None):
    """Largest box around theta whose greedy policies all keep the target source reward. `target` gives the target
    action sets [N, A]; by default the shortest-path moves of a deterministic map. `outer` clips the box, `weights`
    weights its objective, and `frozen` / `extra_objective` are grow_box's adaptation-aware options."""
    with torch.no_grad():
        greedy = forward(theta, x).argmax(-1)
    if target is None:
        target = target_action_sets(model, greedy, live)
    D0, _ = gap_bounds(theta, theta, x)
    margin0 = torch.where(target[:, :, None], D0, -math.inf).amax(1)  # best target action's lead over each action
    active = ~target & torch.isfinite(margin0)
    if (margin0[active] <= 0).any():
        raise RuntimeError("The source policy does not strictly prefer a target action in every certified cell.")

    def violation(lower, upper):
        D_l, _ = gap_bounds(lower, upper, x)
        lead = torch.where(target[:, :, None], D_l, -math.inf).amax(1)
        return cfg["box_margin"] - lead[active] / margin0[active]

    def certified(lower, upper):
        allowed = greedy_allowed(lower, upper, x, pad=cfg["pad"])
        return greedy_certificate(model, allowed, live, horizon) >= target_reward, allowed

    if _icn_growth(cfg, weights, frozen, extra_objective):
        best = _shrink_box_icn(theta, x, icn_worst_case_ce(theta, x), certified, int(active.sum()), cfg, log, outer=outer)
    else:
        best = grow_box(theta, x, violation, certified, int(active.sum()), cfg, log, outer=outer, weights=weights,
                         frozen=frozen, extra_objective=extra_objective)
    best.update(allowed=best.pop("extra"), target=target)
    return best

def grow_sampled_orthotope(theta, model, live, x, horizon, target_reward, cfg, log=print, outer=None, weights=None,
                           frozen=None, extra_objective=None):
    """Largest box around theta whose policies sampled at the temperature all keep the target expected source return.
    The constraint is the sampled certificate itself, normalised by the slack of the source policy over the target.
    `outer` clips the box and `weights` weights its objective (grow_box)."""
    tau = float(cfg["temperature"])
    with torch.no_grad():
        source_return = exact_return(model, torch.softmax(forward(theta, x) / tau, -1), live, horizon)
    slack = source_return - target_reward
    if slack <= 0:
        raise RuntimeError("The target is not below the source policy's own expected return; no box can hold it.")

    def violation(lower, upper):
        lo, hi = probability_bounds(lower, upper, x, tau, pad=cfg["pad"])
        bound = sampled_certificate(model, lo, hi, live, horizon)
        return (cfg["box_margin"] - (bound - target_reward) / slack).reshape(1)

    def certified(lower, upper):
        lo, hi = probability_bounds(lower, upper, x, tau, pad=cfg["pad"])
        bound = float(sampled_certificate(model, lo, hi, live, horizon))
        return bound >= target_reward, {"bound": bound}

    if _icn_growth(cfg, weights, frozen, extra_objective):
        best = _shrink_box_icn(theta, x, icn_worst_case_ce(theta, x), certified, 1, cfg, log, outer=outer)
    else:
        best = grow_box(theta, x, violation, certified, 1, cfg, log, outer=outer, weights=weights, frozen=frozen,
                         extra_objective=extra_objective)
    best.update(bound=best.pop("extra")["bound"])
    return best

def scale_box_to_sampled_target(theta, shape, model, live, x, horizon, target_reward, cfg):
    """Largest scale of the box `shape` around theta whose sampled certificate is at least the target (bisection)."""
    tau = float(cfg["temperature"])
    shape_lower, shape_upper = shape

    def box(scale):
        lower = [torch.where(torch.isinf(l), l, p - scale * (p - l)) for p, l in zip(theta, shape_lower)]
        upper = [torch.where(torch.isinf(u), u, p + scale * (u - p)) for p, u in zip(theta, shape_upper)]
        return lower, upper

    def certificate(scale):
        lo, hi = probability_bounds(*box(scale), x, tau, pad=cfg["pad"])
        return float(sampled_certificate(model, lo, hi, live, horizon))

    t0 = time.time()
    lo_log, hi_log = -20.0, 10.0  # log2 of the scale
    if certificate(2.0 ** lo_log) < target_reward:
        raise RuntimeError("Even a tiny box around theta_1 misses the target.")
    for _ in range(60):
        mid = 0.5 * (lo_log + hi_log)
        lo_log, hi_log = (mid, hi_log) if certificate(2.0 ** mid) >= target_reward else (lo_log, mid)
    lower, upper = box(2.0 ** lo_log)
    free = free_parameters(theta, x)
    relevant = [~f for f in free]
    widths = torch.cat([(u - l)[r] for l, u, r in zip(lower, upper, relevant)])
    return {"lower": lower, "upper": upper, "scale": 2.0 ** lo_log, "bound": certificate(2.0 ** lo_log),
            "log_width": float(widths.log().mean()), "relevant": relevant, "step": 0, "seconds": time.time() - t0}

def certify_source(theta, model, live, x, horizon, cert_cfg, exact=None, log=print, outer=None, weights=None,
                   frozen=None, extra_objective=None) -> dict:
    """Certified box around theta for the source task, from `model` on its live cells `live` (inputs `x`): greedy or
    sampled policy as cert_cfg says. With `exact` = (model, live, x) of the true task, the float32 box's certificate
    and the source policy's return are also computed against it, so a certificate from an estimated model is checked.
    `outer` (float64 box containing theta) clips the box search, so the box lies inside it (greedy, or sampled on a
    slippery map, where the box is grown against the sampled certificate directly). `weights` (one non-negative tensor
    per parameter, e.g. ``fisher_box_weights``) weights the box search's log-volume objective (grow_box); None keeps
    the unweighted search. `frozen` and `extra_objective` are grow_box's adaptation-aware options (``adaptive_lid``);
    with ``checkpoint_every`` in cert_cfg the float64 box record carries the certified checkpoints.
    Returns the certificate record, the float64 box, its float32 rounding and the allowed greedy actions (greedy)."""
    policy, tau = str(cert_cfg["policy"]), float(cert_cfg["temperature"])
    certificate: dict = {"policy": policy, "certificate_model": model.get("name", "exact")}
    lower32 = upper32 = allowed32 = None
    if policy == "greedy":
        allowed_source = greedy_allowed(theta, theta, x, pad=cert_cfg["pad"])
        source_greedy_reward = greedy_certificate(model, allowed_source, live, horizon)
        guaranteed = cert_cfg["guaranteed_source_reward"]
        target_reward = (float(guaranteed) if guaranteed is not None
                         else float(cert_cfg["retain_fraction"]) * source_greedy_reward)
        print(f"Source policy: greedy return {source_greedy_reward:.4f} under the {certificate['certificate_model']} "
              "model (certified at the point theta_1); "
              f"guaranteed source reward {target_reward:.4f}")
        if source_greedy_reward <= 0:
            raise RuntimeError("The source policy's greedy reward is 0; there is nothing to retain.")
        if target_reward > source_greedy_reward + 1e-12:
            raise RuntimeError("The guarantee is above the source policy's own greedy reward; no box can hold it.")
        certificate["source_greedy_reward"] = source_greedy_reward
        box = allowed32 = None
        if target_reward > 0:
            target_sets = None
            if "P" in model:  # slippery: kappa-optimal action sets for the target
                with torch.no_grad():
                    greedy0 = forward(theta, x).argmax(-1)
                target_sets, kappa = kappa_action_sets(model, greedy0, live, horizon, target_reward)
                certificate.update(kappa=kappa, cells_with_several_target_actions=int((target_sets.sum(-1) > 1).sum()))
                print(f"Target action sets: kappa = {kappa:.4f}; {certificate['cells_with_several_target_actions']} of "
                      f"{len(live)} cells allow more than one action")
            box = grow_certified_orthotope(theta, model, live, x, horizon, target_reward, cert_cfg,
                                           target=target_sets, outer=outer, weights=weights, frozen=frozen,
                                           extra_objective=extra_objective)
            lower32, upper32 = to_float32_box(box["lower"], box["upper"])
            allowed32 = greedy_allowed([l.double() for l in lower32], [u.double() for u in upper32], x,
                                       pad=cert_cfg["pad"])
            certificate32 = greedy_certificate(model, allowed32, live, horizon)
            if certificate32 < target_reward:
                raise RuntimeError("The float32-rounded box failed certification.")
            certificate.update(cells_with_several_certified_greedy_actions=int((allowed32.sum(-1) > 1).sum()),
                               surrogate_constraints=box["n_constraints"])
            box_extra = {"allowed_greedy_actions": allowed32}
        else:
            certificate32 = 0.0  # a total reward is never negative here, so 0 needs no box
            box_extra = {}
    elif policy == "sampled":
        if outer is not None and "P" not in model:
            raise NotImplementedError("certify_source: `outer` needs the direct box search of a slippery map.")
        source_sampled_reward = exact_return(model, torch.softmax(forward(theta, x) / tau, -1), live, horizon)
        guaranteed = cert_cfg["guaranteed_source_reward"]
        target_reward = (float(guaranteed) if guaranteed is not None
                         else float(cert_cfg["retain_fraction"]) * source_sampled_reward)
        print(f"Source policy: expected total reward {source_sampled_reward:.4f} when sampled at temperature {tau}; "
              f"guaranteed source reward {target_reward:.3f}")
        if target_reward >= source_sampled_reward:
            raise RuntimeError("The guarantee is not below the source policy's own expected reward; no box can hold it.")
        certificate.update(temperature=tau, source_sampled_reward=source_sampled_reward)
        box = None
        if target_reward > 0 and "P" in model:  # slippery: smooth certificate, grow the box against it directly
            box = grow_sampled_orthotope(theta, model, live, x, horizon, target_reward, cert_cfg, outer=outer,
                                         weights=weights, frozen=frozen, extra_objective=extra_objective)
            print(f"Sampled certificate: the box certifies {box['bound']:.4f} >= {target_reward:.3f}")
            certificate.update(box_search="direct")
        elif target_reward > 0:
            if frozen is not None or extra_objective is not None:
                raise NotImplementedError("The scaled-greedy-box path has no frozen / extra_objective options.")
            shape = grow_certified_orthotope(theta, model, live, x, horizon,
                                             greedy_certificate(model, greedy_allowed(theta, theta, x), live,
                                                                horizon), cert_cfg, weights=weights)
            box = scale_box_to_sampled_target(theta, (shape["lower"], shape["upper"]), model, live, x,
                                              horizon, target_reward, cert_cfg)
            print(f"Sampled certificate: the greedy-certified box scaled by {box['scale']:.4f} certifies "
                  f"{box['bound']:.4f} >= {target_reward:.3f}")
            certificate.update(box_search="scaled greedy box", box_scale_of_greedy_box=box["scale"])
        if target_reward > 0:
            lower32, upper32 = to_float32_box(box["lower"], box["upper"])
            lo32, hi32 = probability_bounds([l.double() for l in lower32], [u.double() for u in upper32], x, tau,
                                            pad=cert_cfg["pad"])
            certificate32 = float(sampled_certificate(model, lo32, hi32, live, horizon))
            if certificate32 < target_reward:
                raise RuntimeError("The float32-rounded box failed certification.")
            box_extra = {"probability_lower": lo32, "probability_upper": hi32}
        else:
            certificate32 = 0.0  # a total reward is never negative here, so 0 needs no box
            box_extra = {}
    else:
        raise ValueError(f"Unknown policy '{policy}'.")
    if box is not None:
        widths = torch.cat([(u - l)[r] for l, u, r in zip(box["lower"], box["upper"], box["relevant"])])
        at_cap = float((widths >= cert_cfg["max_width"] - 1e-9).double().mean())
        n_free = sum(int((~r).sum()) for r in box["relevant"])
        print(f"Certified box: certificate {certificate32:.3f} >= {target_reward:.3f}; geometric-mean width "
              f"{math.exp(box['log_width']):.4f} (median {float(widths.median()):.4f}, {at_cap:.0%} at the cap); "
              f"{n_free} unbounded parameters; {box['seconds']:.0f} s")
        certificate.update(box_geometric_mean_width=math.exp(box["log_width"]), box_median_width=float(widths.median()),
                           box_fraction_at_cap=at_cap, unbounded_parameters=n_free, box_search_step=int(box["step"]),
                           box_search_seconds=float(box["seconds"]))
        if box.get("weighted"):
            certificate.update(box_weighted_objective=float(box["objective"]))
        if box.get("growth") == "icn":
            certificate.update(box_growth="icn", box_zero_width_parameters=int(box["zero_width"]),
                               box_icn_fallback=box["fallback_scale"] is not None)
            if box["fallback_scale"] is not None:
                certificate.update(box_icn_fallback_scale=float(box["fallback_scale"]))
    else:
        print("No box: the guarantee is 0, so PPO runs unconstrained.")
    certificate.update(target_reward=target_reward, certified_lower_bound=certificate32, source_cells=int(len(live)))
    if exact is not None:
        tmodel, tlive, tx = exact
        with torch.no_grad():
            logits = forward(theta, tx)
        probs = (torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).double() if policy == "greedy"
                 else torch.softmax(logits / tau, -1))
        certificate["true_source_return"] = exact_return(tmodel, probs, tlive, horizon)
        if lower32 is not None:
            l64, u64 = [l.double() for l in lower32], [u.double() for u in upper32]
            if policy == "greedy":
                true_bound = greedy_certificate(tmodel, greedy_allowed(l64, u64, tx, pad=cert_cfg["pad"]), tlive, horizon)
            else:
                lo, hi = probability_bounds(l64, u64, tx, tau, pad=cert_cfg["pad"])
                true_bound = float(sampled_certificate(tmodel, lo, hi, tlive, horizon))
            certificate.update(true_certified_lower_bound=float(true_bound),
                               certificate_holds=bool(true_bound >= target_reward - 1e-12))
            print(f"Against the exact model the box certifies {true_bound:.4f} (claimed {certificate32:.4f}, "
                  f"target {target_reward:.4f}): {'holds' if true_bound >= target_reward - 1e-12 else 'FAILS'}")
    return {"certificate": certificate, "box": box, "lower32": lower32, "upper32": upper32, "allowed32": allowed32,
            "box_extra": box_extra, "target_reward": target_reward}

def certify_with_fallback(theta, model, live, x, horizon, cfg, log=print, **kwargs) -> dict:
    """``certify_source``, retrying a failed box search ("No certified box found") from smaller initial boxes (1e-8,
    then 1e-11). If every search fails, the box is the point theta itself: its certificate is theta's own certified
    value, which is never below the (capped) target, and later training cannot move the actor. Searches that succeed
    the first time are unchanged."""
    first = float(cfg["init_half_width"])
    for init in (first, 1e-8, 1e-11):
        if init > first:
            continue
        try:
            out = certify_source(theta, model, live, x, horizon, {**cfg, "init_half_width": init}, **kwargs)
            if init != first:
                out["certificate"]["box_search_fallback"] = f"init_half_width {init:g}"
            return out
        except RuntimeError as error:
            if "No certified box found" not in str(error):
                raise
            log(f"Box search failed from init_half_width {init:g}: {error}")
    if cfg["policy"] != "greedy":
        raise RuntimeError("No certified box found, and the point fallback is implemented for greedy policies only.")
    theta32 = [t.float() for t in theta]
    value = greedy_certificate(model, greedy_allowed([t.double() for t in theta32], [t.double() for t in theta32], x,
                                                     pad=cfg["pad"]), live, horizon)
    target = float(cfg["guaranteed_source_reward"]) if cfg["guaranteed_source_reward"] is not None else \
        float(cfg["retain_fraction"]) * value
    if value < target - 1e-12:
        raise RuntimeError("Point fallback: theta's own certificate is below the target.")
    log(f"Box search failed from every initial size; the region is the point theta (certified {value:.4f}).")
    return {"lower32": theta32, "upper32": [t.clone() for t in theta32], "target_reward": target,
            "certificate": {"policy": "greedy", "box_search_fallback": "point theta", "point_certified_value": value}}
