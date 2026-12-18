"""Retention certificates on exact task models: certified boxes, regions and their intersection.

``certify_task`` certifies a box of actor parameters around the trained actor of one task (clipped to the current
region), so that every greedy policy in it keeps ``retention_target`` of the task's return; ``search_box`` adds
fallbacks to ``grow_retention_box``. ``intersect`` builds the next region, ``region_certificate`` re-certifies a
region on a task and ``inside`` checks an actor lies in a region. Regions are float32 boxes (lower, upper).

``certify_task_confidence`` does the same when the task's model is unknown: the guarantee and the certificate come
from a confidence set learned from data (``confidence.ConfidenceModel``), and the box is grown on the data's
count-based estimate and then shrunk towards the actor until the confidence set certifies it."""

from __future__ import annotations

import math

import torch
from .bounds import gap_bounds, greedy_allowed
from .box_search import _shrink_box_icn, grow_box, icn_worst_case_ce
from .exact_model import (
    ExactTaskModel,
    kappa_action_sets,
    retention_target,
)
from .networks import (
    check_actor,
    float32_deployment_check,
    forward,
    free_parameters,
    to_float32_box,
)

# The FrozenLake continual sequences' box settings (settings/continual/sequences.yaml, `certified`).
BOX_SETTINGS = {
    "box_steps": 3000,
    "box_lr": 0.02,
    "box_margin": 0.05,
    "init_half_width": 1.0e-5,
    "max_width": 10.0,
    "certify_every": 10,
    "pad": 1.0e-10,
}

def grow_retention_box(theta, model: ExactTaskModel, x, target_sets, target: float, cfg: dict, log=print, outer=None):
    """Largest box around theta whose greedy policies all keep the target return (as grow_certified_orthotope).

    cfg["box_growth"] = "icn" replaces the log-volume growth by InterContiNet's radii search (Wolczyk et al., 2022):
    a symmetric box around theta shrunk by the worst-case cross-entropy of theta's greedy actions until it passes the
    same exact certificate. With cfg["restrict_surrogate"] the surrogate is evaluated only on the states that carry a constraint (the same
    values up to float rounding, much faster on large state spaces); certification always uses every state."""
    D0, _ = gap_bounds(theta, theta, x)
    margin0 = torch.where(target_sets[:, :, None], D0, -math.inf).amax(1)  # best target action's lead over each action
    active = ~target_sets & torch.isfinite(margin0)
    if (margin0[active] <= 0).any():
        raise RuntimeError("The policy does not strictly prefer a target action in every constrained state.")
    if not active.any():  # every reachable state allows every action: the widest box is certified as it stands
        free = free_parameters(theta, x)
        lower = [torch.where(f, -math.inf, p - cfg["max_width"] / 2) for p, f in zip(theta, free)]
        upper = [torch.where(f, math.inf, p + cfg["max_width"] / 2) for p, f in zip(theta, free)]
        if outer is not None:
            lower = [torch.maximum(l, o) for l, o in zip(lower, outer[0])]
            upper = [torch.minimum(u, o) for u, o in zip(upper, outer[1])]
        allowed = greedy_allowed(lower, upper, x, pad=cfg["pad"])
        if model.robust_greedy_value(allowed) < target:
            raise RuntimeError("No constraint, yet the widest box fails the certificate.")
        relevant = [~f for f in free]
        widths = torch.cat([(u - l)[r] for l, u, r in zip(lower, upper, relevant)])
        return {"lower": lower, "upper": upper, "relevant": relevant, "log_width": float(widths.log().mean()),
                "step": 0, "seconds": 0.0, "constraints": 0, "allowed": allowed}
    x_s, target_s, active_s, margin_s = x, target_sets, active, margin0
    if cfg.get("restrict_surrogate"):
        rows = active.any(1)
        x_s, target_s, active_s, margin_s = x[rows], target_sets[rows], active[rows], margin0[rows]

    def violation(lower, upper):
        D_l, _ = gap_bounds(lower, upper, x_s)
        lead = torch.where(target_s[:, :, None], D_l, -math.inf).amax(1)
        return cfg["box_margin"] - lead[active_s] / margin_s[active_s]

    def certified(lower, upper):
        allowed = greedy_allowed(lower, upper, x, pad=cfg["pad"])
        return model.robust_greedy_value(allowed) >= target, allowed

    if cfg.get("box_growth", "volume") == "icn":
        # InterContiNet's radii search (box_search._shrink_box_icn), its worst-case cross-entropy of theta's greedy
        # actions on the surrogate's states; the exact certificate decides, as for the volume search.
        best = _shrink_box_icn(theta, x_s, icn_worst_case_ce(theta, x_s), certified, int(active.sum()), cfg, log,
                               outer=outer)
    elif cfg.get("box_growth", "volume") == "volume":
        best = grow_box(theta, x, violation, certified, int(active.sum()), cfg, log, outer=outer)
    else:
        raise ValueError(f"Unknown box_growth {cfg['box_growth']!r}; expected 'volume' or 'icn'.")
    best.update(allowed=best.pop("extra"), constraints=int(active.sum()))
    return best

RETRY_INIT_HALF_WIDTHS = (1.0e-8, 1.0e-11)

SEARCH_OUTER_MIN_WIDTH = 1.0e-9

def search_box(theta, model, x_live, target_sets, target, cfg, log, outer):
    """grow_retention_box with two fallbacks, both used only when the default search finds no certified box.

    1. Coordinates of `outer` with zero width (float32 rounding can collapse a very narrow interval of the previous
       region) would make the log-volume objective -inf. The search sees them widened to SEARCH_OUTER_MIN_WIDTH; the
       caller intersects the box with the previous region again and re-certifies every task on the result.
    2. Smaller starting boxes (RETRY_INIT_HALF_WIDTHS), then the point box: theta in every relevant parameter, the
       free parameters (inputs that are 0 on this task) unbounded within `outer`. It is certified exactly like any box.
    Returns the box and how it was found."""
    try:
        return grow_retention_box(theta, model, x_live, target_sets, target, cfg, log=log, outer=outer), "default"
    except RuntimeError as error:
        log(f"Default box search failed ({error}); trying the fallbacks.")
    search_outer = outer
    if outer is not None:
        pad = [torch.where(u - l < SEARCH_OUTER_MIN_WIDTH, SEARCH_OUTER_MIN_WIDTH, 0.0) for l, u in zip(*outer)]
        search_outer = ([l - p for l, p in zip(outer[0], pad)], [u + p for u, p in zip(outer[1], pad)])
        log(f"{int(sum((p > 0).sum() for p in pad))} zero-width coordinates of the previous region widened for the search")
    for init in (cfg["init_half_width"], *RETRY_INIT_HALF_WIDTHS):
        try:
            box = grow_retention_box(theta, model, x_live, target_sets, target, {**cfg, "init_half_width": init},
                                     log=log, outer=search_outer)
            return box, f"fallback: widened outer, init_half_width {init:g}"
        except RuntimeError as error:
            log(f"Box search with init_half_width {init:g} failed ({error}).")
    free = free_parameters(theta, x_live)
    lower = [torch.where(f, -math.inf, p) for p, f in zip(theta, free)]
    upper = [torch.where(f, math.inf, p) for p, f in zip(theta, free)]
    if outer is not None:
        lower = [torch.maximum(l, o) for l, o in zip(lower, outer[0])]
        upper = [torch.minimum(u, o) for u, o in zip(upper, outer[1])]
    allowed = greedy_allowed(lower, upper, x_live, pad=cfg["pad"])
    if model.robust_greedy_value(allowed) < target:
        raise RuntimeError("Even the point box fails the certificate (near-tied greedy actions).")
    relevant = [~f for f in free]
    log("Using the point box: only the free parameters can move on later tasks.")
    return {"lower": lower, "upper": upper, "relevant": relevant, "log_width": -math.inf, "step": 0, "seconds": 0.0,
            "constraints": 0, "allowed": allowed}, "fallback: point box"

def certify_task(actor: torch.nn.Sequential, model: ExactTaskModel, x_live: torch.Tensor, retain_fraction: float,
                 outer=None, cfg: dict | None = None, log=print) -> dict:
    """Certified box B_j around the actor's parameters for one task, clipped to `outer` (float64 box) if given.

    ``x_live`` holds the actor's float64 inputs on the task's live states. Returns the guarantee, the float32 box and
    its certificate record."""
    cfg = {**BOX_SETTINGS, **(cfg or {})}
    check_actor(actor)
    theta = [p.detach().double() for p in actor.parameters()]
    with torch.no_grad():
        greedy = forward(theta, x_live).argmax(-1)
    own_value = model.robust_greedy_value(greedy_allowed(theta, theta, x_live, pad=cfg["pad"]))
    target = retention_target(own_value, retain_fraction, model.horizon,
                              None if model.worst_return == -model.horizon else model.worst_return)
    record = {"own_greedy_return": own_value, "retain_fraction": float(retain_fraction), "guaranteed_return": target}
    target_sets, kappa = kappa_action_sets(model, greedy, target)
    reach = model.reachable(target_sets)
    target_sets = target_sets | ~reach[:, None]  # unreachable states cannot affect the value
    record.update(kappa=kappa, reachable_states=int(reach.sum()), live_states=int(len(model.live)),
                  states_with_several_target_actions=int((target_sets[reach].sum(-1) > 1).sum()))
    log(f"Certificate: own greedy return {own_value:.3f}, guarantee {target:.3f} (rho {retain_fraction}); "
        f"kappa {kappa:.4f}; {int(reach.sum())}/{len(model.live)} live states reachable, "
        f"{record['states_with_several_target_actions']} of them with several target actions")
    box, record["box_search"] = search_box(theta, model, x_live, target_sets, target, cfg, log, outer)
    lower32, upper32 = to_float32_box(box["lower"], box["upper"])
    l64, u64 = [l.double() for l in lower32], [u.double() for u in upper32]
    allowed32 = greedy_allowed(l64, u64, x_live, pad=cfg["pad"])
    value32 = model.robust_greedy_value(allowed32)
    if value32 < target:
        raise RuntimeError("The float32-rounded box failed certification.")
    widths = torch.cat([(u - l)[r] for l, u, r in zip(box["lower"], box["upper"], box["relevant"])])
    record.update(certified_return=value32, constraints=box["constraints"],
                  box_geometric_mean_width=math.exp(box["log_width"]) if math.isfinite(box["log_width"]) else 0.0,
                  box_median_width=float(widths.median()),
                  box_min_width=float(widths.min()),
                  unbounded_parameters=sum(int((~r).sum()) for r in box["relevant"]),
                  box_search_step=int(box["step"]), box_search_seconds=float(box["seconds"]),
                  states_with_several_certified_actions=int((allowed32.sum(-1) > 1).sum()),
                  deployment=float32_deployment_check(actor, allowed32, x_live))
    log(f"Certified box: robust return {value32:.3f} >= {target:.3f}; geometric-mean width "
        f"{record['box_geometric_mean_width']:.2e} (median {record['box_median_width']:.2e}); "
        f"{record['unbounded_parameters']} unbounded parameters; {box['seconds']:.0f} s")
    return {"record": record, "lower32": lower32, "upper32": upper32, "guaranteed": target}

CONFIDENCE_SHRINK_STEPS = 8

def _scaled_box(theta, box, scale: float):
    """theta + scale * (box - theta) in every finite coordinate; infinite ones (free parameters) unchanged."""
    return tuple([torch.where(torch.isfinite(b), p + scale * (b - p), b) for p, b in zip(theta, side)] for side in box)

def certify_task_confidence(actor: torch.nn.Sequential, conf, x_live: torch.Tensor, retain_fraction: float,
                            outer=None, cfg: dict | None = None, log=print) -> dict:
    """``certify_task`` for an unknown model; ``conf`` is the task's ``confidence.ConfidenceModel`` and ``x_live`` the
    actor's float64 inputs on ``conf.live`` (the states not seen as goals). Nothing here uses the true model.

    1. L = the certified lower value of the actor's own greedy policy under the confidence set; the guarantee is
       retention_target(L, rho) = worst + rho (L - worst).
    2. The box is grown as in ``certify_task`` on the count-based estimate (``conf.empirical_model()``), towards the
       guarantee shifted by the estimate's optimism at the actor, V_hat - L.
    3. The float32 box is certified against the confidence set; if it fails, it is shrunk towards the actor by
       bisection on its scale (CONFIDENCE_SHRINK_STEPS certificates), down to the point box at worst, whose value is
       L >= the guarantee. Returns the guarantee, the float32 box and its record, as ``certify_task``."""
    cfg = {**BOX_SETTINGS, **(cfg or {})}
    check_actor(actor)
    theta = [p.detach().double() for p in actor.parameters()]
    with torch.no_grad():
        greedy = forward(theta, x_live).argmax(-1)
    point = greedy_allowed(theta, theta, x_live, pad=cfg["pad"])
    worst = None if conf.worst_return == -conf.horizon else conf.worst_return
    own_lower = conf.robust_greedy_value(point)
    target = retention_target(own_lower, retain_fraction, conf.horizon, worst)
    estimate = conf.empirical_model()
    own_estimate = estimate.robust_greedy_value(point)
    search_target = min(own_estimate, target + max(0.0, own_estimate - own_lower))
    record = {"certificate_model": "confidence", "own_certified_lower": own_lower, "own_estimate": own_estimate,
              "retain_fraction": float(retain_fraction), "guaranteed_return": target, "search_target": search_target,
              **{f"data_{k}": v for k, v in conf.stats.items()}}
    target_sets, kappa = kappa_action_sets(estimate, greedy, search_target)
    reach = estimate.reachable(target_sets)
    target_sets = target_sets | ~reach[:, None]
    record.update(kappa=kappa, reachable_states=int(reach.sum()), live_states=int(len(conf.live)))
    log(f"Certificate (confidence set): own greedy lower bound {own_lower:.3f} (estimate {own_estimate:.3f}), "
        f"guarantee {target:.3f} (rho {retain_fraction}); box searched on the estimate towards {search_target:.3f}")
    box, record["box_search"] = search_box(theta, estimate, x_live, target_sets, search_target, cfg, log, outer)
    grown = (box["lower"], box["upper"])

    def certify(scale: float):
        lower, upper = _scaled_box(theta, grown, scale)
        lower32, upper32 = to_float32_box(lower, upper)
        allowed = greedy_allowed([l.double() for l in lower32], [u.double() for u in upper32], x_live, pad=cfg["pad"])
        return conf.robust_greedy_value(allowed), lower32, upper32, allowed

    value, lower32, upper32, allowed32 = certify(1.0)
    checks, scale = [(1.0, value)], 1.0
    if value < target:
        low, high = 0.0, 1.0
        best = None
        for _ in range(CONFIDENCE_SHRINK_STEPS):
            mid = (low + high) / 2
            result = certify(mid)
            checks.append((mid, result[0]))
            if result[0] >= target:
                low, best = mid, result
            else:
                high = mid
        if best is None:
            best = certify(0.0)
            checks.append((0.0, best[0]))
        scale = low
        value, lower32, upper32, allowed32 = best
        log(f"Grown box failed the confidence certificate; shrunk to scale {scale:.4f}")
    if value < target:
        raise RuntimeError("The point box fails the confidence certificate (near-tied greedy actions).")
    relevant = box["relevant"]
    l64, u64 = _scaled_box(theta, grown, scale)
    widths = torch.cat([(u - l)[r] for l, u, r in zip(l64, u64, relevant)])
    finite = widths[torch.isfinite(widths) & (widths > 0)]
    record.update(certified_return=value, shrink_scale=scale, confidence_checks=checks,
                  box_geometric_mean_width=float(finite.log().mean().exp()) if len(finite) else 0.0,
                  box_median_width=float(widths.median()), box_min_width=float(widths.min()),
                  unbounded_parameters=sum(int((~r).sum()) for r in relevant),
                  box_search_step=int(box["step"]), box_search_seconds=float(box["seconds"]),
                  states_with_several_certified_actions=int((allowed32.sum(-1) > 1).sum()),
                  deployment=float32_deployment_check(actor, allowed32, x_live))
    log(f"Certified box (confidence set): robust return {value:.3f} >= {target:.3f} at scale {scale:.4f}; "
        f"geometric-mean width {record['box_geometric_mean_width']:.2e}")
    return {"record": record, "lower32": lower32, "upper32": upper32, "guaranteed": target}

def intersect(box_a, box_b):
    """Intersection of two float32 boxes (lists of lower and upper tensors)."""
    if box_a is None:
        return box_b
    return ([torch.maximum(a, b) for a, b in zip(box_a[0], box_b[0])],
            [torch.minimum(a, b) for a, b in zip(box_a[1], box_b[1])])

def region_certificate(region32, model: ExactTaskModel, x_live: torch.Tensor, pad: float = 1e-10) -> float:
    """Certified return of every greedy policy in a float32 region on one task (`model` may also be a
    confidence.ConfidenceModel, with `x_live` on its live states)."""
    lower, upper = ([t.double() for t in b] for b in region32)
    return model.robust_greedy_value(greedy_allowed(lower, upper, x_live, pad=pad))

def inside(actor: torch.nn.Sequential, region32) -> bool:
    return all(bool(((p.detach() >= l) & (p.detach() <= u)).all()) for p, l, u in zip(actor.parameters(), *region32))
