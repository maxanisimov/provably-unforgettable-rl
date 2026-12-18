"""Adaptation-aware LID construction: importance-biased, checkpointed and multiple certified boxes.

Every construction runs the project's own box search (``adapt_certified.certify_source`` -> ``_grow_box``: augmented
Lagrangian on log half-widths, sound certificate checked every ``certify_every`` steps) with one change to what it
searches for. Certification is never changed:

- ``maxlid``: the existing search, unchanged (largest mean log-width box that the certificate accepts).
- ``hard`` (parameter isolation, Elmecker-Plakolm et al. Sec. III-B4): a fraction of the parameters is frozen at theta
  (lower = upper = theta), the rest are searched. Current-task importance freezes the most important parameters
  (``freeze: most``); lookahead importance freezes the parameters least important to the next task (``freeze: least``),
  so the next task's important parameters keep their freedom, as the reference code does with ``preserve_top=False``.
- ``soft`` (Sec. III-B4's regulariser R(T) = -beta^T d): the searched objective becomes
  mean log width + sign * lam * mean_p beta~_p d~_p, with beta~ the importance normalised to mean 1 over the movable
  parameters and d~_p = d_p / (max_width / 2) the largest allowed displacement of parameter p from theta, normalised
  by the search's own cap (so both terms are O(1)). sign = -1 penalises freedom of current-task-important parameters
  (B1); sign = +1 rewards freedom of next-task-important parameters (B2). With ``directional`` and a signed importance
  (the lookahead policy gradient), d_p is the displacement in the gradient's direction: (u_p - theta_p) if g_p > 0,
  (theta_p - l_p) if g_p < 0, so the term is the box's largest first-order gain on the estimated next-task objective.
- ``checkpoint_every`` (Sec. IV-D): every that many search steps the current box is certified; every box that passes is
  kept as a candidate, in addition to the final (largest) one. ``early_stop_patience`` stops the search once the best
  certified objective has stopped improving.

Every candidate is rounded inwards to float32, intersected with the outer region (the certified box the parameters
are in), and re-verified by ``verify_candidate``: it must be non-empty, contain the current parameters, and certify
every retained task's guaranteed return under that task's own certificate model. Only verified candidates are
returned; failures are recorded, never used. If no candidate passes, the point box {theta} (always certified: it is the
certificate of theta itself) is returned and flagged ``degenerate``.

Coordinates where the outer region has zero width (frozen by an earlier hard construction, or rounded to zero width by
float32 inward rounding) are pinned as frozen in every later search: the search's mean log width would otherwise be
-inf (the latent ``_grow_box`` failure seen with 20000 box steps). A box search with no such coordinates and no
options passes no frozen mask and runs the existing search exactly.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field

import torch

from purl.frozenlake.core.methods.adapt_certified import (
    _free_parameters,
    certify_source,
    to_float32_box,
)
from purl.frozenlake.core.methods.adaptive_lid import importance as imp
from purl.frozenlake.core.methods.continual_certified import box_certificate

KINDS = ("maxlid", "hard", "soft")
IMPORTANCES = ("fisher", "si", "gradient", "random")


@dataclass
class Construction:
    """One box search. ``label`` names it in the results."""

    kind: str = "maxlid"
    importance: str | None = None  # fisher | si | gradient | random
    source: str = "current"  # current | lookahead
    fraction: float = 0.0  # hard: fraction of the eligible parameters frozen
    freeze: str | None = None  # hard: most | least (default: most for current, least for lookahead)
    lam: float = 0.0  # soft: strength
    sign: int | None = None  # soft: -1 penalty, +1 reward (default: -1 current, +1 lookahead)
    directional: bool = False  # soft: displacement in the direction of a signed importance (policy gradient)
    checkpoint_every: int | None = None
    early_stop_patience: int | None = None
    early_stop_tol: float = 0.0
    box_steps: int | None = None
    init_log_jitter: float = 0.0  # multiplicity from random initialisations: N(0, jitter^2) added to the log half-widths
    init_seed: int = 0
    label: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Unknown construction kind {self.kind!r}; expected one of {KINDS}.")
        if self.kind != "maxlid" and self.importance not in IMPORTANCES:
            raise ValueError(f"{self.kind} construction needs importance in {IMPORTANCES}.")
        if self.source not in ("current", "lookahead"):
            raise ValueError("source must be 'current' or 'lookahead'.")
        if self.importance == "gradient" and self.source != "lookahead":
            raise ValueError("The policy-gradient importance is a lookahead estimate (the next task's objective).")
        if self.freeze is None:
            self.freeze = "most" if self.source == "current" else "least"
        if self.freeze not in ("most", "least"):
            raise ValueError("freeze must be 'most' or 'least'.")
        if self.sign is None:
            self.sign = -1 if self.source == "current" else 1
        if self.sign not in (-1, 1):
            raise ValueError("sign must be -1 or +1.")
        if self.directional and self.importance != "gradient":
            raise ValueError("directional displacement needs the signed policy-gradient importance.")
        if not self.label:
            self.label = self.default_label()

    def default_label(self) -> str:
        if self.kind == "maxlid":
            base = "maxlid"
        elif self.kind == "hard":
            base = f"hard_{self.source}_{self.importance}_{self.freeze}{self.fraction:g}"
        else:
            base = f"soft_{self.source}_{self.importance}_{'+' if self.sign > 0 else '-'}{self.lam:g}"
            base += "_dir" if self.directional else ""
        base += f"_jit{self.init_log_jitter:g}s{self.init_seed}" if self.init_log_jitter else ""
        return base + (f"_ckpt{self.checkpoint_every}" if self.checkpoint_every else "")

    @property
    def needs_lookahead(self) -> bool:
        return self.kind != "maxlid" and self.source == "lookahead"


@dataclass
class Candidate:
    """A verified certified box (float32), with what built it and how it was verified."""

    lower: list[torch.Tensor]
    upper: list[torch.Tensor]
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------------------------
# Objective pieces


def displacement(theta, lower, upper, direction=None):
    """Per-parameter largest displacement from theta allowed by the box, or the displacement in the direction of
    sign(direction) where that is non-zero."""
    out = []
    for k, (p, l, u) in enumerate(zip(theta, lower, upper)):
        up, down = u - p, p - l
        d = torch.maximum(up, down)
        if direction is not None:
            s = direction[k]
            d = torch.where(s > 0, up, torch.where(s < 0, down, d))
        out.append(d)
    return out


def soft_objective(theta, beta, movable, sign: int, lam: float, half_cap: float, direction=None):
    """sign * lam * mean_{p movable} beta~_p d_p / half_cap, as a function of the (pinned) box."""
    beta_n = imp.normalise(beta, movable)
    n_movable = sum(int(m.sum()) for m in movable)
    if n_movable == 0:
        raise ValueError("No movable parameters for the soft objective.")

    def term(lower, upper):
        total = 0.0
        for d, b, m in zip(displacement(theta, lower, upper, direction), beta_n, movable):
            total = total + (b * torch.where(m, d, 0.0)).sum()
        return sign * lam * total / (half_cap * n_movable)

    return term


# ---------------------------------------------------------------------------------------------------------------------
# Verification


def verify_candidate(lower32, upper32, theta32, checks: list[dict], horizon: int, cert_cfg: dict) -> dict:
    """Soundness checks of a float32 box: non-empty, contains theta, and certifies every retained task's guarantee
    (``checks``: one dict per task with its certificate model, live cells, inputs and guaranteed return)."""
    nonempty = all(bool((l <= u).all()) for l, u in zip(lower32, upper32))
    contains = all(bool(((t >= l) & (t <= u)).all()) for t, l, u in zip(theta32, lower32, upper32))
    values = []
    for c in checks:
        if c["guaranteed"] <= 0:
            values.append(None)  # a return is never negative: nothing to certify
            continue
        values.append(box_certificate(c["model"], c["live"], c["x"], (lower32, upper32), horizon, cert_cfg))
    certified = all(v is None or v >= c["guaranteed"] - 1e-12 for v, c in zip(values, checks))
    margins = [None if v is None else v - c["guaranteed"] for v, c in zip(values, checks)]
    return {"nonempty": nonempty, "contains_theta": contains, "certified_all_tasks": certified,
            "verified": bool(nonempty and contains and certified), "task_values": values, "task_margins": margins}


def box_measures(theta, lower, upper, relevant, max_width: float) -> dict:
    widths = torch.cat([(u - l)[r].double().reshape(-1) for l, u, r in zip(lower, upper, relevant)])
    finite = torch.isfinite(widths)
    moving = finite & (widths > 0)
    w = widths[moving]
    return {
        "relevant": int(widths.numel()), "movable": int(moving.sum()), "frozen": int((widths == 0).sum()),
        "unbounded": int((~finite).sum()),
        "geometric_mean_width": float(w.log().mean().exp()) if w.numel() else 0.0,
        "mean_width": float(widths[finite].mean()) if finite.any() else 0.0,
        "median_width": float(widths[finite].median()) if finite.any() else 0.0,
        "fraction_at_cap": float((widths[finite] >= max_width - 1e-9).double().mean()) if finite.any() else 0.0,
    }


def weighted_size(theta, lower, upper, scores, mask, max_width: float, direction=None) -> float:
    """mean_p beta~_p d_p / (max_width / 2) over the mask: the importance-weighted size of the box."""
    beta_n = imp.normalise(scores, mask)
    n = sum(int(m.sum()) for m in mask)
    total = sum(float((b * torch.where(m, d.clamp(max=max_width / 2), 0.0)).sum())
                for d, b, m in zip(displacement(theta, lower, upper, direction), beta_n, mask))
    return total / ((max_width / 2) * max(n, 1))


def linear_gain(theta, lower, upper, grad, cap: float) -> float:
    """max over the box of grad . (theta' - theta), each displacement capped at `cap` (free parameters are unbounded)."""
    total = 0.0
    for p, l, u, g in zip(theta, lower, upper, grad):
        up = (u.double() - p.double()).clamp(max=cap)
        down = (p.double() - l.double()).clamp(max=cap)
        total += float(torch.where(g > 0, g * up, -g * down).sum())
    return total


# ---------------------------------------------------------------------------------------------------------------------
# Construction


def pinned_by_outer(outer32) -> list[torch.Tensor] | None:
    """Coordinates of zero width in the outer region (they cannot move); None if there are none."""
    if outer32 is None:
        return None
    masks = [(u == l) for l, u in zip(*outer32)]
    return masks if any(bool(m.any()) for m in masks) else None


def build_candidates(theta, cert: dict, constructions: list[Construction], importances: dict, outer32, checks,
                     horizon: int, cert_cfg: dict, seed: int, exact=None, log=print) -> dict:
    """Run every construction and return the verified candidates and a record of every attempt.

    theta: float64 copy of the float32 actor (list per parameter). cert: {model, live, x, guaranteed} of the current
    task. importances: {(source, kind): (scores, direction or None)} as needed by the constructions. outer32: the
    float32 region the parameters lie in (None for the first task). checks: every retained task's certificate inputs
    (``verify_candidate``), the current task included."""
    model, live, x = cert["model"], cert["live"], cert["x"]
    theta32 = [t.float() for t in theta]
    free = _free_parameters(theta, x)
    relevant = [~f for f in free]
    outer64 = None if outer32 is None else tuple([t.double() for t in b] for b in outer32)
    pinned = pinned_by_outer(outer32)
    eligible = relevant if pinned is None else [r & ~p for r, p in zip(relevant, pinned)]
    task_cfg = {**cert_cfg, "guaranteed_source_reward": float(cert["guaranteed"])}
    max_width = float(cert_cfg["max_width"])
    candidates: list[Candidate] = []
    attempts: list[dict] = []
    for ci, con in enumerate(constructions):
        rec: dict = {"construction": ci, "label": con.label, **dataclasses.asdict(con)}
        frozen = pinned
        extra = None
        if con.kind != "maxlid":
            key = (con.source, con.importance)
            if key not in importances:
                raise KeyError(f"Importance {key} was not computed for construction {con.label}.")
            scores, direction = importances[key]
            rec["importance_summary"] = imp.summary(scores, eligible)
            if con.kind == "hard":
                which = "top" if con.freeze == "most" else "bottom"
                masks, info = imp.select_by_rank(scores, eligible, con.fraction, which, seed=seed * 7919 + ci)
                rec["selection"] = info
                frozen = masks if pinned is None else [m | p for m, p in zip(masks, pinned)]
                if not any(bool(m.any()) for m in frozen):
                    frozen = None
            else:
                movable = eligible
                extra = soft_objective(theta, scores, movable, con.sign, con.lam, max_width / 2,
                                       direction if con.directional else None)
        search_cfg = dict(task_cfg)
        if con.box_steps is not None:
            search_cfg["box_steps"] = int(con.box_steps)
        for key in ("checkpoint_every", "early_stop_patience", "early_stop_tol", "init_log_jitter", "init_seed"):
            value = getattr(con, key)
            if value:
                search_cfg[key] = value
        t0 = time.time()
        try:
            out = certify_source(theta, model, live, x, horizon, search_cfg, exact=exact, outer=outer64,
                                 frozen=frozen, extra_objective=extra)
        except RuntimeError as err:  # no certified box: record the failed attempt, never use it
            rec.update(certified=False, error=str(err), seconds=time.time() - t0)
            attempts.append(rec)
            log(f"[LID] {con.label}: no certified box ({err})")
            continue
        rec.update(certified=True, search_seconds=time.time() - t0, certificate={
            k: v for k, v in out["certificate"].items() if isinstance(v, (int, float, str, bool))})
        boxes = []
        box = out["box"]
        for ck in box.get("checkpoints", []) if box is not None else []:
            boxes.append(("checkpoint", ck["step"], ck["lower"], ck["upper"], ck["objective"]))
        if out["lower32"] is not None:
            boxes.append(("final", int(box["step"]), None, None, float(box["objective"])))
        rec["boxes"] = []
        for kind, step, lo64, up64, objective in boxes:
            t1 = time.time()
            if kind == "final":
                lo32, up32 = out["lower32"], out["upper32"]
            else:
                lo32, up32 = to_float32_box(lo64, up64)
            if outer32 is not None:  # explicit intersection; the search already kept the box inside it
                lo32 = [torch.maximum(a, b) for a, b in zip(lo32, outer32[0])]
                up32 = [torch.minimum(a, b) for a, b in zip(up32, outer32[1])]
            check = verify_candidate(lo32, up32, theta32, checks, horizon, cert_cfg)
            lo64v, up64v = [t.double() for t in lo32], [t.double() for t in up32]
            meta = {"construction": ci, "label": con.label, "kind": kind, "search_step": step,
                    "search_objective": objective, **box_measures(theta, lo64v, up64v, relevant, max_width),
                    **check, "verify_seconds": time.time() - t1}
            rec["boxes"].append({k: v for k, v in meta.items() if k not in ("label",)})
            if check["verified"]:
                candidates.append(Candidate(lo32, up32, meta))
            else:
                log(f"[LID] {con.label} {kind} step {step}: failed verification {check}")
        rec["seconds"] = time.time() - t0
        attempts.append(rec)
    candidates = _distinct(candidates)
    degenerate = not candidates
    if degenerate:  # the point box {theta}: the certificate of theta itself, always sound
        lo32, up32 = [t.clone() for t in theta32], [t.clone() for t in theta32]
        check = verify_candidate(lo32, up32, theta32, checks, horizon, cert_cfg)
        if not check["verified"]:
            raise RuntimeError(f"Even the point box fails verification: {check}")
        meta = {"construction": -1, "label": "point", "kind": "point", "search_step": 0, "search_objective": -math.inf,
                **box_measures(theta, [t.double() for t in lo32], [t.double() for t in up32], relevant, max_width),
                **check}
        candidates = [Candidate(lo32, up32, meta)]
        log("[LID] no construction produced a verified box: using the point box {theta} (degenerate)")
    return {"candidates": candidates, "attempts": attempts, "degenerate": degenerate,
            "certification_success": sum(a.get("certified", False) for a in attempts) / max(len(attempts), 1)}


def _distinct(candidates: list[Candidate]) -> list[Candidate]:
    """Drop exact duplicates (e.g. a final box equal to its last checkpoint), keeping the first."""
    kept: list[Candidate] = []
    for c in candidates:
        if not any(all(torch.equal(a, b) for a, b in zip(c.lower + c.upper, k.lower + k.upper)) for k in kept):
            kept.append(c)
    return kept
