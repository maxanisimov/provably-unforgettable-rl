"""Gradient Episodic Memory (GEM; Lopez-Paz & Ranzato, 2017, NeurIPS) and Averaged GEM (A-GEM; Chaudhry et al.,
2019, ICLR) on the actor's PPO gradient.

Both keep an episodic memory per earlier task (``memory.TaskMemory``: the last ``memory_per_task`` transitions PPO
collected on it) and constrain each new gradient g so that, to first order, it does not increase the loss on the memory.

RL memory loss (adaptation, documented): in supervised GEM the memory loss is the training loss on stored examples. Here
the task loss is the policy-gradient objective, so the memory loss of task k is the truncated-importance-weighted
policy-gradient surrogate on its stored transitions,
    L_k(theta) = - mean_{(s, a, mu, A) in M_k} [ sg(min(pi_theta(a|s) / mu(a|s), 1)) * A * log pi_theta(a|s) ],
with mu the behaviour probability and A the normalised GAE advantage stored when the transition was collected. At
theta = the behaviour policy its gradient is PPO's policy gradient on that data; the old critics are discarded, so the
advantages are stale as the policy drifts, and the truncated ratio shrinks g_ref exactly when the policy has moved most.
This follows Continual World's A-GEM, which uses the RL learner's own losses on old-task samples (awarelab/
continual_world ``methods/agem.py``, consulted only: the repository has no license). Constraints act on the actor's
gradient after ``backward`` and before the joint gradient clipping and Adam; the guarantee g~ . g_ref >= 0 is about the
projected gradient, not Adam's step.

A-GEM (projection ported from Avalanche's ``AGEMPlugin.after_backward``, ContinualAI/avalanche, MIT, commit eb075be; the
official facebookresearch/agem is TF1, MIT, archived): g_ref is the gradient of the memory loss on one batch drawn from
the union of all memories; if g . g_ref < 0, g <- g - (g . g_ref / g_ref . g_ref) g_ref.

GEM (reimplemented from the paper, eqs. 10-11; the official facebookresearch/GradientEpisodicMemory is CC-BY-NC-4.0, and
mammoth's ``models/gem.py`` carries that license too, so neither is copied): with G the matrix of per-task memory
gradients g_k, if any g . g_k < 0 solve the dual QP
    min_v  1/2 v^T (G G^T + eps I) v + g^T G^T v   s.t.  v >= margin,
and use g~ = G^T v + g. ``margin`` (GEM's "memory strength", 0.5 in mammoth's default) biases towards backward transfer;
eps = 1e-3 is the official ridge. With at most K - 1 = 4 constraints the QP is solved exactly by enumerating active
sets in float64 (``gem_dual_active_set``); ``gem_dual_nnls`` solves it as a non-negative least-squares problem
(scipy) as a cross-check. Each step estimates g_k on ``task_batch`` transitions sampled from M_k (GEM uses the whole
memory; the subsample keeps the cost bounded).
"""

from __future__ import annotations

import itertools

import numpy as np
import scipy.linalg
import scipy.optimize
import torch
import torch.nn.functional as F

from purl.frozenlake.core.methods.crl_baselines.base import (
    ContinualMethod,
    actor_grads,
    flat,
    private_rng,
    write_flat,
)
from purl.frozenlake.core.methods.crl_baselines.memory import (
    TaskMemory,
    memory_bytes,
    sample_rows,
)
from purl.frozenlake.core.methods.crl_baselines.trainer import (
    RolloutBatch,
    StepContext,
    TrainStats,
)

TAG_MEMORY_SAMPLES = 21


def memory_pg_loss(actor: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    logp = F.log_softmax(actor(batch["obs"]), dim=-1).gather(-1, batch["actions"].unsqueeze(-1)).squeeze(-1)
    weight = torch.exp(logp.detach() - batch["logp"]).clamp(max=1.0)
    return -(weight * batch["adv"] * logp).mean()


def memory_gradient(actor: torch.nn.Module, params: list[torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Gradient of the memory loss w.r.t. params, via autograd.grad (leaves .grad untouched)."""
    return flat(list(torch.autograd.grad(memory_pg_loss(actor, batch), params)))


def agem_project(g: torch.Tensor, g_ref: torch.Tensor) -> tuple[torch.Tensor, bool]:
    dot = torch.dot(g, g_ref)
    if dot < 0:
        return g - g_ref * (dot / torch.dot(g_ref, g_ref)), True
    return g, False


def _dual_matrices(G: np.ndarray, g: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    P = G @ G.T
    P = 0.5 * (P + P.T) + eps * np.eye(len(G))
    return P, G @ g  # minimise 1/2 v^T P v + q^T v


def gem_dual_active_set(G: np.ndarray, g: np.ndarray, margin: float, eps: float = 1e-3,
                        tol: float = 1e-10) -> np.ndarray:
    """Exact solution of min 1/2 v^T P v + q^T v s.t. v >= margin by enumerating the active set (t <= ~10)."""
    P, q = _dual_matrices(G, g, eps)
    t = len(q)
    scale = max(1.0, float(np.abs(q).max()), float(np.abs(P).max()))
    for n_free in range(t, -1, -1):
        for free in itertools.combinations(range(t), n_free):
            free = list(free)
            fixed = [i for i in range(t) if i not in free]
            v = np.full(t, float(margin))
            if free:
                rhs = -(q[free] + P[np.ix_(free, fixed)] @ v[fixed]) if fixed else -q[free]
                v[free] = np.linalg.solve(P[np.ix_(free, free)], rhs)
                if (v[free] < margin - tol * scale).any():
                    continue
            grad = P @ v + q  # KKT multipliers of the active constraints
            if fixed and (grad[fixed] < -tol * scale).any():
                continue
            return v
    raise RuntimeError("GEM dual: no active set satisfies the KKT conditions.")


def gem_dual_nnls(G: np.ndarray, g: np.ndarray, margin: float, eps: float = 1e-3) -> np.ndarray:
    """The same QP as non-negative least squares: v = u + margin, 1/2 u^T P u + c^T u = 1/2 ||L^T u - b||^2 + const."""
    P, q = _dual_matrices(G, g, eps)
    c = q + P @ np.full(len(q), float(margin))
    Lc = np.linalg.cholesky(P)
    b = -scipy.linalg.solve_triangular(Lc, c, lower=True)
    u, _ = scipy.optimize.nnls(Lc.T, b)
    return u + margin


def gem_project(g: torch.Tensor, G: torch.Tensor, margin: float, eps: float = 1e-3) -> tuple[torch.Tensor, bool]:
    if bool((G @ g >= 0).all()):
        return g, False
    G64, g64 = G.double().cpu().numpy(), g.double().cpu().numpy()
    v = gem_dual_active_set(G64, g64, margin, eps)
    return torch.as_tensor(G64.T @ v + g64, dtype=g.dtype), True


class _EpisodicMemoryMethod(ContinualMethod):
    def __init__(self, cfg, run, actor):
        super().__init__(cfg, run, actor)
        self.memory_per_task = int(cfg.get("memory_per_task", 10240))
        self.memories: list[dict[str, torch.Tensor]] = []
        self.current = TaskMemory(self.memory_per_task)
        self.rng = private_rng(run.seed, TAG_MEMORY_SAMPLES)
        self.projections = 0
        self.constrained_steps = 0

    def before_task(self, j: int) -> None:
        super().before_task(j)
        self.current = TaskMemory(self.memory_per_task)

    def on_rollout(self, batch: RolloutBatch) -> None:
        self.current.add_rollout(batch)

    def after_task(self, j: int, stats: TrainStats) -> None:
        self.memories.append(self.current.finalize())

    def state_dict(self) -> dict:
        return {**super().state_dict(), "memories": self.memories, "rng": self.rng.bit_generator.state,
                "projections": self.projections, "constrained_steps": self.constrained_steps}

    def load_state_dict(self, state: dict, critic_template=None) -> None:
        super().load_state_dict(state, critic_template)
        self.memories = state["memories"]
        self.rng.bit_generator.state = state["rng"]
        self.projections, self.constrained_steps = state["projections"], state["constrained_steps"]

    def storage(self) -> dict:
        return {**super().storage(), "memory_transitions": int(sum(len(m["actions"]) for m in self.memories)),
                "memory_bytes": memory_bytes(self.memories)}


class AGEM(_EpisodicMemoryMethod):
    name = "agem"

    def __init__(self, cfg, run, actor):
        super().__init__(cfg, run, actor)
        self.ref_batch = int(cfg.get("ref_batch", 512))
        self.union: dict[str, torch.Tensor] | None = None

    def after_task(self, j: int, stats: TrainStats) -> None:
        super().after_task(j, stats)
        self.union = {k: torch.cat([m[k] for m in self.memories]) for k in self.memories[0]}

    def transform_gradients(self, ctx: StepContext) -> None:
        if self.union is None:
            return
        batch = sample_rows(self.union, self.ref_batch, self.rng)
        self.replayed_samples += len(batch["actions"])
        g_ref = memory_gradient(ctx.actor, ctx.actor_params, batch)
        g, projected = agem_project(actor_grads(ctx.actor_params), g_ref)
        self.constrained_steps += 1
        if projected:
            self.projections += 1
            with torch.no_grad():
                write_flat([p.grad for p in ctx.actor_params], g)

    def load_state_dict(self, state: dict, critic_template=None) -> None:
        super().load_state_dict(state, critic_template)
        if self.memories:
            self.union = {k: torch.cat([m[k] for m in self.memories]) for k in self.memories[0]}


class GEM(_EpisodicMemoryMethod):
    name = "gem"

    def __init__(self, cfg, run, actor):
        super().__init__(cfg, run, actor)
        self.task_batch = int(cfg.get("task_batch", 1024))
        self.margin = float(cfg.get("margin", 0.5))
        self.eps = float(cfg.get("eps", 1e-3))

    def transform_gradients(self, ctx: StepContext) -> None:
        if not self.memories:
            return
        G = []
        for memory in self.memories:
            batch = sample_rows(memory, self.task_batch, self.rng)
            self.replayed_samples += len(batch["actions"])
            G.append(memory_gradient(ctx.actor, ctx.actor_params, batch))
        g, projected = gem_project(actor_grads(ctx.actor_params), torch.stack(G), self.margin, self.eps)
        self.constrained_steps += 1
        if projected:
            self.projections += 1
            with torch.no_grad():
                write_flat([p.grad for p in ctx.actor_params], g)
