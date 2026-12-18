"""EWC, SI, MAS, Policy Consolidation (PC) and Progress & Compress (P&C) for the sequential control-suite runners:
discrete SAC (run_voloshin_mountaincar_continual_rl.py, run_discrete_continual_rl.py --algo sac) and SB3 PPO
(run_discrete_continual_rl.py --algo ppo).

Ported from the FrozenLake pipeline's CRL baselines (purl/frozenlake/core/
methods/crl_baselines/{regularizers,policy_consolidation,progress_compress,progressive}.py), whose docstrings give the
papers and the reference code each follows. Only the differences from those PPO ports are listed below. As there, and
as LwF here, every method regularises or consolidates the actor (the policy that is evaluated) only.

EWC (Kirkpatrick et al., 2017), SI (Zenke et al., 2017), MAS (Aljundi et al., 2018): ``ImportanceRegulariser``.
- Penalties (theta = actor parameters; theta_k = parameters at the end of task k):
    EWC  (lambda / 2) sum_{k < current} sum_p F_k,p (theta_p - theta_k,p)^2      (one term per earlier task)
    SI   c sum_p Omega_p (theta_p - theta_prev,p)^2,  Omega <- relu(Omega + w / ((theta_end - theta_start)^2 + xi))
    MAS  lambda sum_p Omega_p (theta_p - theta_prev,p)^2,  Omega <- Omega + mean_s |d ||f(s)||_2^2 / d theta|
  The penalty's gradient is added to the actor's gradient after the backward pass, before the optimiser step (SAC: a
  step pre-hook on the actor's Adam; PPO: ContinualPPO's project_gradient hook, before gradient clipping). p.grad then
  still holds the unregularised gradient that SI's path integral w += -g * delta needs (delta = the step taken).
- EWC's Fisher diagonal is the exact categorical expectation E_s sum_a pi(a|s) (d log pi(a|s) / d theta)^2; the
  FrozenLake port samples one action per state, an unbiased estimate of the same quantity. EWC's Fisher and MAS's
  Omega use ``importance_samples`` (10,000) states drawn uniformly without replacement from the task's training states
  (SAC: the replay buffer, which holds the whole task; PPO: every rollout of the task).
- On the first task there is no penalty and the hooks only read, so task 1 is bitwise the plain learner's.
- After every task, each of these runs records sum F, sum Omega_SI and sum Omega_MAS for that task, whichever method
  it runs. SI's c and MAS's lambda are set from seed 0's task-1 record so that the penalty Hessian traces match EWC's:
  lambda_EWC sum F = 2 c sum Omega_SI = 2 lambda_MAS sum Omega_MAS. This is the FrozenLake 5x5 calibration rule.

PC (Kaplanis et al., 2019): ``cascade_loss`` is the FrozenLake port's loss (paper eqs. 7-9). The defaults are the
paper's: N = 8, omega = 4, omega_12 = 1, beta = 0.5, and hidden policy k has Adam at lr * omega^-k.
- PPO (``PolicyConsolidationPPO``) is the paper's setting. The clipped surrogate is replaced by the unclipped
  -E[ratio * A] (ContinualPPO.policy_loss_fn). The "old" policies are snapshots of all N policies taken when each
  rollout ends, so they equal the distributions recorded with the rollout. Hidden policies clip their gradients at
  PPO's max_grad_norm.
- SAC (``PolicyConsolidationSAC``) is an ADAPTATION, since PC is defined for PPO. The visible policy is SAC's actor,
  and its loss is SAC's actor loss plus the same cascade loss on the minibatch's states. SAC has no rollouts, so the
  "old" snapshot of the N policies is refreshed every ``pc_snapshot_every`` (256) actor updates. That is the number of
  updates PPO makes per rollout in the Acrobot PPO setting (4 epochs x 4096 / 64). Like SAC's actor, the hidden
  policies are not gradient-clipped.

P&C (Schwarz et al., 2018): a knowledge base (KB, the evaluated actor) plus an active column (AC) with lateral
adaptors from the KB (FrozenLake ``PNNColumn``, Avalanche's MLPAdapter). The AC is re-initialised at every task under
an isolated seed.
- Progress takes the first ``pnc_progress_fraction`` (1/2) of the task's environment steps. The AC is trained by the
  plain learner (SAC or PPO) with a fresh critic.
- Compress takes the rest. The frozen AC keeps acting, and the KB is distilled from it on states drawn from the task's
  states: KL(pi_AC || pi_KB) + (lambda / 2) sum gamma F* (theta_KB - theta_KB*)^2, with Adam at ``pnc_compress_lr``.
  - SAC: one KB step per environment step, on a SAC-sized minibatch from the replay buffer.
  - PPO: after every 4096 compress steps, as many KB steps as PPO takes per rollout, on minibatches from all of the
    task's states.
- After compress, F* <- gamma F* + F_task, normalised per tensor by its norm, and theta_KB* <- theta_KB, as in the
  FrozenLake port (continual_rl's online EWC). lambda = 1 is the 5x5-tuned value; gamma = 0.99.
- In SAC the AC comprises the actor, a re-initialised pair of twin critics with their targets, and a reset entropy
  temperature: a fresh SAC learner. The critics get no adaptors.
- In PPO the AC is a fresh SB3 policy (``PNCPolicy``). Its actor reads the KB through adaptors, and its critic is SB3's
  usual separate MLP. The adaptor into the output layer is folded into action_net: a Linear on [h2, relu(V3 alpha3 h2^KB)]
  equals W3 h2 + U3 relu(V3 alpha3 h2^KB) + b, with the two biases merged.

GEM (Lopez-Paz & Ranzato, 2017) and A-GEM (Chaudhry et al., 2019) on SAC: ``GemSAC`` (``--algo sac --method gem /
agem``; the PPO versions are ppo_continual_baselines.GemPPO). An ADAPTATION, since GEM re-evaluates the task's own
loss on stored transitions with the current model, and SAC's actor loss on an earlier task's states needs that
task's soft-Q values, which the critics stop tracking once the replay buffer is emptied at the task switch (the
critics only ever see the current task). The memory of task k therefore keeps, for ``gem_memory`` (256) states drawn
uniformly from its replay buffer at the end of the task, the actor inputs x, the soft-Q values min(Q1, Q2)(x, .) and
the temperature alpha of that moment; its reference loss is SAC's actor loss at those frozen targets,
    L_k(theta) = mean_s sum_a pi_theta(a|s) (alpha_k log pi_theta(a|s) - Q_k(s, a)),
whose gradient is the actor's old objective gradient. Before every actor Adam step (a step pre-hook), the current
actor gradient g is projected: GEM solves the paper's QP so that g~ . grad L_k >= 0 for every earlier task k
(``gem_project``, exact active-set dual); A-GEM projects onto the half-space of one reference gradient computed on
``agem_batch`` (256) states drawn from the union of the memories, only when g . g_ref < 0. The critics and the
temperature are untouched. On the first task there is no memory, so task 1 is bitwise the plain learner's.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, jacrev, vmap

METHODS = ("ewc", "si", "mas", "pc", "pnc", "gem", "agem")
SETTINGS = {
    "ewc": {"ewc_lambda": 5000.0, "importance_samples": 10_000},
    "si": {"si_c": float("nan"), "si_xi": 0.1},
    "mas": {"mas_lambda": float("nan"), "importance_samples": 10_000},
    "pc": {"pc_policies": 8, "pc_omega": 4.0, "pc_omega12": 1.0, "pc_beta": 0.5, "pc_snapshot_every": 256},
    "pnc": {"pnc_lambda": 1.0, "pnc_gamma": 0.99, "pnc_progress_fraction": 0.5, "pnc_compress_lr": 3e-4,
            "importance_samples": 10_000},
    "gem": {"gem_memory": 256, "agem_batch": 256},  # states kept per earlier task; A-GEM's reference batch
    "agem": {"gem_memory": 256, "agem_batch": 256},
}
LABELS = {"ewc": "EWC", "si": "SI", "mas": "MAS", "pc": "PC", "pnc": "P&C", "gem": "GEM", "agem": "A-GEM"}
TAG_IMPORTANCE, TAG_COMPRESS, TAG_COLUMN, TAG_GEM = 8, 9, 10, 11


def add_arguments(parser) -> None:
    seen = set()
    for method, settings in SETTINGS.items():
        for key, value in settings.items():
            if key not in seen:
                seen.add(key)
                parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value,
                                    help=f"{', '.join(m for m in METHODS if key in SETTINGS[m])}")


def method_settings(args, algo: str) -> dict:
    keys = [k for k in SETTINGS[args.method] if not (algo == "ppo" and k == "pc_snapshot_every")]
    return {k: getattr(args, k) for k in keys}


def validate(args, parser) -> None:
    if args.method == "si" and not (math.isfinite(args.si_c) and args.si_c > 0):
        parser.error("--method si needs --si-c > 0 (calibrated on seed 0, task 1; see control_crl_baselines.py)")
    if args.method == "mas" and not (math.isfinite(args.mas_lambda) and args.mas_lambda > 0):
        parser.error("--method mas needs --mas-lambda > 0 (calibrated on seed 0, task 1)")


def label(method: str, settings: dict, algo: str) -> str:
    if method == "ewc":
        return f"{algo} + EWC (lambda {settings['ewc_lambda']:g})"
    if method == "si":
        return f"{algo} + SI (c {settings['si_c']:g})"
    if method == "mas":
        return f"{algo} + MAS (lambda {settings['mas_lambda']:g})"
    if method == "pc":
        return f"{algo} + PC" + (" (adapted to SAC)" if algo == "SAC" else "")
    if method in ("gem", "agem"):
        return f"{algo} + {LABELS[method]}"
    return f"{algo} + P&C"


def private_rng(seed: int, tag: int) -> np.random.Generator:
    from purl.experiments import run_voloshin_mountaincar_rl as single_task

    return np.random.default_rng(np.random.SeedSequence([single_task.ACTION_SEED_TAG, seed, tag]))


def derived_seed(seed: int, task: int, tag: int) -> int:
    return int(np.random.SeedSequence([seed, task, tag]).generate_state(1)[0] % (2 ** 31))


class Records:
    """Per-task diagnostics, rewritten after every task (seed 0's task-1 record calibrates SI and MAS)."""

    def __init__(self, path: Path) -> None:
        self.path, self.rows = Path(path), []

    def add(self, row: dict) -> None:
        self.rows.append(row)
        self.path.write_text(json.dumps(self.rows, indent=1))


# ---------------------------------------------------------------------------
# Importances
# ---------------------------------------------------------------------------
def _params(actor: torch.nn.Module) -> dict:
    return {n: p.detach() for n, p in actor.named_parameters()}


def fisher_diagonal(actor: torch.nn.Module, x: torch.Tensor, chunk: int = 1024) -> list[torch.Tensor]:
    """E_s sum_a pi(a|s) (d log pi(a|s) / d theta)^2 over the rows of x, in actor.parameters() order."""
    params = _params(actor)

    def log_probs(p, xi):
        return torch.log_softmax(functional_call(actor, p, (xi.unsqueeze(0),)), dim=-1).squeeze(0)

    jac = vmap(jacrev(log_probs), in_dims=(None, 0))
    total = {n: torch.zeros_like(p) for n, p in params.items()}
    for i in range(0, len(x), chunk):
        xb = x[i:i + chunk]
        with torch.no_grad():
            probs = torch.softmax(functional_call(actor, params, (xb,)), dim=-1)
        for n, j in jac(params, xb).items():  # [B, A, *shape]
            w = probs.reshape(probs.shape + (1,) * (j.dim() - 2))
            total[n] += (w * j.detach() ** 2).sum((0, 1))
    return [total[n] / len(x) for n in params]


def mas_importance(actor: torch.nn.Module, x: torch.Tensor, chunk: int = 1024) -> list[torch.Tensor]:
    """mean_s |d ||f(s)||_2^2 / d theta| (per state, as in the paper), in actor.parameters() order."""
    params = _params(actor)

    def squared_norm(p, xi):
        return (functional_call(actor, p, (xi.unsqueeze(0),)) ** 2).sum()

    per_state = vmap(grad(squared_norm), in_dims=(None, 0))
    total = {n: torch.zeros_like(p) for n, p in params.items()}
    for i in range(0, len(x), chunk):
        for n, g in per_state(params, x[i:i + chunk]).items():
            total[n] += g.detach().abs().sum(0)
    return [total[n] / len(x) for n in params]


class ImportanceRegulariser:
    """EWC / SI / MAS on ``actor``'s parameters. Call before_step after backward and after_step after the step."""

    def __init__(self, method: str, actor: torch.nn.Module, coefficient: float, xi: float = 0.1) -> None:
        assert method in ("ewc", "si", "mas")
        self.method, self.actor, self.coef, self.xi = method, actor, float(coefficient), float(xi)
        self.params = list(actor.parameters())
        self.ewc: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
        self.omega = [torch.zeros_like(p) for p in self.params]
        self.anchor: list[torch.Tensor] | None = None
        self.w = [torch.zeros_like(p) for p in self.params]
        self.task_start = [p.detach().clone() for p in self.params]
        self._g: list[torch.Tensor] = []
        self._before: list[torch.Tensor] = []

    def start_task(self) -> None:
        self.w = [torch.zeros_like(p) for p in self.params]
        self.task_start = [p.detach().clone() for p in self.params]

    def before_step(self) -> None:
        self._g = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in self.params]
        self._before = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            if self.method == "ewc":
                for fisher, anchor in self.ewc:
                    for p, f, a in zip(self.params, fisher, anchor):
                        p.grad.add_(self.coef * f * (p - a))
            elif self.anchor is not None:
                for p, o, a in zip(self.params, self.omega, self.anchor):
                    p.grad.add_(2.0 * self.coef * o * (p - a))

    def after_step(self) -> None:
        with torch.no_grad():
            for w, g, before, p in zip(self.w, self._g, self._before, self.params):
                w.add_(-g * (p.detach() - before))

    def penalty(self) -> float:
        with torch.no_grad():
            if self.method == "ewc":
                return float(sum((self.coef / 2) * (f * (p - a) ** 2).sum()
                                 for fisher, anchor in self.ewc for p, f, a in zip(self.params, fisher, anchor)))
            if self.anchor is None:
                return 0.0
            return float(sum(self.coef * (o * (p - a) ** 2).sum()
                             for p, o, a in zip(self.params, self.omega, self.anchor)))

    def end_task(self, x: torch.Tensor) -> dict:
        """Consolidate the finished task; x = actor inputs of states drawn from its training states."""
        fisher = fisher_diagonal(self.actor, x)
        mas = mas_importance(self.actor, x)
        theta = [p.detach().clone() for p in self.params]
        si_task = [w / ((p - s) ** 2 + self.xi) for w, p, s in zip(self.w, theta, self.task_start)]
        record = {"sum_fisher": float(sum(f.sum() for f in fisher)),
                  "sum_omega_si": float(sum(torch.relu(o).sum() for o in si_task)),
                  "sum_omega_mas": float(sum(m.sum() for m in mas)), "n_states": int(len(x)),
                  "n_params": int(sum(p.numel() for p in self.params)), "penalty_at_end": self.penalty()}
        if self.method == "ewc":
            self.ewc.append((fisher, theta))
        elif self.method == "si":
            self.omega = [torch.relu(o + s) for o, s in zip(self.omega, si_task)]
            self.anchor = theta
        else:
            self.omega = [o + m for o, m in zip(self.omega, mas)]
            self.anchor = theta
        self.w = [torch.zeros_like(p) for p in self.params]
        return record


def calibration(record: dict, ewc_lambda: float) -> dict:
    """SI c and MAS lambda whose penalty Hessian traces match EWC's on the same task: lambda sum F = 2 c sum Omega."""
    target = ewc_lambda * record["sum_fisher"]
    return {"si_c": target / (2 * record["sum_omega_si"]), "mas_lambda": target / (2 * record["sum_omega_mas"])}


# ---------------------------------------------------------------------------
# Policy Consolidation
# ---------------------------------------------------------------------------
def kl_categorical(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """mean over states of KL(p || q) for log-probabilities [B, A]."""
    return (logp.exp() * (logp - logq)).sum(-1).mean()


def cascade_loss(cur: list[torch.Tensor], old: list[torch.Tensor], betas: list[float], omega: float,
                 omega12: float) -> torch.Tensor:
    """The FrozenLake port's PC loss without the policy-gradient term (paper eqs. 8-9)."""
    N = len(cur)
    loss = sum(betas[k] * kl_categorical(cur[k], old[k]) for k in range(N))
    if N > 1:
        loss = loss + omega12 * kl_categorical(cur[0], old[1])
        for k in range(1, N):
            loss = loss + omega * kl_categorical(cur[k], old[k - 1])
            if k < N - 1:
                loss = loss + kl_categorical(cur[k], old[k + 1])
    return loss


def kl_stacked(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """KL(p_k || q_k) per k for stacked log-probabilities [K, B, A] (mean over states)."""
    return (logp.exp() * (logp - logq)).sum(-1).mean(-1)


def cascade_loss_stacked(cur: torch.Tensor, old: torch.Tensor, betas: torch.Tensor, omega: float,
                         omega12: float) -> torch.Tensor:
    """cascade_loss for stacked [N, B, A] log-probabilities, with the same terms batched."""
    loss = (betas * kl_stacked(cur, old)).sum()
    if len(cur) > 1:
        loss = loss + omega12 * kl_stacked(cur[:1], old[1:2]).sum()
        loss = loss + omega * kl_stacked(cur[1:], old[:-1]).sum()
        loss = loss + kl_stacked(cur[1:-1], old[2:]).sum()
    return loss


def _frozen_copy(net: torch.nn.Module) -> torch.nn.Module:
    c = copy.deepcopy(net)
    for p in c.parameters():
        p.requires_grad_(False)
    return c


class _Cascade:
    """The N - 1 hidden policies of PC as one stacked network: copies of the actor (var_init='equal') whose parameters
    are stacked along a leading axis and evaluated with vmap, trained by one Adam with lr * omega^-k for policy k
    (torch.optim.Adam's update, with a per-policy step size), with optional per-policy gradient-norm clipping as
    torch.nn.utils.clip_grad_norm_. Equivalent to N - 1 modules with their own Adams; batched for speed."""

    def __init__(self, actor: torch.nn.Module, lr: float, n_policies: int, omega: float, omega12: float,
                 beta: float, betas=(0.9, 0.999), eps: float = 1e-8) -> None:
        from torch.func import stack_module_state

        self.N, self.omega, self.omega12 = int(n_policies), float(omega), float(omega12)
        self.betas = torch.tensor([float(beta) * self.omega ** k for k in range(self.N)])
        self.template = _frozen_copy(actor)  # structure only, for functional_call
        hidden = [copy.deepcopy(actor) for _ in range(self.N - 1)]
        params, _ = stack_module_state(hidden)
        self.params = {n: p.detach().clone().requires_grad_(True) for n, p in params.items()}
        self.lr = torch.tensor([lr * self.omega ** (-k) for k in range(1, self.N)])
        self.adam_betas, self.eps, self.t = betas, eps, 0
        self.m = {n: torch.zeros_like(p) for n, p in self.params.items()}
        self.v = {n: torch.zeros_like(p) for n, p in self.params.items()}
        self.old_visible: torch.nn.Module | None = None
        self.old_params: dict | None = None

    def hidden_logits(self, params: dict, x: torch.Tensor) -> torch.Tensor:
        """[N - 1, B, A]"""
        return vmap(lambda p: functional_call(self.template, p, (x,)))(params)

    def snapshot(self, visible: torch.nn.Module) -> None:
        """The "old" policies: the visible actor and the hidden policies as they are now."""
        self.old_visible = _frozen_copy(visible)
        self.old_params = {n: p.detach().clone() for n, p in self.params.items()}

    def loss(self, visible_logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            old = torch.cat([self.old_visible(x)[None], self.hidden_logits(self.old_params, x)])
        cur = torch.cat([visible_logits[None], self.hidden_logits(self.params, x)])
        return cascade_loss_stacked(F.log_softmax(cur, -1), F.log_softmax(old, -1), self.betas, self.omega,
                                    self.omega12)

    def step_hidden(self, max_grad_norm: float | None) -> None:
        grads = {n: p.grad for n, p in self.params.items()}
        if max_grad_norm is not None:
            norms = torch.sqrt(sum((g.reshape(g.shape[0], -1) ** 2).sum(1) for g in grads.values()))
            coef = torch.clamp(max_grad_norm / (norms + 1e-6), max=1.0)
            grads = {n: g * coef.view(-1, *[1] * (g.dim() - 1)) for n, g in grads.items()}
        self.t += 1
        b1, b2 = self.adam_betas
        bias1, bias2_sqrt = 1 - b1 ** self.t, math.sqrt(1 - b2 ** self.t)
        with torch.no_grad():
            for n, p in self.params.items():
                g, m, v = grads[n], self.m[n], self.v[n]
                m.lerp_(g, 1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                step = (self.lr / bias1).view(-1, *[1] * (p.dim() - 1))
                p.sub_(step * m / ((v.sqrt() / bias2_sqrt).add_(self.eps)))
                p.grad = None


# ---------------------------------------------------------------------------
# SAC methods (discrete SAC of run_voloshin_mountaincar_rl.py; buffer of state ids into agent.features)
# ---------------------------------------------------------------------------
class SACRegulariser:
    def __init__(self, agent, method: str, coefficient: float, xi: float, samples: int, seed: int,
                 records: Records) -> None:
        self.agent, self.samples, self.records = agent, int(samples), records
        self.reg = ImportanceRegulariser(method, agent.actor, coefficient, xi)
        self.rng = private_rng(seed, TAG_IMPORTANCE)
        agent.actor_optimizer.register_step_pre_hook(lambda *_: self.reg.before_step())
        agent.actor_optimizer.register_step_post_hook(lambda *_: self.reg.after_step())

    def start_task(self, k: int) -> None:
        self.reg.start_task()

    def update(self, t, states, actions, rewards, next_states, terminated) -> None:
        self.agent.update(states, actions, rewards, next_states, terminated)

    def end_task(self, k: int, buffer_states: np.ndarray) -> None:
        n = min(self.samples, len(buffer_states))
        ids = buffer_states[self.rng.choice(len(buffer_states), n, replace=False)]
        self.records.add({"task": k, **self.reg.end_task(self.agent.features[torch.as_tensor(ids)])})


class PolicyConsolidationSAC:
    def __init__(self, agent, n_policies: int, omega: float, omega12: float, beta: float, snapshot_every: int,
                 records: Records) -> None:
        self.agent, self.snapshot_every, self.records = agent, int(snapshot_every), records
        self.cascade = _Cascade(agent.actor, agent.args.learning_rate, n_policies, omega, omega12, beta)
        self.updates = 0

    def start_task(self, k: int) -> None:
        pass

    def update(self, t, states, actions, rewards, next_states, terminated) -> None:
        from purl.experiments import mountaincar_continual_baselines as baselines

        if self.updates % self.snapshot_every == 0:
            self.cascade.snapshot(self.agent.actor)
        x = self.agent.features[torch.as_tensor(states)]
        baselines.sac_update(self.agent, states, actions, rewards, next_states, terminated,
                             actor_extra=lambda logits: self.cascade.loss(logits, x))
        self.cascade.step_hidden(None)
        self.updates += 1

    def end_task(self, k: int, buffer_states: np.ndarray) -> None:
        x = self.agent.features[torch.as_tensor(buffer_states[-4096:])]
        with torch.no_grad():
            visible = F.log_softmax(self.agent.actor(x), -1)
            hidden = F.log_softmax(self.cascade.hidden_logits(self.cascade.params, x), -1)
            kls = [float(kl_categorical(visible, h)) for h in hidden]
        self.records.add({"task": k, "updates": self.updates, "kl_visible_to_hidden_k": kls})


class GemSAC:
    """GEM (``variant="gem"``) or A-GEM (``"agem"``) on SAC's actor; reference losses at frozen soft-Q targets (see the
    module docstring). The projection runs in a step pre-hook of the actor's Adam."""

    def __init__(self, agent, variant: str, memory_per_task: int, agem_batch: int, seed: int, records: Records) -> None:
        assert variant in ("gem", "agem")
        self.agent, self.variant, self.records = agent, variant, records
        self.M, self.batch = int(memory_per_task), int(agem_batch)
        self.rng = private_rng(seed, TAG_GEM)
        self.params = list(agent.actor.parameters())
        self.memories: list[dict] = []  # per earlier task: x (actor inputs), q (soft-Q targets), alpha [n, 1]
        self.steps = self.projections = 0
        agent.actor_optimizer.register_step_pre_hook(lambda *_: self.project())

    def start_task(self, k: int) -> None:
        self.steps = self.projections = 0

    def update(self, t, states, actions, rewards, next_states, terminated) -> None:
        self.agent.update(states, actions, rewards, next_states, terminated)

    def end_task(self, k: int, buffer_states: np.ndarray) -> None:
        n = min(self.M, len(buffer_states))
        ids = buffer_states[self.rng.choice(len(buffer_states), n, replace=False)]
        x = self.agent.features[torch.as_tensor(ids)].clone()
        with torch.no_grad():
            q = torch.min(self.agent.q1(x), self.agent.q2(x))
            alpha = float(self.agent.log_alpha.exp())
        self.records.add({"task": k, "actor_updates": self.steps, "projections": self.projections,
                          "memory_states": int(n), "alpha_at_end": alpha})
        self.memories.append({"x": x, "q": q, "alpha": torch.full((n, 1), alpha)})

    def memory_loss(self, mem: dict) -> torch.Tensor:
        logits = self.agent.actor(mem["x"])
        probs, log_probs = torch.softmax(logits, dim=1), torch.log_softmax(logits, dim=1)
        return (probs * (mem["alpha"] * log_probs - mem["q"])).sum(dim=1).mean()

    def memory_gradient(self, mem: dict) -> torch.Tensor:
        saved = [p.grad for p in self.params]
        for p in self.params:
            p.grad = None
        self.memory_loss(mem).backward()
        g = _flat_grad(self.params)
        for p, s in zip(self.params, saved):
            p.grad = s
        return g

    def project(self) -> None:
        if not self.memories:
            return
        from purl.experiments.ppo_continual_baselines import gem_project

        self.steps += 1
        g = _flat_grad(self.params)
        if self.variant == "agem":
            pool = {key: torch.cat([m[key] for m in self.memories]) for key in self.memories[0]}
            index = torch.as_tensor(self.rng.choice(len(pool["x"]), min(self.batch, len(pool["x"])), replace=False))
            g_ref = self.memory_gradient({key: value[index] for key, value in pool.items()})
            dot = float(g @ g_ref)
            if dot < 0:
                self.projections += 1
                _set_flat_grad(self.params, g - dot / float(g_ref @ g_ref + 1e-12) * g_ref)
            return
        G = torch.stack([self.memory_gradient(m) for m in self.memories])  # [K, P]
        if (G @ g >= 0).all():
            return
        self.projections += 1
        _set_flat_grad(self.params, gem_project(g, G))


def _flat_grad(params) -> torch.Tensor:
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])


def _set_flat_grad(params, g: torch.Tensor) -> None:
    i = 0
    for p in params:
        n = p.numel()
        p.grad = g[i:i + n].view_as(p).clone()
        i += n


class MLPAdapter(torch.nn.Module):
    """Avalanche ``MLPAdapter`` (one earlier column): U relu(V (alpha h))."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.V = torch.nn.Linear(in_features, out_features)
        self.alphas = torch.nn.Parameter(torch.randn(1))
        self.U = torch.nn.Linear(out_features, out_features)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.U(F.relu(self.V(self.alphas[0] * h)))


def kb_hidden(kb: torch.nn.Sequential, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        h1 = F.relu(kb[0](x))
        return h1, F.relu(kb[2](h1))


class ActiveColumn(torch.nn.Module):
    """Active column reading the frozen KB (a Linear/ReLU/Linear/ReLU/Linear Sequential) through adaptors."""

    def __init__(self, kb: torch.nn.Sequential) -> None:
        super().__init__()
        d, h, a = kb[0].in_features, kb[0].out_features, kb[4].out_features
        self.kb = [kb]  # not a submodule: its parameters belong to the KB
        self.l1, self.l2, self.l3 = torch.nn.Linear(d, h), torch.nn.Linear(h, h), torch.nn.Linear(h, a)
        self.a2, self.a3 = MLPAdapter(h, h), MLPAdapter(h, a)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k1, k2 = kb_hidden(self.kb[0], x)
        h2 = F.relu(self.l2(F.relu(self.l1(x))) + self.a2(k1))
        return self.l3(h2) + self.a3(k2)


def online_ewc_penalty(kb, fisher_star, anchor, lam: float, gamma: float) -> torch.Tensor:
    return (lam / 2.0) * sum((gamma * f * (p - a) ** 2).sum() for p, f, a in zip(kb.parameters(), fisher_star, anchor))


def consolidate_kb(kb, x, fisher_star, gamma: float):
    """F* <- gamma F* + F_task normalised per tensor by its norm; anchor <- theta_KB."""
    new = fisher_diagonal(kb, x)
    fisher = new if fisher_star is None else [gamma * f + n for f, n in zip(fisher_star, new)]
    return [f / torch.norm(f).clamp_min(1e-12) for f in fisher], [p.detach().clone() for p in kb.parameters()]


class ProgressCompressSAC:
    def __init__(self, agent, seed: int, steps_per_task: int, lam: float, gamma: float, progress_fraction: float,
                 compress_lr: float, samples: int, records: Records) -> None:
        self.agent, self.seed, self.records = agent, seed, records
        self.kb = agent.actor  # the knowledge base: the evaluated actor
        self.lam, self.gamma, self.compress_lr, self.samples = float(lam), float(gamma), float(compress_lr), int(samples)
        self.n_progress = int(round(progress_fraction * steps_per_task))
        self.fisher_star = self.anchor = None
        self.rng = private_rng(seed, TAG_IMPORTANCE)
        self.phase, self.task, self.kb_opt, self.kb_steps, self.kl = None, None, None, 0, float("nan")

    def start_task(self, k: int) -> None:
        """A fresh SAC learner (active column, twin critics and targets, entropy temperature); the KB is frozen."""
        agent, lr = self.agent, self.agent.args.learning_rate
        with torch.random.fork_rng():
            torch.manual_seed(derived_seed(self.seed, k, TAG_COLUMN))
            column = ActiveColumn(self.kb)
            for net in (agent.q1, agent.q2):
                for m in net.modules():
                    if isinstance(m, torch.nn.Linear):
                        m.reset_parameters()
        agent.q1_target.load_state_dict(agent.q1.state_dict())
        agent.q2_target.load_state_dict(agent.q2.state_dict())
        agent.critic_optimizer = torch.optim.Adam([*agent.q1.parameters(), *agent.q2.parameters()], lr=lr)
        with torch.no_grad():
            agent.log_alpha.zero_()
        agent.alpha_optimizer = torch.optim.Adam([agent.log_alpha], lr=lr)
        agent.actor = column
        agent.actor_optimizer = torch.optim.Adam(column.parameters(), lr=lr)
        self.phase, self.task, self.kb_steps = "progress", k, 0

    def update(self, t, states, actions, rewards, next_states, terminated) -> None:
        if t <= self.n_progress:
            self.agent.update(states, actions, rewards, next_states, terminated)
            return
        if self.phase == "progress":
            self.phase = "compress"
            self.kb_opt = torch.optim.Adam(self.kb.parameters(), lr=self.compress_lr)
        x = self.agent.features[torch.as_tensor(states)]
        with torch.no_grad():
            log_ac = F.log_softmax(self.agent.actor(x), -1)
        log_kb = F.log_softmax(self.kb(x), -1)
        kl = (log_ac.exp() * (log_ac - log_kb)).sum(-1).mean()  # KL(AC || KB)
        loss = kl if self.fisher_star is None else kl + online_ewc_penalty(
            self.kb, self.fisher_star, self.anchor, self.lam, self.gamma)
        self.kb_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.kb_opt.step()
        self.kb_steps += 1
        self.kl = float(kl)

    def probs(self, rows: torch.Tensor, k: int) -> np.ndarray:
        net = self.agent.actor if (self.phase == "progress" and k == self.task) else self.kb
        with torch.no_grad():
            return torch.softmax(net(rows), dim=1).numpy().astype(np.float64)

    def end_task(self, k: int, buffer_states: np.ndarray) -> None:
        n = min(self.samples, len(buffer_states))
        ids = buffer_states[self.rng.choice(len(buffer_states), n, replace=False)]
        self.fisher_star, self.anchor = consolidate_kb(self.kb, self.agent.features[torch.as_tensor(ids)],
                                                       self.fisher_star, self.gamma)
        self.records.add({"task": k, "progress_steps": self.n_progress, "kb_steps": self.kb_steps,
                          "final_compress_kl": self.kl})
        self.agent.actor = self.kb  # the saved "actor" is the KB
        self.phase = "done"


def make_sac_method(args, agent, records_path: Path):
    records = Records(records_path)
    if args.method in ("ewc", "si", "mas"):
        coef = {"ewc": args.ewc_lambda, "si": args.si_c, "mas": args.mas_lambda}[args.method]
        return SACRegulariser(agent, args.method, coef, args.si_xi, args.importance_samples, args.seed, records)
    if args.method == "pc":
        return PolicyConsolidationSAC(agent, args.pc_policies, args.pc_omega, args.pc_omega12, args.pc_beta,
                                      args.pc_snapshot_every, records)
    if args.method == "pnc":
        return ProgressCompressSAC(agent, args.seed, args.steps_per_task, args.pnc_lambda, args.pnc_gamma,
                                   args.pnc_progress_fraction, args.pnc_compress_lr, args.importance_samples, records)
    if args.method in ("gem", "agem"):
        return GemSAC(agent, args.method, args.gem_memory, args.agem_batch, args.seed, records)
    return None


# ---------------------------------------------------------------------------
# PPO methods (ppo_continual_baselines.ContinualPPO)
# ---------------------------------------------------------------------------
def rollout_observations(model) -> np.ndarray:
    obs = model.rollout_buffer.observations
    return np.asarray(obs, dtype=np.float32).reshape(-1, obs.shape[-1]).copy()


class RegulariserPPO:
    def __init__(self, model, actor, method: str, coefficient: float, xi: float, samples: int, seed: int,
                 records: Records) -> None:
        self.model, self.samples, self.records = model, int(samples), records
        self.reg = ImportanceRegulariser(method, actor, coefficient, xi)
        self.rng = private_rng(seed, TAG_IMPORTANCE)
        self.task, self.states = 0, []
        model.project_gradient = self.reg.before_step  # after backward, before gradient clipping
        model.policy.optimizer.register_step_post_hook(lambda *_: self.reg.after_step())

    def start_task(self, k: int) -> None:
        self.task, self.states = k, []
        self.reg.start_task()

    def on_rollout_end(self) -> None:
        self.states.append(rollout_observations(self.model))

    def end_task(self) -> None:
        states = np.concatenate(self.states)
        x = states[self.rng.choice(len(states), min(self.samples, len(states)), replace=False)]
        self.records.add({"task": self.task, **self.reg.end_task(torch.as_tensor(x))})
        self.states = []


class PolicyConsolidationPPO:
    def __init__(self, model, actor, n_policies: int, omega: float, omega12: float, beta: float,
                 records: Records) -> None:
        from purl.experiments import ppo_continual_baselines as ppo_baselines

        self.model, self.records, self.actor_logits = model, records, ppo_baselines.actor_logits
        self.cascade = _Cascade(actor, float(model.learning_rate), n_policies, omega, omega12, beta)
        self.actor, self.task = actor, 0
        model.policy_loss_fn = lambda advantages, ratio: -(advantages * ratio).mean()  # PC's unclipped objective
        model.extra_loss = self.loss
        model.policy.optimizer.register_step_post_hook(lambda *_: self.cascade.step_hidden(model.max_grad_norm))

    def start_task(self, k: int) -> None:
        self.task = k

    def on_rollout_end(self) -> None:
        self.cascade.snapshot(self.actor)

    def loss(self, rollout_data) -> torch.Tensor:
        obs = rollout_data.observations
        return self.cascade.loss(self.actor_logits(self.model.policy, obs), obs)

    def end_task(self) -> None:
        self.records.add({"task": self.task})


def make_ppo_method(args, model, actor, records_path: Path):
    records = Records(records_path)
    if args.method in ("ewc", "si", "mas"):
        coef = {"ewc": args.ewc_lambda, "si": args.si_c, "mas": args.mas_lambda}[args.method]
        return RegulariserPPO(model, actor, args.method, coef, args.si_xi, args.importance_samples, args.seed,
                              records)
    if args.method == "pc":
        return PolicyConsolidationPPO(model, actor, args.pc_policies, args.pc_omega, args.pc_omega12, args.pc_beta,
                                      records)
    raise ValueError(args.method)


def pnc_policy_class():
    """SB3 ActorCriticPolicy whose actor is an active column reading the KB (policy_kwargs: kb_ref=[kb])."""
    from stable_baselines3.common.policies import ActorCriticPolicy

    class PNCExtractor(torch.nn.Module):
        def __init__(self, kb: torch.nn.Sequential) -> None:
            super().__init__()
            d, h, a = kb[0].in_features, kb[0].out_features, kb[4].out_features
            self.kb = [kb]
            self.l1, self.l2 = torch.nn.Linear(d, h), torch.nn.Linear(h, h)
            self.a2 = MLPAdapter(h, h)
            # The output layer's adaptor without its U3, which action_net (a Linear on [h2, a3]) holds.
            self.V3, self.alpha3 = torch.nn.Linear(h, a), torch.nn.Parameter(torch.randn(1))
            self.critic = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU(), torch.nn.Linear(h, h),
                                              torch.nn.ReLU())
            self.latent_dim_pi, self.latent_dim_vf = h + a, h

        def forward_actor(self, x: torch.Tensor) -> torch.Tensor:
            k1, k2 = kb_hidden(self.kb[0], x)
            h2 = F.relu(self.l2(F.relu(self.l1(x))) + self.a2(k1))
            return torch.cat([h2, F.relu(self.V3(self.alpha3[0] * k2))], dim=1)

        def forward_critic(self, x: torch.Tensor) -> torch.Tensor:
            return self.critic(x)

        def forward(self, x: torch.Tensor):
            return self.forward_actor(x), self.forward_critic(x)

    class PNCPolicy(ActorCriticPolicy):
        def __init__(self, *args, kb_ref=None, **kwargs):
            self.kb_ref = kb_ref
            super().__init__(*args, **kwargs)

        def _build_mlp_extractor(self) -> None:
            self.mlp_extractor = PNCExtractor(self.kb_ref[0])

    return PNCPolicy
