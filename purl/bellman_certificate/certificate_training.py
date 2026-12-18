"""Training the neural performance certificate B_phi (PyTorch).

Loss on a batch = w_reg * mean(c(e) e^2) / 100,  e = B(s) - (V_hat(s) - kappa),
                                                c = 1 if e > 0 else w_under
                + w_bell * mean(relu(eps - m(s)))
                + w_top  * mean of the largest top_frac of relu(eps - m(s))
                + w_res  * mean(m(s)^2) + w_neg_res * mean(relu(-m(s))^2)
                - w_init * E_mu[B(s0)]

With w_init = 1, w_top = 1/(1 - gamma), eps = 0 and a small top_frac, the last two terms
are a surrogate of the certified return E_mu[B] - eta/(1 - gamma); this surrogate is
invariant to shifting B by a constant (away from the goal), unlike the hinge alone,
which drives B towards the trivial certificate -1/(1 - gamma).
                + w_box  * mean(relu(eps_box - m_lo(S_i)))       (optional, IBP-aware)

* V_hat are Monte Carlo estimates of V^pi (discounted, no time limit); the offset kappa
  lowers the regression target so that it does not fight the margin term
  (B = V - kappa has margin >= kappa (1 - gamma)).
* m(s) = sum_a pi(a|s) Q^B(s, a) - B(s) is computed exactly (successors, termination flags
  and policy probabilities are precomputed; only B is trained).
* The optional box term differentiates the (non-rigorous float) IBP / mean-value margin
  bound of counterexample regions, which pushes B towards certifiability. The exported
  certificate is always re-verified with the sound numpy implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import mountain_car as mc
from .cert_task import DEFAULT_TASK, CertTask
from .networks import G3, H_CENTER, H_SCALE, MLP, policy_probs

OUT_SCALE = 50.0
OUT_BIAS = -50.0


class CertNet(nn.Module):
    """2 x 32 ReLU certificate; with energy=True its inputs are (x_hat, v_hat, H_hat)."""

    def __init__(self, hidden=(32, 32), energy: bool = False):
        super().__init__()
        self.energy = energy
        sizes = (3 if energy else 2,) + tuple(hidden) + (1,)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.register_buffer("center", torch.tensor(mc.CENTER, dtype=torch.float64))
        self.register_buffer("scale", torch.tensor(mc.HALF_WIDTH, dtype=torch.float64))

    def forward(self, s):
        h = (s - self.center) / self.scale
        if self.energy:
            e = 0.5 * s[..., 1] ** 2 + G3 * torch.sin(3.0 * s[..., 0])
            h = torch.cat([h, ((e - H_CENTER) / H_SCALE)[..., None]], dim=-1)
        for k, lin in enumerate(self.layers):
            h = lin(h)
            if k < len(self.layers) - 1:
                h = torch.relu(h)
        return h[..., 0] * OUT_SCALE + OUT_BIAS

    def to_mlp(self) -> MLP:
        ws = [lin.weight.detach().double().cpu().numpy().copy() for lin in self.layers]
        bs = [lin.bias.detach().double().cpu().numpy().copy() for lin in self.layers]
        ws[-1] = ws[-1] * OUT_SCALE
        bs[-1] = bs[-1] * OUT_SCALE + OUT_BIAS
        return MLP(ws, bs, mc.CENTER.copy(), mc.HALF_WIDTH.copy(), energy=self.energy)

    def load_mlp(self, net: MLP):
        with torch.no_grad():
            for k, lin in enumerate(self.layers):
                w, b = net.weights[k], net.biases[k]
                if k == len(self.layers) - 1:
                    w, b = w / OUT_SCALE, (b - OUT_BIAS) / OUT_SCALE
                lin.weight.copy_(torch.as_tensor(w))
                lin.bias.copy_(torch.as_tensor(b))


@dataclass
class BellmanData:
    """States with precomputed successors, termination flags and policy probabilities."""

    s: np.ndarray  # (N, 2)
    succ: np.ndarray  # (N, A, 2)
    done: np.ndarray  # (N, A) bool
    probs: np.ndarray  # (N, A) float64 softmax of the float32 observation

    @staticmethod
    def build(states: np.ndarray, policy: MLP, task: CertTask = DEFAULT_TASK) -> "BellmanData":
        """Successors under the task's point dynamics (the nominal model if learned)."""
        states = states[~task.is_terminal(states[:, 0], states[:, 1])]
        succ = np.empty((states.shape[0], mc.N_ACTIONS, 2))
        done = np.empty((states.shape[0], mc.N_ACTIONS), bool)
        for a in range(mc.N_ACTIONS):
            x2, v2, d = task.step(states[:, 0], states[:, 1], a)
            succ[:, a, 0], succ[:, a, 1], done[:, a] = x2, v2, d
        probs = policy_probs(policy, states).astype(np.float64)
        return BellmanData(states, succ, done, probs)

    def concat(self, other: "BellmanData") -> "BellmanData":
        return BellmanData(*(np.concatenate([getattr(self, f), getattr(other, f)])
                             for f in ("s", "succ", "done", "probs")))

    def torch(self):
        return tuple(torch.as_tensor(getattr(self, f)) for f in ("s", "succ", "done", "probs"))


def margin_torch(net: CertNet, s, succ, done, probs):
    b = net(s)
    bn = net(succ.reshape(-1, 2)).reshape(succ.shape[0], succ.shape[1])
    q = -1.0 + mc.GAMMA * torch.where(done, torch.zeros_like(bn), bn)
    return (probs * q).sum(1) - b


def train_certificate(
    net: CertNet,
    reg_states: np.ndarray,
    reg_targets: np.ndarray,
    bell: BellmanData,
    steps: int = 20000,
    batch: int = 4096,
    lr: float = 1e-3,
    kappa: float = 2.0,
    eps: float = 0.02,
    w_reg: float = 1.0,
    w_bell: float = 10.0,
    w_top: float = 0.0,
    top_frac: float = 0.01,
    w_res: float = 0.0,
    w_init: float = 0.0,
    w_under: float = 1.0,
    w_neg_res: float = 0.0,
    bell_weights: np.ndarray | None = None,
    seed: int = 0,
    log_every: int = 1000,
    lr_final: float = 1e-5,
    verbose: bool = True,
    task: CertTask = DEFAULT_TASK,
):
    """Adam with cosine learning-rate decay. Returns a list of log dicts."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net.double()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr_final)
    rs = torch.as_tensor(reg_states)
    rt = torch.as_tensor(reg_targets - kappa)
    bs, bsucc, bdone, bprobs = bell.torch()
    nb = bs.shape[0]
    if bell_weights is None:
        p_bell = None
    else:
        p_bell = bell_weights / bell_weights.sum()
    logs = []
    for it in range(steps):
        i = torch.as_tensor(rng.integers(0, rs.shape[0], batch))
        j = torch.as_tensor(rng.choice(nb, batch, p=p_bell) if p_bell is not None
                            else rng.integers(0, nb, batch))
        err = net(rs[i]) - rt[i]
        # asymmetric regression: over-estimating V is what breaks a lower bound
        reg = (torch.where(err > 0, 1.0, w_under) * err**2).mean() / 100.0
        m = margin_torch(net, bs[j], bsucc[j], bdone[j], bprobs[j])
        h = torch.relu(eps - m)
        hinge = h.mean()
        loss = w_reg * reg + w_bell * hinge
        if w_init > 0:  # reward tightness at the initial states: -E_mu[B(s0)]
            x0 = torch.as_tensor(task.start.sample(1024, rng)[0])
            s0 = torch.stack([x0, torch.zeros_like(x0)], 1)
            loss = loss - w_init * net(s0).mean()
        if w_neg_res > 0:  # squared negative part of the residual
            loss = loss + w_neg_res * (torch.relu(-m) ** 2).mean()
        if w_res > 0:  # squared Bellman residual (residual-gradient policy evaluation)
            loss = loss + w_res * (m**2).mean()
        if w_top > 0:  # emphasise the worst violations (a soft sup-norm)
            k = max(1, int(top_frac * batch))
            loss = loss + w_top * torch.topk(h, k).values.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (it + 1) % log_every == 0 or it == steps - 1:
            with torch.no_grad():
                rec = dict(step=it + 1, loss=float(loss), reg_rmse=float(np.sqrt(100 * float(reg))),
                           hinge=float(hinge), frac_violating=float((m < eps).double().mean()),
                           min_margin=float(m.min()))
            logs.append(rec)
            if verbose:
                print("  ", rec, flush=True)
    return logs


@torch.no_grad()
def margins_numpy(net: CertNet, bell: BellmanData, chunk: int = 200_000) -> np.ndarray:
    out = []
    for i in range(0, bell.s.shape[0], chunk):
        t = [torch.as_tensor(getattr(bell, f)[i:i + chunk]) for f in ("s", "succ", "done", "probs")]
        out.append(margin_torch(net, *t).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_certificate_td(
    net: CertNet,
    data: BellmanData,
    v_hat: np.ndarray,
    steps: int = 30000,
    batch: int = 4096,
    lr: float = 3e-4,
    lr_final: float = 1e-5,
    kappa: float = 0.0,
    margin: float = 0.0,
    w_under: float = 0.3,
    target_every: int = 100,
    w_top: float = 0.0,
    top_frac: float = 0.002,
    sample_weights: np.ndarray | None = None,
    seed: int = 0,
    log_every: int = 2000,
    verbose: bool = True,
):
    """Capped TD policy evaluation from below.

    The operator G(B) = min(V_hat - kappa, T^pi B - margin) is a monotone gamma-contraction;
    its fixed point B* satisfies B* <= T^pi B* - margin (an exact sub-solution with margin)
    and is the largest such function below V_hat - kappa. We fit B to G(B_target) with an
    asymmetric squared loss (over-shooting the target costs 1, under-shooting w_under), with
    a target network refreshed every `target_every` steps. States with unknown V_hat
    (NaN) use the uncapped target T^pi B_target - margin.
    """
    import copy

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net.double()
    target = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr_final)
    s, succ, done, probs = data.torch()
    cap = torch.as_tensor(np.where(np.isnan(v_hat), np.inf, v_hat - kappa))
    n = s.shape[0]
    p = None if sample_weights is None else sample_weights / sample_weights.sum()
    logs = []
    for it in range(steps):
        if it % target_every == 0:
            target.load_state_dict(net.state_dict())
        j = torch.as_tensor(rng.choice(n, batch, p=p) if p is not None else rng.integers(0, n, batch))
        with torch.no_grad():
            bn = target(succ[j].reshape(-1, 2)).reshape(batch, -1)
            tq = (probs[j] * (-1.0 + mc.GAMMA * torch.where(done[j], torch.zeros_like(bn), bn))).sum(1)
            tgt = torch.minimum(cap[j], tq - margin)
        b = net(s[j])
        err = b - tgt
        loss = (torch.where(err > 0, 1.0, w_under) * err**2).mean()
        if w_top > 0:
            m = margin_torch(net, s[j], succ[j], done[j], probs[j])
            k = max(1, int(top_frac * batch))
            loss = loss + w_top * torch.topk(torch.relu(margin - m), k).values.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (it + 1) % log_every == 0 or it == steps - 1:
            with torch.no_grad():
                m = margin_torch(net, s[j], succ[j], done[j], probs[j])
                rec = dict(step=it + 1, loss=float(loss), frac_negative=float((m < 0).double().mean()),
                           min_margin=float(m.min()), q001=float(torch.quantile(m, 0.001)),
                           mean_err=float(err.mean()))
            logs.append(rec)
            if verbose:
                print("  ", rec, flush=True)
    return logs
