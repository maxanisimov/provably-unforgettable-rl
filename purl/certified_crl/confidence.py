"""Confidence sets of transition models from data, and robust values over them.

``kl_interval`` is a Chernoff (KL) interval for a Bernoulli mean. The sparse confidence set (``confidence_set``)
puts such an interval on every observed (s, a, s') of an ``ExactTaskModel``'s kernel, with a union bound over all
S * A * S entries, and a common upper end on the unobserved successors; ``worst_expectation`` takes the worst next-
state distribution in it (exact, or a sound lower bound with a window of lowest-valued states) and ``robust_bound``
the robust value over allowed action sets and the set. ``Kernel`` samples rollouts of a policy from a known kernel
(data for the set) and ``exact_set`` is the degenerate set of the true kernel, for checks.

The rest of the task can be learned from the same data too (``learned_task_spec``): a lower bound on the reward of
every pair (``reward_lower_bound``, known reward range), the goal states that some episode was seen to terminate in
(``observed_goals``) and a KL set of start distributions from the episode starts (``start_set``); ``robust_bound``
takes them as keyword overrides of the model's own reward, goal set and start distribution. The same set gives
upper bounds (``learned_upper_spec``, ``robust_upper_bound``): the best transitions, the upper end of the reward
interval, and every state not seen to continue an episode treated as a possible goal. ``ConfidenceModel`` bundles a
task as learned from data, with the interface the retention certificate uses (``retention.certify_task_confidence``)
and its count-based point estimate (``ConfidenceModel.empirical_model``) for the box search."""

from __future__ import annotations

import math

import numpy as np
import torch

DEFAULT_DELTA = 0.01
DELTA_SPLIT = {"transitions": 0.008, "reward": 0.001, "start": 0.001}  # learned task spec: DEFAULT_DELTA in total


def kl_interval(p_hat: torch.Tensor, n: torch.Tensor, log_term: float, iters: int = 50):
    """Chernoff interval {q : n kl(p_hat, q) <= log_term} for a Bernoulli mean, by bisection; [0, 1] where n = 0.
    The outer end of each bisection bracket is returned, so the interval can only be wider than the exact one."""
    def kl(p, q):
        q = q.clamp(1e-15, 1 - 1e-15)
        return torch.xlogy(p, p) - torch.xlogy(p, q) + torch.xlogy(1 - p, 1 - p) - torch.xlogy(1 - p, 1 - q)
    radius = log_term / n.clamp_min(1)
    lo_out, lo_in = torch.zeros_like(p_hat), p_hat.clone()
    hi_in, hi_out = p_hat.clone(), torch.ones_like(p_hat)
    for _ in range(iters):
        mid = (lo_out + lo_in) / 2
        inside = kl(p_hat, mid) <= radius
        lo_in, lo_out = torch.where(inside, mid, lo_in), torch.where(inside, lo_out, mid)
        mid = (hi_in + hi_out) / 2
        inside = kl(p_hat, mid) <= radius
        hi_in, hi_out = torch.where(inside, mid, hi_in), torch.where(inside, hi_out, mid)
    return torch.where(n > 0, lo_out, 0.0), torch.where(n > 0, hi_out, 1.0)

class Kernel:
    """CSR view of an ExactTaskModel's kernel (row s * A + a) for sampling and for the confidence set."""

    def __init__(self, m) -> None:
        self.crow = m.P.crow_indices().numpy()
        self.col = m.P.col_indices().numpy()
        val = m.P.values().numpy()
        self.S, self.A = m.n_states, m.n_actions
        self.rows = self.S * self.A
        self.row_of = np.repeat(np.arange(self.rows), np.diff(self.crow))
        self.cum = np.cumsum(val)
        self.row_lo = np.r_[0.0, self.cum][self.crow[:-1]]
        self.row_hi = self.cum[self.crow[1:] - 1]
        self_loop = (self.col == self.row_of // self.A) & (val > 1 - 1e-12)
        absorbing = np.bincount(self.row_of[self_loop] // self.A, minlength=self.S) == self.A
        self.episode_end = m.terminal.numpy() | absorbing  # goal, or an absorbing failure sink
        self.mu_cdf = np.cumsum(m.mu.numpy())
        self.horizon = m.horizon

    def collect(self, probs: np.ndarray, levels, seed: int, streams: int | None = None,
                episodes_per_stream: int = 10, with_starts: bool = False) -> list:
        """Counts per kernel entry after each of the nested data sizes `levels`, from rollouts of `probs` [S, A].

        The rollouts run as `streams` parallel episode streams, each advanced one step per iteration, so N
        transitions give every stream N / streams steps. By default there are few enough streams that each runs at
        least `episodes_per_stream` full-horizon episodes by the smallest level, so the counts follow whole episodes.
        Too many streams leave only the first steps of every episode. The earlier fixed 65,536 streams made 1M
        transitions the first 15 steps of 65,536 episodes; streams=65_536 reproduces that data.

        With `with_starts`, every snapshot is a pair (counts, starts): starts[s] counts the episodes begun in state s
        so far (every reset, including the ones drawn by the last step). The random draws are the same either way."""
        if streams is None:
            streams = max(1, min(65_536, int(min(levels)) // (episodes_per_stream * self.horizon)))
        rng = np.random.default_rng(np.random.SeedSequence([seed, 2_718_281]))
        act_cdf = np.cumsum(probs.astype(np.float64), -1)
        act_cdf[:, -1] = 1.0
        mu_cdf = self.mu_cdf / self.mu_cdf[-1]
        state = np.minimum(np.searchsorted(mu_cdf, rng.random(streams), side="right"), self.S - 1)
        starts = np.bincount(state, minlength=self.S).astype(np.int64)
        t = np.zeros(streams, dtype=np.int64)
        counts = np.zeros(len(self.col), dtype=np.int64)
        drawn, n_drawn = [], 0  # kernel entries since the last bincount (one bincount per step is slow for few streams)
        snapshots, collected = [], 0
        for level in levels:
            while collected < level:
                k = min(streams, level - collected)
                s = state[:k]
                a = np.minimum((rng.random(k)[:, None] > act_cdf[s]).sum(1), self.A - 1)
                r = s * self.A + a
                target = self.row_lo[r] + rng.random(k) * (self.row_hi[r] - self.row_lo[r])
                e = np.clip(np.searchsorted(self.cum, target, side="right"), self.crow[r], self.crow[r + 1] - 1)
                s2 = self.col[e]
                drawn.append(e)
                n_drawn += k
                if n_drawn >= 1 << 22:
                    counts += np.bincount(np.concatenate(drawn), minlength=len(counts))
                    drawn, n_drawn = [], 0
                t[:k] += 1
                done = self.episode_end[s2] | (t[:k] >= self.horizon)
                restart = np.minimum(np.searchsorted(mu_cdf, rng.random(k), side="right"), self.S - 1)
                if with_starts:
                    starts += np.bincount(restart[done], minlength=self.S)
                state[:k] = np.where(done, restart, s2)
                t[:k] = np.where(done, 0, t[:k])
                collected += k
            if drawn:
                counts += np.bincount(np.concatenate(drawn), minlength=len(counts))
                drawn, n_drawn = [], 0
            snapshots.append((counts.copy(), starts.copy()) if with_starts else counts.copy())
        return snapshots

COUNT_BOUNDS = ("union", "peeling")

def log_term(entries: int, n: int, delta: float, count_bound: str = "union") -> float:
    """x such that, with probability >= 1 - delta, every one of `entries` Bernoulli entries satisfies
    N kl(p_hat, p) <= x (both tails), N its random number of observations among n samples in total.

    union: a union bound over every count up to n, x = log(2 entries n / (delta / 2)) (the original).
    peeling: Garivier & Cappé (2011, Theorem 10, the KL-UCB deviation inequality): for one entry and one tail,
    P(N kl(p_hat, p) >= x) <= e ceil(x log n) exp(-x) at a fixed horizon n, for any previsible selection of the
    samples (the visits of (s, a) in a rollout); x is the smallest found with 2 entries e ceil(x log n) exp(-x) <=
    delta. Same set of entries, so it replaces the log n of the union by about log(e x log n)."""
    if count_bound == "union":
        return math.log(2 * entries * n / (delta / 2))
    if count_bound != "peeling":
        raise ValueError(f"count_bound must be one of {COUNT_BOUNDS}; got {count_bound!r}")
    fails = lambda x: 2 * entries * math.e * math.ceil(x * math.log(n)) * math.exp(-x) > delta
    lo, hi = 1.0, log_term(entries, n, delta, "union")
    while fails(hi):  # never for realistic n; keeps the search bracketed
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fails(mid) else (lo, mid)
    return hi

def confidence_set(kernel: Kernel, counts: np.ndarray, delta: float = DEFAULT_DELTA,
                   count_bound: str = "union") -> dict:
    """KL intervals on every observed (s, a, s') and the common upper end of the unobserved successors per pair;
    `count_bound` picks how the random visit counts enter the union bound (``log_term``)."""
    n_sa = np.bincount(kernel.row_of, weights=counts, minlength=kernel.rows)
    total = float(counts.sum())
    x = log_term(kernel.S * kernel.A * kernel.S, int(total), delta, count_bound)
    obs = counts > 0
    rows = kernel.row_of[obs]
    lo, hi = kl_interval(torch.tensor(counts[obs] / n_sa[rows]), torch.tensor(n_sa[rows]), x)
    _, hi0 = kl_interval(torch.zeros(kernel.rows, dtype=torch.float64), torch.tensor(n_sa), x)
    return {"row": torch.tensor(rows), "col": torch.tensor(kernel.col[obs]), "lo": lo, "hi": hi, "hi0": hi0,
            "log_term": x, "visited_pairs": int((n_sa > 0).sum())}

def worst_expectation(V: torch.Tensor, cs: dict, n_rows: int, window: int | None) -> tuple[torch.Tensor, float]:
    """min over the confidence set of E[V(S')] for every pair: lower ends first, then the free mass poured into the
    lowest-valued states (observed successors up to hi - lo, every other state up to hi0). Returns the values and the
    largest mass that fell past the window (placed at the next value: a lower bound)."""
    S = len(V)
    W = S - 1 if window is None else min(window, S - 1)
    order = torch.argsort(V)
    win, floor = order[:W], V[order[W]]
    pos = torch.full((S,), -1, dtype=torch.long)
    pos[win] = torch.arange(W)
    base = torch.zeros(n_rows, dtype=torch.float64).index_add_(0, cs["row"], cs["lo"] * V[cs["col"]])
    free = (1.0 - torch.zeros(n_rows, dtype=torch.float64).index_add_(0, cs["row"], cs["lo"])).clamp_min(0.0)
    cap = cs["hi0"][:, None].expand(n_rows, W).clone()
    inside = pos[cs["col"]] >= 0
    cap[cs["row"][inside], pos[cs["col"][inside]]] = (cs["hi"] - cs["lo"])[inside]
    cum = torch.cumsum(cap, 1)
    poured = torch.minimum(cap, (free[:, None] - (cum - cap)).clamp_min(0.0))
    leftover = (free - poured.sum(1)).clamp_min(0.0)
    return base + poured @ V[win] + leftover * floor, float(leftover.max())

def robust_values(m, cs: dict, allowed_live: torch.Tensor, gamma: float, window: int | None, *,
                  reward: torch.Tensor | None = None, terminal: torch.Tensor | None = None) -> tuple[torch.Tensor, float]:
    """L_0 with L_t = min over allowed actions of r + gamma * (worst expectation over the confidence set), and the
    largest mass that fell past the window. `reward` [S, A] and the goal mask `terminal` [S] default to the model's;
    states that are goals of the model but not of `terminal` may take any action."""
    reward = m.reward if reward is None else reward
    terminal = m.terminal if terminal is None else terminal
    allowed = torch.ones(m.n_states, m.n_actions, dtype=torch.bool)
    allowed[m.live] = allowed_live
    L = torch.zeros(m.n_states, dtype=torch.float64)
    floor_mass = 0.0
    for _ in range(m.horizon):
        W, f = worst_expectation(L, cs, m.n_states * m.n_actions, window)
        floor_mass = max(floor_mass, f)
        Q = reward + gamma * W.reshape(m.n_states, m.n_actions)
        L = torch.where(terminal, 0.0, torch.where(allowed, Q, math.inf).min(-1).values)
    return L, floor_mass

def worst_start(L: torch.Tensor, start: dict) -> float:
    """min of mu . L over the start set `start` (``start_set``), exact (every state in the window)."""
    value, _ = worst_expectation(L, start, 1, None)
    return float(value[0])

def robust_bound(m, cs: dict, allowed_live: torch.Tensor, gamma: float, window: int | None, *,
                 reward: torch.Tensor | None = None, terminal: torch.Tensor | None = None,
                 start: dict | None = None) -> tuple[float, float]:
    """mu . L_0 (``robust_values``), or its minimum over the start set `start`; reward, goal set and start
    distribution default to the model's (only the transitions learned). ``learned_task_spec`` gives all three."""
    L, floor_mass = robust_values(m, cs, allowed_live, gamma, window, reward=reward, terminal=terminal)
    return (float(m.mu @ L) if start is None else worst_start(L, start)), floor_mass

def start_set(starts: np.ndarray, n: int, delta: float = DEFAULT_DELTA) -> dict:
    """KL intervals on the start frequencies of the observed episode starts, as one row of a confidence set: union
    bound over all S states, both tails and every count up to n (the transitions, which bound the starts):
    x = log(2 S n / (delta / 2)); an unobserved state may carry up to 1 - exp(-x / n_0) each."""
    S, n0 = len(starts), int(starts.sum())
    x = math.log(2 * S * n / (delta / 2))
    obs = np.flatnonzero(starts)
    lo, hi = kl_interval(torch.tensor(starts[obs] / n0), torch.full((len(obs),), float(n0), dtype=torch.float64), x)
    _, hi0 = kl_interval(torch.zeros(1, dtype=torch.float64), torch.tensor([float(n0)], dtype=torch.float64), x)
    return {"row": torch.zeros(len(obs), dtype=torch.long), "col": torch.tensor(obs), "lo": lo, "hi": hi,
            "hi0": hi0, "log_term": x, "n_starts": n0}

def reward_interval(r_mean: np.ndarray, n_sa: np.ndarray, r_min: float, r_max: float, n: int,
                    delta: float = DEFAULT_DELTA) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided Hoeffding interval on the mean reward of every pair from its n_sa observed rewards (mean r_mean) in the
    known range [r_min, r_max], union bound over pairs, both tails and counts up to n: r_mean -+ (r_max - r_min)
    sqrt(x / (2 n_sa)), x = log(2 * pairs * n / delta), clipped to the range; [r_min, r_max] for unvisited pairs."""
    x = math.log(2 * len(n_sa) * n / delta)
    seen = n_sa > 0
    lower, upper = np.full(len(n_sa), float(r_min)), np.full(len(n_sa), float(r_max))
    width = (r_max - r_min) * np.sqrt(x / (2 * n_sa[seen]))
    lower[seen] = np.maximum(r_min, r_mean[seen] - width)
    upper[seen] = np.minimum(r_max, r_mean[seen] + width)
    return lower, upper

def reward_lower_bound(r_mean: np.ndarray, n_sa: np.ndarray, r_min: float, r_max: float, n: int,
                       delta: float = DEFAULT_DELTA) -> np.ndarray:
    """The lower end of ``reward_interval``."""
    return reward_interval(r_mean, n_sa, r_min, r_max, n, delta)[0]

def observed_goals(kernel: Kernel, counts: np.ndarray, goal: torch.Tensor) -> torch.Tensor:
    """Goal states that some observed transition entered (the episode terminated there). The others are treated as
    ordinary states, which can only lower a bound when every reward is <= 0."""
    entered = np.zeros(kernel.S, dtype=bool)
    entered[kernel.col[counts > 0]] = True
    return torch.tensor(entered) & goal

def possible_goals(kernel: Kernel, counts: np.ndarray, starts: np.ndarray, goal: torch.Tensor) -> torch.Tensor:
    """States that may be goals as far as the data show: all but the states seen not to end an episode (acted in,
    started in, or entered without the episode terminating). Treating them as goals (value 0, the largest possible
    when every reward is <= 0) can only raise an upper bound."""
    seen = np.zeros(kernel.S, dtype=bool)
    observed = counts > 0
    seen[kernel.col[observed]] = True
    seen[kernel.row_of[observed] // kernel.A] = True
    seen[starts > 0] = True
    return ~(torch.tensor(seen) & ~observed_goals(kernel, counts, goal))

def learned_task_spec(m, kernel: Kernel, counts: np.ndarray, starts: np.ndarray, delta_reward: float,
                      delta_start: float) -> tuple[dict, dict]:
    """Reward lower bounds, goal set and start set learned from the data: ``robust_bound`` keyword arguments, and
    diagnostics. The rewards observed are the model's own (deterministic) rewards, the reward range [min r, max r] of
    the task is known and must be <= 0 (so an unobserved goal may be treated as an ordinary state)."""
    r_min, r_max = float(m.reward.min()), float(m.reward.max())
    assert r_max <= 0.0, "unobserved goals are only a lower bound when every reward is <= 0"
    n = int(counts.sum())
    n_sa = np.bincount(kernel.row_of, weights=counts, minlength=kernel.rows)
    reward = torch.tensor(reward_interval(m.reward.reshape(-1).numpy(), n_sa, r_min, r_max, n, delta_reward)[0])
    terminal = observed_goals(kernel, counts, m.terminal)
    start = start_set(starts, n, delta_start)
    stats = {"n_starts": start["n_starts"], "start_cells": len(start["col"]),
             "start_mass_free": float(1.0 - start["lo"].sum()), "goals_seen": int(terminal.sum())}
    return {"reward": reward.reshape(m.n_states, m.n_actions), "terminal": terminal, "start": start}, stats

def learned_upper_spec(m, kernel: Kernel, counts: np.ndarray, starts: np.ndarray, delta_reward: float,
                       delta_start: float) -> dict:
    """``robust_upper_bound`` keyword arguments from the same confidence sets as ``learned_task_spec`` (the same
    events, so lower and upper bounds hold jointly): the upper end of the reward interval, every possible goal
    (``possible_goals``) and the start set."""
    r_min, r_max = float(m.reward.min()), float(m.reward.max())
    assert r_max <= 0.0, "a possible goal is only an upper bound when every reward is <= 0"
    n = int(counts.sum())
    n_sa = np.bincount(kernel.row_of, weights=counts, minlength=kernel.rows)
    reward = torch.tensor(reward_interval(m.reward.reshape(-1).numpy(), n_sa, r_min, r_max, n, delta_reward)[1])
    return {"reward": reward.reshape(m.n_states, m.n_actions), "terminal": possible_goals(kernel, counts, starts,
                                                                                            m.terminal),
            "start": start_set(starts, n, delta_start)}

def robust_upper_values(m, cs: dict, allowed_live: torch.Tensor, gamma: float, window: int | None, *,
                        reward: torch.Tensor | None = None, terminal: torch.Tensor | None = None):
    """U_0 with U_t = max over allowed actions of r + gamma * (best expectation over the confidence set): an upper
    bound on the value of every policy choosing allowed actions. The best expectation is minus the worst expectation of
    -U (the window then holds the highest-valued states; mass past it sits at the (W+1)-th highest value, an upper
    bound)."""
    reward = m.reward if reward is None else reward
    terminal = m.terminal if terminal is None else terminal
    allowed = torch.ones(m.n_states, m.n_actions, dtype=torch.bool)
    allowed[m.live] = allowed_live
    U = torch.zeros(m.n_states, dtype=torch.float64)
    floor_mass = 0.0
    for _ in range(m.horizon):
        W, f = worst_expectation(-U, cs, m.n_states * m.n_actions, window)
        floor_mass = max(floor_mass, f)
        Q = reward - gamma * W.reshape(m.n_states, m.n_actions)
        U = torch.where(terminal, 0.0, torch.where(allowed, Q, -math.inf).max(-1).values)
    return U, floor_mass

def robust_upper_bound(m, cs: dict, allowed_live: torch.Tensor, gamma: float, window: int | None, *,
                       reward: torch.Tensor | None = None, terminal: torch.Tensor | None = None,
                       start: dict | None = None) -> tuple[float, float]:
    """mu . U_0 (``robust_upper_values``), or its maximum over the start set `start`."""
    U, floor_mass = robust_upper_values(m, cs, allowed_live, gamma, window, reward=reward, terminal=terminal)
    return (float(m.mu @ U) if start is None else -worst_start(-U, start)), floor_mass

class ConfidenceModel:
    """One task as the learner knows it from rollout data (counts per kernel entry, episode starts): the confidence
    set of the transitions (delta_split["transitions"]) and the learned reward, goal set and start distribution.

    It offers what the retention certificate needs from a model: ``robust_greedy_value`` (the certified lower bound,
    undiscounted, over every policy choosing allowed actions), ``robust_upper_value``, ``horizon``, ``worst_return``,
    ``n_states``, ``n_actions`` and ``live``: the states not seen as goals, on which the policy is constrained.
    ``m`` supplies the state and action counts, the horizon, the known reward range and the signals the data carry
    (observed rewards, termination); its kernel, goal set and start distribution are not used."""

    def __init__(self, m, kernel: Kernel, counts: np.ndarray, starts: np.ndarray, window: int | None,
                 delta_split: dict | None = None, count_bound: str = "union") -> None:
        delta_split = DELTA_SPLIT if delta_split is None else delta_split
        self.n_states, self.n_actions, self.horizon = m.n_states, m.n_actions, m.horizon
        self.worst_return, self.window = m.worst_return, window
        self.cs = confidence_set(kernel, counts, delta_split["transitions"], count_bound)
        self.lower_spec, self.stats = learned_task_spec(m, kernel, counts, starts, delta_split["reward"],
                                                        delta_split["start"])
        self.upper_spec = learned_upper_spec(m, kernel, counts, starts, delta_split["reward"], delta_split["start"])
        self.terminal = self.lower_spec["terminal"]
        self.live = (~self.terminal).nonzero()[:, 0]
        self.reward = self.lower_spec["reward"]
        self.mu = torch.tensor(starts / starts.sum())
        self.stats.update(visited_pairs=self.cs["visited_pairs"], transitions=int(counts.sum()))
        self._kernel, self._counts = kernel, counts

    def robust_greedy_value(self, allowed_live: torch.Tensor) -> float:
        return robust_bound(self, self.cs, allowed_live, 1.0, self.window, **self.lower_spec)[0]

    def robust_upper_value(self, allowed_live: torch.Tensor) -> float:
        return robust_upper_bound(self, self.cs, allowed_live, 1.0, self.window, **self.upper_spec)[0]

    def empirical_model(self):
        """Count-based point estimate as an ExactTaskModel on the same states: empirical transition frequencies (an
        unvisited pair stays where it is, which with the lower reward is the worst case), the goals seen, the empirical
        start distribution and the lower reward per state. A search heuristic only: it certifies nothing."""
        import scipy.sparse as scipy_sparse

        from .exact_model import ExactTaskModel

        k = self._kernel
        n_sa = np.bincount(k.row_of, weights=self._counts, minlength=k.rows)
        observed = self._counts > 0
        rows, cols = k.row_of[observed], k.col[observed]
        vals = self._counts[observed] / n_sa[rows]
        unvisited = np.flatnonzero(n_sa == 0)
        P = scipy_sparse.csr_matrix((np.r_[vals, np.ones(len(unvisited))],
                                     (np.r_[rows, unvisited], np.r_[cols, unvisited // k.A])), shape=(k.rows, k.S))
        return ExactTaskModel(self.horizon, P_rows=P, terminal=self.terminal.numpy(), mu=self.mu.numpy(),
                              n_actions=self.n_actions, reward=self.reward.min(-1).values.numpy(),
                              worst_return=self.worst_return)

def exact_set(kernel: Kernel, m) -> dict:
    """The true kernel as a degenerate confidence set (lo = hi = P), to check worst_expectation against the model."""
    val = m.P.values()
    return {"row": torch.tensor(kernel.row_of), "col": torch.tensor(kernel.col), "lo": val.clone(), "hi": val.clone(),
            "hi0": torch.zeros(kernel.rows, dtype=torch.float64), "log_term": 0.0, "visited_pairs": kernel.rows}
