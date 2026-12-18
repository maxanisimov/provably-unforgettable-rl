"""LwF and CLEAR for the sequential discrete SAC of run_voloshin_mountaincar_continual_rl.py.

Both act only from the second task on; on the first task they train exactly as plain SAC.

- LwF (Li & Hoiem, "Learning without Forgetting", ECCV 2016). No data from earlier tasks are kept. When task k
  starts, the actor is frozen as the "old model". Every actor update on task k then adds
  lambda * sum_{j < k} CE(softmax(f_old(s, j) / T), softmax(f(s, j) / T)), the distillation loss of the paper (with
  temperature T = 2), over the states s of the current task's minibatch, each given the id of an earlier task j.
  Only the actor is distilled: it is the policy being evaluated.

- CLEAR (Rolnick et al., "Experience Replay for Continual Learning", NeurIPS 2019). A memory keeps a reservoir sample
  of every earlier task's transitions, each with the network outputs recorded when it was collected (the actor's
  action probabilities and both critics' Q-values). From task 2 on, half of every SAC minibatch is drawn from the
  memory (the paper's 50/50 new/replay split). The SAC losses apply to the whole minibatch, and the replayed half
  adds the paper's behavioural cloning: policy cloning KL(mu || pi) with weight 0.01 and value cloning (the squared
  error of both critics' Q-values against the recorded ones) with weight 0.005. The paper's V-trace correction is
  for its on-policy IMPALA learner; SAC's losses are off-policy already.

``sac_update`` is ``DiscreteSAC.update`` of run_voloshin_mountaincar_rl.py line for line, with optional extra loss
terms on the critic and the actor; without them it gives bit-identical updates (checked by
``check_update_equivalence``).
"""

from __future__ import annotations

import copy

import numpy as np
import torch

LWF_DEFAULTS = {"lwf_lambda": 1.0, "lwf_temperature": 2.0}
CLEAR_DEFAULTS = {"clear_memory": 1_000_000, "clear_replay_fraction": 0.5, "clear_policy_cloning": 0.01,
                  "clear_value_cloning": 0.005}


def sac_update(agent, states, actions, rewards, next_states, terminated, critic_extra=None, actor_extra=None) -> None:
    """DiscreteSAC.update plus optional extra terms: critic_extra(q1_all, q2_all) and actor_extra(logits)."""
    F = torch.nn.functional
    args = agent.args
    states = torch.as_tensor(states)
    next_states = torch.as_tensor(next_states)
    obs = agent.features[states]
    next_obs = agent.features[next_states]
    actions = torch.as_tensor(actions)
    rewards = torch.as_tensor(rewards)
    terminated = torch.as_tensor(terminated)
    alpha = agent.log_alpha.exp().detach()

    with torch.no_grad():
        next_logits = agent.logits(next_states)
        next_probs = torch.softmax(next_logits, dim=1)
        next_log_probs = torch.log_softmax(next_logits, dim=1)
        next_q = torch.min(agent.q1_target(next_obs), agent.q2_target(next_obs))
        next_value = (next_probs * (next_q - alpha * next_log_probs)).sum(dim=1)
        target = rewards + args.gamma * (1.0 - terminated) * next_value
    index = actions[:, None]
    q1_all, q2_all = agent.q1(obs), agent.q2(obs)
    critic_loss = F.mse_loss(q1_all.gather(1, index).squeeze(1), target) + F.mse_loss(
        q2_all.gather(1, index).squeeze(1), target)
    if critic_extra is not None:
        critic_loss = critic_loss + critic_extra(q1_all, q2_all)
    agent.critic_optimizer.zero_grad()
    critic_loss.backward()
    agent.critic_optimizer.step()

    logits = agent.logits(states)
    probs = torch.softmax(logits, dim=1)
    log_probs = torch.log_softmax(logits, dim=1)
    with torch.no_grad():
        q = torch.min(agent.q1(obs), agent.q2(obs))
    actor_loss = (probs * (alpha * log_probs - q)).sum(dim=1).mean()
    if actor_extra is not None:
        actor_loss = actor_loss + actor_extra(logits)
    agent.actor_optimizer.zero_grad()
    actor_loss.backward()
    agent.actor_optimizer.step()

    entropy = -(probs * log_probs).sum(dim=1).detach()
    alpha_loss = (agent.log_alpha * (entropy - agent.target_entropy[states])).mean()
    agent.alpha_optimizer.zero_grad()
    alpha_loss.backward()
    agent.alpha_optimizer.step()

    with torch.no_grad():
        for net, target_net in ((agent.q1, agent.q1_target), (agent.q2, agent.q2_target)):
            for parameter, target_parameter in zip(net.parameters(), target_net.parameters()):
                target_parameter.mul_(1.0 - args.tau).add_(args.tau * parameter)


class LwF:
    """Distillation of the actor frozen at the start of the current task, on current-task states, under old task ids."""

    def __init__(self, agent, n_states: int, lam: float, temperature: float) -> None:
        self.agent, self.n_states, self.lam, self.T = agent, n_states, float(lam), float(temperature)
        self.old_actor = None
        self.old_tasks: list[int] = []

    def start_task(self, k: int) -> None:
        self.old_tasks = list(range(k))
        if k:
            self.old_actor = copy.deepcopy(self.agent.actor)
            for p in self.old_actor.parameters():
                p.requires_grad_(False)

    def actor_extra(self, batch_states: np.ndarray):
        if not self.old_tasks:
            return None
        s = torch.as_tensor(batch_states) % self.n_states

        def loss(_logits: torch.Tensor) -> torch.Tensor:
            total = 0.0
            for j in self.old_tasks:
                ids = j * self.n_states + s
                with torch.no_grad():
                    soft_old = torch.softmax(self.old_actor(self.agent.features[ids]) / self.T, dim=1)
                log_new = torch.log_softmax(self.agent.logits(ids) / self.T, dim=1)
                total = total - (soft_old * log_new).sum(dim=1).mean()
            return self.lam * total

        return loss


class ClearMemory:
    """Reservoir sample of earlier tasks' transitions with the network outputs recorded at collection time."""

    def __init__(self, capacity: int, n_actions: int, rng: np.random.Generator) -> None:
        self.capacity, self.rng, self.size, self.seen = int(capacity), rng, 0, 0
        self.fields = {
            "states": np.zeros(capacity, dtype=np.int64), "actions": np.zeros(capacity, dtype=np.int64),
            "rewards": np.zeros(capacity, dtype=np.float32), "next_states": np.zeros(capacity, dtype=np.int64),
            "terminated": np.zeros(capacity, dtype=np.float32),
            "probs": np.zeros((capacity, n_actions), dtype=np.float32),
            "q1": np.zeros((capacity, n_actions), dtype=np.float32),
            "q2": np.zeros((capacity, n_actions), dtype=np.float32),
        }

    def add_stream(self, batch: dict) -> None:
        """Offer a finished task's transitions, in collection order, to the reservoir (Vitter's algorithm R)."""
        n = len(batch["states"])
        free = min(self.capacity - self.size, n)
        if free:
            for key, value in batch.items():
                self.fields[key][self.size:self.size + free] = value[:free]
            self.size += free
        rest = np.arange(free, n)
        if rest.size:
            # Transition i of the stream (0-based overall index seen + i) replaces slot j ~ U{0..seen+i} if j < capacity.
            j = (self.rng.random(rest.size) * (self.seen + rest + 1)).astype(np.int64)
            keep = j < self.capacity
            slots, sources = j[keep], rest[keep]
            # A slot written several times keeps its last writer, as the sequential algorithm would.
            last = np.unique(slots[::-1], return_index=True)[1]
            slots, sources = slots[::-1][last], sources[::-1][last]
            for key, value in batch.items():
                self.fields[key][slots] = value[sources]
        self.seen += n

    def sample(self, rng: np.random.Generator, n: int) -> dict:
        index = rng.integers(0, self.size, n)
        return {key: value[index] for key, value in self.fields.items()}


def clear_extras(batch_half: int, memory_batch: dict, policy_weight: float, value_weight: float):
    """Behavioural cloning on the replayed rows batch_half: of the minibatch (critic and actor extras)."""
    mu = torch.as_tensor(memory_batch["probs"]).clamp_min(1e-12)
    q1_rec, q2_rec = torch.as_tensor(memory_batch["q1"]), torch.as_tensor(memory_batch["q2"])

    def critic_extra(q1_all, q2_all):
        F = torch.nn.functional
        return value_weight * (F.mse_loss(q1_all[batch_half:], q1_rec) + F.mse_loss(q2_all[batch_half:], q2_rec))

    def actor_extra(logits):
        log_pi = torch.log_softmax(logits[batch_half:], dim=1)
        return policy_weight * (mu * (mu.log() - log_pi)).sum(dim=1).mean()

    return critic_extra, actor_extra


def check_update_equivalence(agent_factory, n_updates: int = 50, seed: int = 0) -> bool:
    """sac_update without extras against DiscreteSAC.update: identical parameters after n_updates."""
    a, b = agent_factory(), agent_factory()
    rng = np.random.default_rng(seed)
    n = a.features.shape[0]
    for _ in range(n_updates):
        s, s2 = rng.integers(0, n, 256), rng.integers(0, n, 256)
        act = rng.integers(0, 3, 256)
        r = -np.ones(256, dtype=np.float32)
        d = (rng.random(256) < 0.05).astype(np.float32)
        a.update(s, act, r, s2, d)
        sac_update(b, s, act, r, s2, d)
    pairs = [(a.actor, b.actor), (a.q1, b.q1), (a.q2, b.q2), (a.q1_target, b.q1_target), (a.q2_target, b.q2_target)]
    same = all(torch.equal(p, q) for x, y in pairs for p, q in zip(x.parameters(), y.parameters()))
    return same and torch.equal(a.log_alpha, b.log_alpha)
