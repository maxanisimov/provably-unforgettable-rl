"""Memories for the replay-based baselines.

``TaskMemory``: the episodic memory of one task for A-GEM and GEM, holding the last ``capacity`` transitions PPO
collected on it. Each transition keeps its behaviour log-probability and the normalised GAE advantage it was trained
with, so the memory supports an importance-weighted policy-gradient loss later.

``SegmentReservoir``: CLEAR's replay buffer (Rolnick et al., 2019). Fixed-length trajectory segments are kept by
reservoir sampling over the whole stream of experience (all tasks, including the current one), via the random-key
scheme of AGI-Labs/continual_rl's ``ClearMonobeast.on_act_unroll_complete`` (MIT, commit f2754bb): every segment gets a
key u ~ U(0.001, 1), and a full buffer replaces its lowest key when the new key exceeds it, which keeps a uniform sample
of the stream. A segment stores what V-trace and the cloning losses need: observations, actions, rewards, done flags,
behaviour logits and behaviour values, and the observation that follows the segment (for the bootstrap value).
Both use the method's private generator only.
"""

from __future__ import annotations

import numpy as np
import torch

from purl.frozenlake.core.methods.crl_baselines.trainer import RolloutBatch


class TaskMemory:
    """The last ``capacity`` transitions of one task."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.chunks: list[dict[str, np.ndarray]] = []
        self.size = 0

    def add_rollout(self, batch: RolloutBatch) -> None:
        self.chunks.append({"obs": batch.obs.copy(), "actions": batch.actions.copy(), "logp": batch.logp.copy(),
                            "adv": batch.adv.detach().cpu().numpy().copy()})
        self.size += len(batch.actions)
        while self.chunks and self.size - len(self.chunks[0]["actions"]) >= self.capacity:
            self.size -= len(self.chunks.pop(0)["actions"])

    def finalize(self) -> dict[str, torch.Tensor]:
        data = {k: np.concatenate([c[k] for c in self.chunks])[-self.capacity:] for k in ("obs", "actions", "logp",
                                                                                          "adv")}
        return {"obs": torch.as_tensor(data["obs"], dtype=torch.float32),
                "actions": torch.as_tensor(data["actions"], dtype=torch.int64),
                "logp": torch.as_tensor(data["logp"], dtype=torch.float32),
                "adv": torch.as_tensor(data["adv"], dtype=torch.float32)}


def sample_rows(memory: dict[str, torch.Tensor], n: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
    size = len(memory["actions"])
    idx = torch.as_tensor(rng.choice(size, size=min(n, size), replace=False))
    return {k: v[idx] for k, v in memory.items()}


def memory_bytes(memories: list[dict[str, torch.Tensor]]) -> int:
    return int(sum(v.numel() * v.element_size() for m in memories for v in m.values()))


class SegmentReservoir:
    def __init__(self, capacity_transitions: int, segment_length: int, obs_dim: int, n_actions: int,
                 rng: np.random.Generator):
        self.L = int(segment_length)
        self.capacity = int(capacity_transitions) // self.L
        if self.capacity < 1:
            raise ValueError("The replay buffer must hold at least one segment.")
        self.rng = rng
        C, L = self.capacity, self.L
        self.obs = np.zeros((C, L, obs_dim), dtype=np.float32)
        self.actions = np.zeros((C, L), dtype=np.int64)
        self.rewards = np.zeros((C, L), dtype=np.float32)
        self.dones = np.zeros((C, L), dtype=np.float32)
        self.logits = np.zeros((C, L, n_actions), dtype=np.float32)
        self.values = np.zeros((C, L), dtype=np.float32)
        self.boot_obs = np.zeros((C, obs_dim), dtype=np.float32)
        self.task = np.full(C, -1, dtype=np.int64)
        self.keys = np.zeros(C)  # 0 = empty slot
        self.size = 0
        self.seen = 0

    def add_rollout(self, batch: RolloutBatch, task: int) -> None:
        """Cut the rollout into consecutive segments of L steps (a shorter remainder is dropped)."""
        T = len(batch.actions)
        for k in range(T // self.L):
            lo, hi = k * self.L, (k + 1) * self.L
            boot = batch.obs[hi] if hi < T else batch.last_obs
            key = self.rng.uniform(0.001, 1.0)
            self.seen += 1
            if self.size < self.capacity:
                slot = self.size
                self.size += 1
            else:
                slot = int(np.argmin(self.keys))
                if key <= self.keys[slot]:
                    continue
            self.keys[slot] = key
            self.obs[slot] = batch.obs[lo:hi]
            self.actions[slot] = batch.actions[lo:hi]
            self.rewards[slot] = batch.rewards[lo:hi]
            self.dones[slot] = batch.dones[lo:hi]
            self.logits[slot] = batch.logits[lo:hi]
            self.values[slot] = batch.values[lo:hi]
            self.boot_obs[slot] = boot
            self.task[slot] = task

    def sample(self, n_segments: int) -> dict[str, torch.Tensor]:
        idx = self.rng.choice(self.size, size=min(n_segments, self.size), replace=False)
        return {"obs": torch.as_tensor(self.obs[idx]), "actions": torch.as_tensor(self.actions[idx]),
                "rewards": torch.as_tensor(self.rewards[idx]), "dones": torch.as_tensor(self.dones[idx]),
                "logits": torch.as_tensor(self.logits[idx]), "values": torch.as_tensor(self.values[idx]),
                "boot_obs": torch.as_tensor(self.boot_obs[idx]), "task": torch.as_tensor(self.task[idx])}

    def task_counts(self) -> dict[int, int]:
        tasks, counts = np.unique(self.task[:self.size], return_counts=True)
        return {int(t): int(c) * self.L for t, c in zip(tasks, counts)}

    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in (self.obs, self.actions, self.rewards, self.dones, self.logits, self.values,
                                          self.boot_obs, self.task, self.keys)))

    def state_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("obs", "actions", "rewards", "dones", "logits", "values", "boot_obs",
                                              "task", "keys", "size", "seen")} | {"rng": self.rng.bit_generator.state}

    def load_state_dict(self, state: dict) -> None:
        for k in ("obs", "actions", "rewards", "dones", "logits", "values", "boot_obs", "task", "keys", "size", "seen"):
            setattr(self, k, state[k])
        self.rng.bit_generator.state = state["rng"]
