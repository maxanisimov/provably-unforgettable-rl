"""Lookahead buffer: a few transitions from the upcoming task, for estimating which parameters matter to it.

The buffer is collected by interacting with the next task's *training* environment (the same environment PPO will
train on, with the rewards the learner observes there); no transition matrix, reward table or other model of the next
task is read. The behaviour policy is the current actor theta_j sampled at temperature 1, i.e. the policy PPO would
start the next task with. Randomness comes from private generators (a torch.Generator for the actions and the
environment's own seeded generator), and every PPO run reseeds the global generators (``ppo_utils.set_seed``), so
collecting a buffer does not change any later random stream.

Lookahead experiments are a separate setting with extra information. Their transitions count towards the next task's
interaction budget (the runner shortens the next task's PPO run by the buffer size when ``charge_to_ppo_budget``).
"""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def collect_lookahead_buffer(actor: torch.nn.Module, env, n_transitions: int, seed: int,
                             temperature: float = 1.0) -> dict:
    """n_transitions steps of softmax(actor(s) / temperature) in `env`; resets at episode ends."""
    gen = torch.Generator().manual_seed(int(seed))
    obs, _ = env.reset(seed=int(seed))
    keys = ("states", "actions", "rewards", "logp", "terminated", "truncated", "dones", "safe")
    buf: dict[str, list] = {k: [] for k in keys}
    episodes = 0
    for _ in range(int(n_transitions)):
        logits = actor(torch.as_tensor(obs, dtype=torch.float32)[None])[0]
        log_probs = torch.log_softmax(logits / float(temperature), -1)
        action = int(torch.multinomial(log_probs.exp(), 1, generator=gen))
        next_obs, reward, terminated, truncated, info = env.step(action)
        buf["states"].append(np.asarray(obs, dtype=np.float32).copy())
        buf["actions"].append(action)
        buf["rewards"].append(float(reward))
        buf["logp"].append(float(log_probs[action]))
        buf["terminated"].append(float(terminated))
        buf["truncated"].append(float(truncated))
        buf["dones"].append(bool(terminated or truncated))
        buf["safe"].append(float(info.get("safe", 1.0)))
        obs = next_obs
        if terminated or truncated:
            episodes += 1
            obs, _ = env.reset()
    env.close()
    out = {k: np.asarray(v) for k, v in buf.items()}
    out["states"] = out["states"].astype(np.float32)
    out.update(temperature=float(temperature), seed=int(seed), transitions=int(n_transitions), episodes=episodes,
               behaviour_policy=f"current actor theta_j, softmax at temperature {float(temperature):g}")
    return out
