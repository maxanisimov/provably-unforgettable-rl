"""Progressive Neural Networks (PNN; Rusu et al., 2016, arXiv:1606.04671) for the 3-128-128-4 actor.

Each task k gets a new column (the actor architecture). Column k receives lateral connections from the same-depth hidden
activations of every earlier column into each of its layers after the first, including the output layer (Rusu et al.,
eq. 1-2):
    h_i^(k) = f( W_i^(k) h_{i-1}^(k) + U_i^(k) relu( V_i^(k) [alpha_i^(k:j) h_{i-1}^(j)]_{j<k} ) ).
The non-linear adapter (alpha, V, ReLU, U) is ported from Avalanche's ``MLPAdapter`` (ContinualAI/avalanche,
``avalanche/models/pnn.py``, MIT, commit eb075be), including its alpha initialisation (``torch.randn``); Avalanche's
classifier head has no laterals, whereas this policy's output layer gets them as in Rusu et al. Earlier columns are
frozen when a new one is added, so every earlier task's policy is reproduced exactly; inference on task i runs columns
1..i and reads column i (task-aware inference: the task identity selects the column). Column 1 is the shared seeded
actor itself, so task 1 trains exactly as fine-tuning does. New columns are built under an isolated seed and, being
freshly initialised, train with the first task's PPO settings (``ppo_first``). The critic is the task's fresh critic.
Parameters grow with every task (reported in ``storage``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from purl.frozenlake.core.methods.crl_baselines.base import (
    ContinualMethod,
    build_isolated,
    derived_seed,
    n_params,
)
from purl.frozenlake.core.methods.crl_baselines.trainer import (
    continual_ppo_train,
)

TAG_COLUMN = 31


class MLPAdapter(torch.nn.Module):
    """Avalanche ``MLPAdapter``: U relu(V [alpha_j h_j]_j) over the earlier columns' activations."""

    def __init__(self, in_features: int, out_features: int, num_prev_modules: int):
        super().__init__()
        self.num_prev_modules = num_prev_modules
        self.V = torch.nn.Linear(in_features * num_prev_modules, out_features)
        self.alphas = torch.nn.Parameter(torch.randn(num_prev_modules))
        self.U = torch.nn.Linear(out_features, out_features)

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        assert len(xs) == self.num_prev_modules
        x = torch.cat([self.alphas[i] * el for i, el in enumerate(xs)], dim=1)
        return self.U(F.relu(self.V(x)))


class PNNColumn(torch.nn.Module):
    def __init__(self, layers: list[torch.nn.Linear], num_prev: int):
        super().__init__()
        self.l1, self.l2, self.l3 = layers
        self.num_prev = num_prev
        if num_prev > 0:
            self.a2 = MLPAdapter(self.l1.out_features, self.l2.out_features, num_prev)
            self.a3 = MLPAdapter(self.l2.out_features, self.l3.out_features, num_prev)

    def forward(self, x, prev_h1: list[torch.Tensor], prev_h2: list[torch.Tensor]):
        h1 = F.relu(self.l1(x))
        z2 = self.l2(h1)
        if self.num_prev:
            z2 = z2 + self.a2(prev_h1)
        h2 = F.relu(z2)
        out = self.l3(h2)
        if self.num_prev:
            out = out + self.a3(prev_h2)
        return h1, h2, out

    def ordered_parameters(self) -> list[torch.Tensor]:
        """Column weights first, in the Sequential actor's order, then the adapters."""
        params = [self.l1.weight, self.l1.bias, self.l2.weight, self.l2.bias, self.l3.weight, self.l3.bias]
        if self.num_prev:
            params += list(self.a2.parameters()) + list(self.a3.parameters())
        return params


class PNNView(torch.nn.Module):
    """Logits of column k (0-based), computing the earlier columns it reads from."""

    def __init__(self, columns: torch.nn.ModuleList, k: int):
        super().__init__()
        self.columns, self.k = columns, k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1s: list[torch.Tensor] = []
        h2s: list[torch.Tensor] = []
        for c in range(self.k):
            with torch.no_grad():
                h1, h2, _ = self.columns[c](x, h1s[:c], h2s[:c])
            h1s.append(h1)
            h2s.append(h2)
        return self.columns[self.k](x, h1s, h2s)[2]


class PNN(ContinualMethod):
    name = "pnn"
    shared_policy = False
    task_id_required_at_inference = True

    def __init__(self, cfg, run, actor):
        super().__init__(cfg, run, actor)
        layers = [m for m in actor if isinstance(m, torch.nn.Linear)]
        if len(layers) != 3 or not all(isinstance(m, torch.nn.ReLU) for m in list(actor)[1::2]):
            raise ValueError("PNN expects the 3-layer ReLU actor.")
        self.columns = torch.nn.ModuleList([PNNColumn(layers, 0)])  # column 1 shares the actor's parameters

    def _new_column(self, k: int) -> PNNColumn:
        d_in, h, a = self.columns[0].l1.in_features, self.columns[0].l1.out_features, self.columns[0].l3.out_features

        def build() -> PNNColumn:
            return PNNColumn([torch.nn.Linear(d_in, h), torch.nn.Linear(h, h), torch.nn.Linear(h, a)], k)

        return build_isolated(derived_seed(self.run.seed, k, TAG_COLUMN), build)  # type: ignore[return-value]

    def task_ppo_config(self, j, cfg_first, cfg_later):
        return cfg_first  # every column is freshly initialised

    def before_task(self, j: int) -> None:
        super().before_task(j)
        while len(self.columns) <= j:
            for p in self.columns.parameters():
                p.requires_grad_(False)
            self.columns.append(self._new_column(len(self.columns)))

    def train_task(self, j, make_envs, critic0, cfg_first, cfg_later, curve_cb=None) -> dict:
        self.before_task(j)
        cfg = self.task_ppo_config(j, cfg_first, cfg_later)
        self.critic = critic0
        view = PNNView(self.columns, j)
        train_env, eval_env = make_envs()
        stats = continual_ppo_train(train_env, cfg, view, self.critic, hooks=self, early_stop_eval_env=eval_env,
                                    curve_callback=curve_cb)
        return {"interactions": stats.interactions, "gradient_steps": stats.gradient_steps,
                "ppo_seconds": stats.seconds, "phases": [{"name": "ppo", "steps": stats.interactions}]}

    def actor_parameters(self, actor: torch.nn.Module) -> list[torch.Tensor]:
        return self.columns[actor.k].ordered_parameters()

    def policy_for_task(self, i: int, j: int) -> torch.nn.Module:
        return PNNView(self.columns, min(i, j))

    def state_dict(self) -> dict:
        return {"current_task": self.current_task, "n_columns": len(self.columns),
                "columns": self.columns.state_dict()}

    def load_state_dict(self, state: dict, critic_template=None) -> None:
        while len(self.columns) < int(state["n_columns"]):
            self.columns.append(self._new_column(len(self.columns)))
        self.columns.load_state_dict(state["columns"])
        self.current_task = int(state["current_task"])

    def storage(self) -> dict:
        k = max(self.current_task, 0)
        inference = n_params(*self.columns[:k + 1])  # evaluating the newest task runs every column
        return {"inference_params": inference, "stored_params": n_params(self.columns), "mask_bits": 0,
                "memory_transitions": 0, "memory_bytes": 0,
                "params_per_column": [n_params(c) for c in self.columns]}
