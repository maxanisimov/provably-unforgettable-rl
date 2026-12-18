"""Learning without Forgetting (Li & Hoiem, 2016, ECCV / TPAMI 2018) for a task-id-conditioned shared policy.

LwF keeps a frozen copy of the network from the end of the previous task (the teacher) and, while training the new task
on new-task inputs only, distils the teacher's outputs of every *old task head* on those inputs into the student:
    lambda_o * KD(softmax(teacher_head_i(x) / T), softmax(student_head_i(x) / T)),   T = 2.
The KD term is ported from Avalanche's ``LearningWithoutForgetting._distillation_loss`` (ContinualAI/avalanche, MIT,
commit eb075be, ``avalanche/training/regularization.py``): ``kl_div(log_softmax(student / T), softmax(teacher / T),
reduction="batchmean")``, which has the same gradient as LwF's cross-entropy form.

Adaptation: this benchmark's policy has a single output head and receives the task id as an input feature
(``[row, col, task id]``), so "head i applied to new-task data" becomes "the network with task i's id substituted into
the new task's states". The distillation is averaged over the earlier tasks' ids, so lambda_o does not grow with the
number of tasks. No old-task data is stored. Because the grid cells are shared by all tasks, the substituted inputs cover
almost all of the old tasks' input space, which makes LwF unusually strong on this benchmark (documented).
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from purl.frozenlake.core.methods.crl_baselines.base import (
    OBS_TASK_INDEX,
    ContinualMethod,
)
from purl.frozenlake.core.methods.crl_baselines.trainer import StepContext


def kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    log_p = torch.log_softmax(student_logits / temperature, dim=1)
    q = torch.softmax(teacher_logits / temperature, dim=1)
    return F.kl_div(log_p, q, reduction="batchmean")


def with_task_id(obs: torch.Tensor, task_num: float) -> torch.Tensor:
    x = obs.clone()
    x[:, OBS_TASK_INDEX] = float(task_num)
    return x


class LwF(ContinualMethod):
    name = "lwf"

    def __init__(self, cfg, run, actor):
        super().__init__(cfg, run, actor)
        self.lwf_lambda = float(cfg["lwf_lambda"])
        self.temperature = float(cfg.get("temperature", 2.0))
        self.teacher: torch.nn.Module | None = None
        self.old_task_nums: list[float] = []

    def before_task(self, j: int) -> None:
        super().before_task(j)
        if j > 0:
            self.teacher = copy.deepcopy(self.actor).eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)
            self.old_task_nums = [float(t) for t in self.run.task_nums[:j]]

    def extra_loss(self, ctx: StepContext) -> torch.Tensor | None:
        if self.teacher is None:
            return None
        losses = []
        for task_num in self.old_task_nums:
            x = with_task_id(ctx.obs, task_num)
            with torch.no_grad():
                teacher_logits = self.teacher(x)
            losses.append(kd_loss(ctx.actor(x), teacher_logits, self.temperature))
        return self.lwf_lambda * torch.stack(losses).mean()

    def state_dict(self) -> dict:
        return {**super().state_dict(), "teacher": None if self.teacher is None else self.teacher.state_dict(),
                "old_task_nums": self.old_task_nums}

    def load_state_dict(self, state: dict, critic_template=None) -> None:
        super().load_state_dict(state, critic_template)
        self.old_task_nums = list(state["old_task_nums"])
        if state["teacher"] is not None:
            self.teacher = copy.deepcopy(self.actor).eval()
            self.teacher.load_state_dict(state["teacher"])
            for p in self.teacher.parameters():
                p.requires_grad_(False)

    def storage(self) -> dict:
        base = super().storage()
        return {**base, "stored_params": base["stored_params"] + base["inference_params"]}
