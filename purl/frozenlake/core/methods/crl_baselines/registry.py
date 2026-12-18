"""Method name -> class, and the metadata the report needs (inference protocol, priority group)."""

from __future__ import annotations

from purl.frozenlake.core.methods.crl_baselines.base import (
    ContinualMethod,
    FineTune,
    RunContext,
)
from purl.frozenlake.core.methods.crl_baselines.distillation import LwF
from purl.frozenlake.core.methods.crl_baselines.gradient_episodic import (
    AGEM,
    GEM,
)
from purl.frozenlake.core.methods.crl_baselines.multitask import (
    MultiTask,
    SingleTask,
)
from purl.frozenlake.core.methods.crl_baselines.packnet import PackNet
from purl.frozenlake.core.methods.crl_baselines.policy_consolidation import (
    KLPPO,
    PolicyConsolidation,
)
from purl.frozenlake.core.methods.crl_baselines.progress_compress import (
    ProgressCompress,
)
from purl.frozenlake.core.methods.crl_baselines.progressive import PNN
from purl.frozenlake.core.methods.crl_baselines.regularizers import (
    EWC,
    MAS,
    SI,
)
from purl.frozenlake.core.methods.crl_baselines.replay import (
    CLEAR,
    ExperienceReplay,
)

METHODS: dict[str, type[ContinualMethod]] = {
    "finetune": FineTune,
    "ewc": EWC,
    "si": SI,
    "er": ExperienceReplay,
    "agem": AGEM,
    "pc": PolicyConsolidation,
    "packnet": PackNet,
    "pnn": PNN,
    "mas": MAS,
    "lwf": LwF,
    "gem": GEM,
    "clear": CLEAR,
    "pnc": ProgressCompress,
    "multitask": MultiTask,
    "single_task": SingleTask,
    "klppo": KLPPO,
}

LABELS = {
    "finetune": "Fine-tuning", "ewc": "EWC", "si": "SI", "er": "ER", "agem": "A-GEM", "pc": "Policy Consolidation",
    "packnet": "PackNet", "pnn": "PNN", "mas": "MAS", "lwf": "LwF", "gem": "GEM", "clear": "CLEAR",
    "pnc": "P&C", "multitask": "Multitask (oracle)", "single_task": "Single-task nets", "klppo": "KL-PPO (PC control)",
}

PRIORITY = {"finetune": "A", "ewc": "A", "si": "A", "er": "A", "agem": "A", "pc": "A", "packnet": "B", "pnn": "B",
            "mas": "C", "lwf": "C", "gem": "C", "clear": "C", "pnc": "C", "multitask": "C",
            "single_task": "reference", "klppo": "reference"}


def make_method(name: str, cfg: dict, run: RunContext, actor) -> ContinualMethod:
    if name not in METHODS:
        raise ValueError(f"Unknown method {name!r}; choose from {sorted(METHODS)}.")
    return METHODS[name](cfg, run, actor)
