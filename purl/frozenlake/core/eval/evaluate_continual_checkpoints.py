"""Re-evaluate continual-baseline checkpoints on every task and compare with the run's result.json.

For each seed folder of a ``continual_baselines`` run, the method is rebuilt from the folder's ``settings.yaml``, each
``task{j}/method_state.pt`` is loaded, and the policy the method deploys for every task i (``policy_for_task(i, j)``) is
evaluated exactly on the true models (greedy and temperature 1). The returns must equal result.json's bit for bit.
``--mc-episodes N`` adds a fresh Monte Carlo estimate on the seen tasks (i <= j), with seeds disjoint from the run's.

    .venv/bin/python -m purl.frozenlake.core.eval.evaluate_continual_checkpoints \\
        --run crl_si [--seeds 0-9] [--mc-episodes 1000]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from purl.frozenlake.core.methods.continual_certified import (
    policy_returns,
    true_task,
)
from purl.frozenlake.core.methods.crl_baselines.base import RunContext
from purl.frozenlake.core.methods.crl_baselines.evaluation import (
    monte_carlo_return,
)
from purl.frozenlake.core.methods.crl_baselines.registry import make_method
from purl.frozenlake.core.methods.source_train import (
    build_actor_critic,
    task_discount,
)
from purl.frozenlake.core.orchestration.run_paths import runs_root


def evaluate_seed_dir(seed_dir: Path, mc_episodes: int = 0) -> dict:
    settings = yaml.safe_load((seed_dir / "settings.yaml").read_text(encoding="utf-8"))
    result = json.loads((seed_dir / "result.json").read_text(encoding="utf-8"))
    seq, name, cfg = settings["sequence"], settings["method"], settings["method_settings"]
    seed = int(result["seed"])
    horizon = int(seq["max_episode_steps"])
    gamma = task_discount(seq, horizon)
    tasks = seq["tasks"]
    K = len(tasks)
    true = [true_task(t, seq, gamma) for t in tasks]
    dyn = {"is_slippery": bool(seq.get("is_slippery", False)), "success_rate": float(seq.get("success_rate", 1 / 3))}
    run = RunContext(seed=seed, task_nums=[float(t["task_num"]) for t in tasks], hidden=int(seq["hidden"]),
                     activation=str(seq["activation"]), horizon=horizon, gamma=gamma)
    after = range(K) if name != "multitask" else [K - 1]
    greedy, sampled = np.full((K, K), np.nan), np.full((K, K), np.nan)
    mc: list[dict] = []
    for j in after:
        torch.manual_seed(seed)
        actor, critic = build_actor_critic(obs_dim=3, hidden=run.hidden, activation=run.activation)
        method = make_method(name, cfg, run, actor)
        method.load_state_dict(torch.load(seed_dir / f"task{j + 1}" / "method_state.pt", weights_only=False),
                               critic_template=critic)
        for i in range(K):
            greedy[i, j], sampled[i, j] = policy_returns(method.policy_for_task(i, j), true[i], horizon, 1.0)
            if mc_episodes > 0 and i <= j:
                for flag in (False, True):
                    mean, se = monte_carlo_return(method.policy_for_task(i, j), tasks[i]["map"], tasks[i]["task_num"],
                                                  dyn, horizon, gamma, mc_episodes, [seed, i, j, int(flag), 7777],
                                                  sampled=flag)
                    mc.append({"task": i + 1, "after_task": j + 1, "policy": "sampled" if flag else "greedy",
                               "mean": mean, "se": se, "exact": (sampled if flag else greedy)[i, j]})
    cols = list(after)
    ok = (np.array_equal(greedy[:, cols], np.array(result["returns_greedy"])[:, cols])
          and np.array_equal(sampled[:, cols], np.array(result["returns_sampled"])[:, cols]))
    return {"seed_dir": str(seed_dir), "method": name, "seed": seed, "matches_result_json": bool(ok),
            "returns_greedy": greedy.tolist(), "returns_sampled": sampled.tolist(), "monte_carlo": mc}


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-evaluate continual-baseline checkpoints against result.json.")
    parser.add_argument("--run", required=True, help="run folder under the sequence, e.g. crl_si or tuning/crl_si_c1")
    parser.add_argument("--sequence", default="slippery_5x5_sequence")
    parser.add_argument("--outputs-root", type=Path, default=runs_root())
    parser.add_argument("--seeds", default=None, help="e.g. 0-9; default: every seed folder with a result.json")
    parser.add_argument("--mc-episodes", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="optional JSON output")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run_dir = args.outputs_root / args.sequence / args.run
    if args.seeds:
        lo, _, hi = args.seeds.partition("-")
        seed_dirs = [run_dir / f"seed_{s}" for s in range(int(lo), int(hi or lo) + 1)]
    else:
        seed_dirs = sorted(p.parent for p in run_dir.glob("seed_*/result.json"))
    reports = [evaluate_seed_dir(d, args.mc_episodes) for d in seed_dirs if (d / "result.json").exists()]
    for r in reports:
        line = f"{r['method']} seed {r['seed']}: checkpoints reproduce result.json: {r['matches_result_json']}"
        if r["monte_carlo"]:
            z = [abs(m["mean"] - m["exact"]) / max(m["se"], 1e-3) for m in r["monte_carlo"]]
            line += f"; Monte Carlo |z| max {max(z):.2f}, within 2 s.e. {np.mean(np.array(z) <= 2):.0%}"
        print(line)
    if args.out:
        args.out.write_text(json.dumps(reports, indent=1), encoding="utf-8")
    if not all(r["matches_result_json"] for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
