# Continual-RL baselines for the FrozenLake task sequences

This directory documents 16 continual-RL baselines, built to compare against the certified method, PPO-PGD
(`core/methods/continual_certified.py`). The certified method keeps one shared policy whose discounted return on
earlier tasks is certified to stay above a lower bound. All paths below are relative to
`purl/frozenlake/` unless stated; `artifacts/` is at the project root.

- `PROVENANCE.md`: where each method's code comes from (verified repositories, commits and licences) and what was
  reused, adapted or rewritten.

## Setup

There is nothing extra to install. The baselines run in the project's `.venv` (see the top-level README; versions
pinned in `requirements.txt`). Run every command from the project root.

The two test modules take about 25 s on one core:

```bash
OMP_NUM_THREADS=1 taskset -c <free core> .venv/bin/python -m unittest \
  purl.frozenlake.tests.test_crl_trainer_unittest \
  purl.frozenlake.tests.test_crl_methods_unittest
```

## Usage

```bash
P=purl.frozenlake

# One method, one seed, writing artifacts/frozenlake/runs/slippery_5x5_sequence/crl_si/seed_0/
.venv/bin/python -m $P.core.methods.continual_baselines --method si --seed 0

# Override a setting (repeatable) and name the output folder
.venv/bin/python -m $P.core.methods.continual_baselines --method gem --set margin=1.0 --run-name crl_gem_m1 --seed 0

# Quick smoke run: 20k steps per task, outputs outside the repository
.venv/bin/python -m $P.core.methods.continual_baselines --method pnn --total-timesteps-override 20000 \
  --outputs-root /tmp/crl_smoke --mc-episodes 50

# Every method: tuning grids on seeds 100-102, then the final runs on seeds 0-9 (CPU-pinned, one thread per run)
.venv/bin/python -m $P.cli.launch_continual_baselines --phase tune --cores 0-59 [--methods si mas] [--dry-run]
.venv/bin/python -m $P.cli.launch_continual_baselines --phase final --seeds 0-9 --cores 0-59 [--methods ...]

# Reload every per-task checkpoint, re-evaluate on all tasks, check it reproduces result.json (+ fresh Monte Carlo)
.venv/bin/python -m $P.core.eval.evaluate_continual_checkpoints --run crl_si --mc-episodes 1000

# Tables, CSVs and figures: artifacts/frozenlake/runs/slippery_5x5_sequence/baselines_report/
.venv/bin/python -m $P.core.analysis.continual_baselines_report
```

Methods (`--method`):
- Priority A: `finetune`, `ewc`, `si`, `er`, `agem`, `pc`.
- Priority B: `packnet`, `pnn`.
- Priority C: `mas`, `lwf`, `gem`, `clear`, `pnc`, `multitask`.
- References: `single_task` (independent networks) and `klppo` (the control for PC).

Settings live in `settings/continual/baselines.yaml` (method-specific settings and tuning grids). The task sequence and
the shared PPO settings live in `settings/continual/sequences.yaml`.

Outputs (`artifacts/` is gitignored) go to `artifacts/frozenlake/runs/<sequence>/<run>/seed_<s>/`:

| File | Contents |
|---|---|
| `settings.yaml` | Merged sequence and method settings |
| `result.json` | Same schema as `continual_certified` (`returns`, `returns_greedy`, `returns_sampled`, `guaranteed: null`), plus the method, its hyperparameters, its inference protocol, per-task interactions / gradient steps / replayed samples / wall-clock / storage, Monte Carlo estimates, learning curves, the code's source hash and the host |
| `task{j}/method_state.pt` | Everything needed to rebuild the policies after task j |
| `task{j}/actor.pt` | Shared-policy methods only: the deployed actor |

The runner refuses to overwrite an existing `result.json`. Baseline folders are named `crl_*`, so they can never clobber
the certified or earlier runs.

## Experimental protocol (identical for every method unless stated)

| Item | Setting |
|---|---|
| Tasks | `slippery_5x5_sequence`: 5 slippery 5x5 FrozenLake maps (slip 0.8/0.1/0.1), T = 50, γ = 1 − 1/T = 0.98, task ids −1, −0.5, 0, 0.5, 1 |
| Observation | `[row/4, col/4, task id]` (obs dim 3) |
| Actions | `Discrete(4)` |
| Reward | 1 on reaching the goal; PPO trains on the shaped reward (`DenseShapingWrapper`) |
| Policy | 3-128-128-4 ReLU MLP, categorical. Initialised with `torch.manual_seed(seed)`, the same initial actor for every method |
| Critic | Separate ReLU MLP, built fresh for every task under `torch.manual_seed(1000·seed + j)`. ER, CLEAR and multitask keep one critic across tasks |
| Learner | The project's PPO (rollout 2048, 10 epochs, minibatch 512, clip 0.2, GAE λ 0.97, joint grad-norm clip 0.5, Adam recreated per task). Task 1 uses `ppo_first` (lr 3e-4, entropy 0.02). Later tasks use `ppo_later` (lr 1e-3, entropy 0.1, warm actor). A network freshly initialised on a later task uses `ppo_first` (PNN columns, P&C's active column, single-task nets) |
| Budget | 1M environment steps per task, including PackNet's retraining and P&C's compress phase. The multitask oracle gets 5M steps in total |
| Evaluation | After every task j, each task i is evaluated with the policy the method deploys for it. Values are the exact expected discounted return (greedy and τ = 1) on the true model, used as an evaluator only and never seen by a learner. A 1000-episode Monte Carlo estimate in the environment cross-checks every seen task (i ≤ j). Learning curves use exact returns every 10 rollouts |
| Seeds | Tuning on 100–102, final runs on 0–9. Per-task PPO seed `1000·seed + j`. Method randomness uses private generators, so the training stream is fine-tuning's wherever the method does not change it |

Shared-policy methods (fine-tuning, EWC, SI, MAS, LwF, ER, CLEAR, A-GEM, GEM, PC, P&C, multitask) deploy **one parameter
vector** for every task. As in the certified method, that policy is task-conditioned through the task id it observes.

Task-specific methods (PackNet, PNN, single-task networks) also **use the task identity to select parameters** at
inference: a mask, a column or a network. They are evaluated under their standard task-aware protocol and are not
equivalent to shared-policy retention. No task-agnostic variant is defined, because nothing in these methods infers the
task. Their retention of earlier tasks is exact, because the earlier parameters are frozen and the view is selected by
task id; the tests check this bitwise. The parameter growth and storage are reported.

## The methods as implemented

Short form; each module's docstring has the full specification and sources.

**Fine-tuning.** Plain PPO on each task in turn.

**EWC.** Penalty (λ/2) Σ_k F_k(θ − θ*_k)², one term per earlier task. F_k is the sampled-action Fisher on 10k of task
k's training states.

**SI.** Path integral ω += −g·Δθ every step, where g is the unregularised PPO gradient and Δθ the actual Adam step. At the
end of each task, Ω ← relu(Ω + ω/(Δθ_task² + ξ)) with ξ = 0.1. Penalty c Σ Ω(θ − θ*)².

**MAS.** Ω += mean over states of |∂‖logits(s)‖²/∂θ|, on 10k task states. Penalty λ Σ Ω(θ − θ*)².

**LwF.** The teacher is the frozen actor after the previous task. KD (T = 2) on current-task cells with each earlier
task's id substituted for the current one (the analogue of LwF's old heads), averaged over the old ids.

**ER.** A reservoir of 64-step segments, holding 50k transitions over the whole stream. Every PPO minibatch is paired
with an equal-size replay batch trained with the V-trace actor-critic loss (truncation ρ̄ = c̄ = 1). The critic persists
across tasks.

**CLEAR.** ER plus behavioural cloning on replayed data: 0.01·KL(μ‖π) + 0.005·(V − V_μ)².

**A-GEM.** One memory per task: its last 10,240 transitions, with behaviour log-probabilities and advantages. g_ref is
the gradient of the truncated-IS policy-gradient surrogate on 512 memory samples. If g·g_ref < 0, project g onto the
half-space g·g_ref ≥ 0. Applied to the actor's gradient before clipping and Adam.

**GEM.** The same memories. One constraint per earlier task (1024 samples each). Dual QP min ½vᵀ(GGᵀ + 10⁻³I)v + gᵀGᵀv
subject to v ≥ margin, solved exactly; the update is g̃ = Gᵀv + g.

**Policy Consolidation.** Visible policy plus 7 hidden policies:
- The visible policy uses the unclipped ratio objective.
- Every policy k has a penalty β ω^(k−1) KL(π_k‖π_k^old).
- Adjacent policies are coupled: ω₁,₂ KL(π₁‖π₂^old), and for the hidden policies ω KL(π_k‖π_{k−1}^old) + KL(π_k‖π_{k+1}^old).
- Each hidden policy has its own Adam at lr·ω^(1−k).

**KL-PPO.** PC with N = 1.

**PackNet.** Train free kernel entries for 90% of the task budget. Prune to keep 1/(tasks left + 1) of them by
magnitude, then retrain for 10%. Biases are frozen after task 1. Task i is evaluated with the entries owned by tasks ≤ i.

**PNN.** One column per task, with α-scaled MLP adapters from all earlier columns into layers 2 and 3. Earlier columns
are frozen.

**Progress & Compress.**
- Progress (first 500k steps): a fresh active column with adaptors from the frozen knowledge base (KB) trains by PPO.
- Compress (next 500k steps): the column acts, and the KB distils KL(AC‖KB) plus online EWC (γ = 0.99, Fisher
  normalised per tensor) on the task's states.
- The KB is the shared policy.

**Multitask oracle.** A task is drawn uniformly per episode, with one actor and one critic, for 5M PPO steps.

**Single-task networks.** A fresh network per task, trained with `ppo_first`.

### Hyperparameters and search budget

Every method with a principal coefficient gets a 3-point grid, run at the full budget on the 3 held-out tuning seeds
(100–102). The value with the best mean final average return (exact, greedy) is used on seeds 0–9. All grid points are
reported (`baselines_report.md`, *Hyperparameter search*).

| Method | Grid | Fixed settings |
|---|---|---|
| EWC | λ ∈ {500, 5000, 50000} | 10k Fisher states |
| SI | c ∈ {c₀/10, c₀, 10c₀} | ξ = 0.1 |
| MAS | λ ∈ {λ₀/10, λ₀, 10λ₀} | 10k states |
| LwF | λ_o ∈ {0.1, 1, 10} | T = 2 |
| ER | replay fraction ∈ {0.25, 0.5, 0.75} | 50k transitions, 64-step segments |
| CLEAR | cloning multiplier ∈ {0.3, 1, 3} × (0.01, 0.005) | replay fraction 0.5 |
| GEM | margin ∈ {0, 0.5, 1} | 10,240 per task, 1024 per step |
| PC | β ∈ {0.1, 0.5, 2} | N = 8, ω = 4, ω₁,₂ = 1 |
| P&C | λ ∈ {1, 10, 100} | γ = 0.99, ½/½ split |
| A-GEM, PackNet, PNN, multitask, single-task | none (1 configuration) | A-GEM 10,240 per task, batch 512; PackNet 10% retrain |

c₀ and λ₀ were calibrated on tuning seed 100 before the search. They make the trace of the SI and MAS penalty Hessians
after task 1 equal to that of EWC at λ = 5000. The memory-based methods all keep at
most about 50k transitions:
- ER and CLEAR: a 50k reservoir.
- A-GEM and GEM: 4 × 10,240.

The certified method's own settings were fixed a priori, not tuned on these seeds.

## Metrics

R[i, j] is the return on task i after training through task j. Every metric is reported for the greedy and the τ = 1
policy, as mean ± s.e. over seeds.

| Metric | Definition |
|---|---|
| ACC | mean_i R[i, K] |
| Forgetting (headline, Chaudhry et al. 2018) | mean over i < K of max_{l ∈ [i, K−1]} R[i, l] − R[i, K]. The diagonal form R[i, i] − R[i, K] is also listed |
| BWT | mean over i < K of R[i, K] − R[i, i] |
| Plasticity | mean_i R[i, i], plus the number of tasks learned (R[i, i] ≥ ½ of the optimum) |
| Zero-shot FWT | R[i, i−1] − return of the random initial actor |
| FT (AUC) | Continual World's normalised gain in the area under task i's learning curve over the single-task reference |
| Threshold violations (empirical) | Frequency, mean and max shortfall of R[i, j] < J_i^min, for (a) J_i^min = ρ·R[i, i] with ρ ∈ {1, 0.9}, and (b) the certified run's per-seed guarantee for task i |
| Cost | Environment steps, gradient steps, replayed samples, wall-clock, inference and stored parameters, memory |

**No heuristic baseline carries a guarantee.** EWC, SI, MAS, LwF, replay, A-GEM, GEM, CLEAR, PC and P&C bound nothing,
and their violation counts are observations on these seeds. PackNet and PNN reproduce their earlier task-specific
policies exactly, which is an architectural property under task-aware inference, not a return certificate.
