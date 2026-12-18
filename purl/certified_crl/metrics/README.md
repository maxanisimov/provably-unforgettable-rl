# certified_crl.metrics

Evaluation metrics for continual reinforcement learning (CRL). The package compares conventional baselines (EWC, SI,
MAS, LwF, GEM, A-GEM, CLEAR, Policy Consolidation, PackNet, PNN, ...) with certified performance-retention methods. It
keeps three different quantities apart:

1. empirical forgetting and transfer (what happened in the runs);
2. statistical uncertainty: variation over independently trained runs and Monte Carlo error of each evaluated policy;
3. formal guarantees: certified lower bounds on returns, which hold with a stated probability over the data behind an
   MDP uncertainty set.

The package needs numpy and scipy, and matplotlib for figures. Importing it also imports the parent `certified_crl`
package, and with it torch. The subpackage sits outside the runners' source hashes: they hash
`purl/certified_crl/*.py` non-recursively, so editing files here never invalidates a queued run.

## Conventions

* Tasks and stages are **zero-based**. Stage `k` is the policy deployed after training through task `k`.
* The performance matrix is **`R[k, i] = J_i(π^(k))`**: rows are stages, columns are tasks (GEM's convention). The
  FrozenLake pipeline logs the transpose (`returns_greedy[i][j]`); the loaders transpose it.
* `R[k, i]` with `i > k` is an evaluation of a task **before** it is trained. Only forward transfer uses these.
* Entries that were not evaluated are **NaN, never 0**.
* Every per-task array has the task on its last axis. Raw episode returns are
  `(n_seeds, n_stages, n_tasks, n_episodes)` (NaN-padded) or nested ragged lists (`summarize_episode_returns`).
* The formulas below are written zero-based. The specification's one-based `(1/k) Σ_{i=1}^{k}` is
  `(1/(k+1)) Σ_{i=0}^{k}` here.

## Quick start

```python
import numpy as np
from purl.certified_crl.metrics import (final_average_performance, average_forgetting, backward_transfer,
                                   threshold_violations, summarize_continual_learning_run, ContinualRun,
                                   EvaluationProtocol)

R = np.array([[90, np.nan, np.nan], [75, 85, np.nan], [60, 80, 95]], dtype=float)
final_average_performance(R)    # 78.333
average_forgetting(R)           # 17.5
backward_transfer(R)            # -17.5
threshold_violations(R, [70, 75, np.nan])[2]   # [10, 0, nan]

run = ContinualRun(returns=R, evaluation=EvaluationProtocol("exact", 0.98, 50, "greedy"), method="ours", seed=0)
summary = summarize_continual_learning_run(run, thresholds=[70, 75, np.nan], threshold_source="example")
summary.scalars, summary.unavailable      # every applicable metric; why the others are missing
```

`python -m purl.certified_crl.metrics.example` runs every metric family on this example and on a synthetic multi-seed study.

## Standard continual-learning metrics

| Metric | Function | Definition (zero-based) | Source |
|---|---|---|---|
| Final average performance | `final_average_performance` | `AP = (1/K) Σ_{i<K} R[K-1, i]` | Lopez-Paz & Ranzato 2017 (ACC); Kessler et al. 2023, eq. B.1 |
| Average performance at stage `k` | `average_performance_by_stage` | `AP_k = (1/(k+1)) Σ_{i≤k} R[k, i]` | Chaudhry et al. 2018 (`A_k`); Wang et al. 2024 (`AA_k`) |
| Average incremental performance | `average_incremental_performance`, `_by_stage` | `AIA_k = (1/(k+1)) Σ_{l≤k} AP_l`, `AIA = AIA_{K-1}` | Hou et al. 2019; Douillard et al. 2020; Wang et al. 2024, eq. 2 |
| Anytime-inference AUC | `anytime_performance_auc`, `anytime_performance_curve` | `Σ_n f(x_n)(x_n − x_{n−1})`, `f(x_n)` = mean return over the tasks seen at checkpoint `n`; normalised by the interactions covered | Koh et al. 2022 (`A_AUC`), RL adaptation |
| Forgetting of task `i` at stage `k` | `forgetting_by_task`, `forgetting_matrix` | `f_{k,i} = max_{i≤l≤k} R[l, i] − R[k, i]`, `i < k` | Chaudhry et al. 2018, with the project's window (below) |
| Average forgetting | `average_forgetting`, `average_forgetting_by_stage` | `AF_k = (1/k) Σ_{i<k} f_{k,i}`, `AF = AF_{K-1}` | Chaudhry et al. 2018 |
| Backward transfer | `backward_transfer`, `_by_task`, `_by_stage` | `BWT = (1/(K-1)) Σ_{i<K-1} (R[K-1, i] − R[i, i])` | Lopez-Paz & Ranzato 2017, eq. 3 |
| Forward transfer, before training (default) | `forward_transfer(R, b)`, `_by_task`, `_by_stage` | `FWT = (1/(K-1)) Σ_{i=1}^{K-1} (R[i-1, i] − b_i)`, `b` = returns of the untrained policy | Lopez-Paz & Ranzato 2017, eq. 4 |
| Forward transfer vs single-task | `forward_transfer(R, ref, variant="single_task")` | `FWT = (1/(K-1)) Σ_{i=1}^{K-1} (R[i, i] − J_i(π̃_i))`, `π̃_i` trained from scratch on task `i` alone, same per-task budget | Wang et al. 2024 (CL survey), based on Lopez-Paz & Ranzato 2017 |
| Intransigence | `intransigence_by_task`, `average_intransigence` | `IM_k = J_k(π_k^joint) − R[k, k]`, `IM = (1/K) Σ_k IM_k`, `π_k^joint` trained jointly on tasks `0..k` | Chaudhry et al. 2018 (`I_k = a*_k − a_{k,k}`) |
| Learning-curve AUC | `learning_curve_auc` | `Σ_t (y_t + y_{t+1})/2 · (x_{t+1} − x_t)` over interactions `x` | trapezoid rule |
| Normalised AUC | `normalized_learning_curve_auc` | `AUC / (x_n − x_1)` (mean height of the curve) | Continual World / Kessler et al. 2023, eq. B.4 (divide by the budget `N`) |
| Isolated forgetting | `isolated_forgetting`, `average_isolated_forgetting` | `F[j, i] = (R[j-1, i] − R[j, i]) / |r_{i,all,max}|`, `i < j`; summary: mean over pairs | Powers et al. 2022 (CORA), eq. 4 and App. E |
| Zero-shot forward transfer | `zero_shot_transfer_matrix`, `average_zero_shot_transfer` | `Z[j, i] = (R[j, i] − R[j-1, i]) / |r_{i,all,max}|`, `i > j` (`R[-1, ·]` = untrained) | Powers et al. 2022 (CORA), eq. 5 |
| Learning-speed forward transfer | `learning_speed_forward_transfer`, `_by_task` | `FT_i = (AUC_i − AUC_i^ref) / (1 − AUC_i^ref)` on normalised returns | Wołczyk et al. 2021 (Continual World), separately named |
| Plasticity | in the summary | `(1/K) Σ_i R[i, i]` | project-specific |

Details that matter:

* **The forgetting peak** is taken only over stages after the task was first learned (`l ≥ i`). The default window
  `peak="through_current"` (`i ≤ l ≤ k`) is the definition specified for this project. It includes the current stage,
  so forgetting is ≥ 0. It equals `max(0, f)` with `f` the `before_current` value. `peak="before_current"`
  (`i ≤ l ≤ k−1`) is Chaudhry et al.'s eq. 3 window `f_j^k = max_{l∈{1..k−1}} a_{l,j} − a_{k,j}`, restricted to
  `l ≥ i`. The paper's literal window also contains the stages before the task was trained; their evaluations are zero
  in its class-incremental setting but not in these matrices. The value can be negative (positive backward transfer).
  It is what `continual_baselines_report.py` reports as `forgetting`, and the summary reports it as
  `average_forgetting_before_current`.
* **BWT ≠ forgetting.** BWT compares with the diagonal `R[i, i]` and ignores intermediate peaks.
* **Kessler et al. (2023, eq. B.2)** average the diagonal difference over all `K` tasks, with the last one 0. That is
  `−(K−1)/K · BWT`, so it has no separate function.
* **FWT has two variants.** Both average over the second to the last task.
  * `variant="before_training"` (default, GEM) compares task `i` *before* it is trained with an untrained policy
    (`b_i`). It raises `MissingEvaluationError` if the run never evaluated a task before training it (a
    lower-triangular `R`), and never fills the gap.
  * `variant="single_task"` (Wang et al. 2024) compares task `i` right *after* training on it with a policy trained
    from scratch on task `i` alone. It needs single-task reference runs, paired by seed, but no pre-training
    evaluations.

  The summary reports them as `forward_transfer` and `forward_transfer_single_task`. `forward_transfer(..., stage=k)`
  and `forward_transfer_by_stage` give `FWT_k = (1/k) Σ_{i=1}^{k}` of the terms (Wang et al. 2024, eq. 7, for the
  single-task variant). Stage `k` needs only the evaluations of tasks `1..k`; the per-stage table reports both
  variants.
* **AIA** is the running mean of `AP_k`. It rewards being good at every stage, not only after the last task.
* **Anytime AUC.** Koh et al. (2022) measure accuracy on everything seen so far every `Δn` samples and sum
  `f(n·Δn)·Δn`. Here `f` is the mean return over the tasks seen at each checkpoint of the continual-evaluation curve,
  including the task being trained. The sum is right-endpoint from the start of the sequence, which handles uneven
  spacing. Checkpoints before any training are left out. `normalized=True` (the default) divides by the interactions
  covered and gives the mean anytime performance in return units. Koh et al. write the sum unnormalised but report it
  as a percentage.
* **Intransigence** (lower is better; it can be negative) needs one reference run per task prefix: a policy trained
  jointly on tasks `0..k`. For `k = 0` this is the single-task run on task 0. For `k = K−1` it is a joint
  (multitask) run on all tasks. Report the references' training budget with the metric. Under the default
  `missing="propagate"`, a missing prefix leaves the average unavailable (the reason lists the prefixes) while the
  per-task table keeps the available `IM_k`. `missing="omit"` averages the available prefixes, which changes the
  definition.
* **CORA's normaliser `r_{i,all,max}`** is the maximum return on task `i` over every evaluation timestep of the run,
  including before task `i` is trained (CORA eq. 3). `run_maximum_returns(curve, returns=R, initial_returns=b)`
  computes it from the continual-evaluation curve. The stage-boundary matrix alone only bounds it from below, so
  without a curve the summary reports isolated forgetting as unavailable instead of approximating it. CORA uses
  undiscounted returns, smooths Monte Carlo curves with a moving average (`LearningCurve.smoothed`) and multiplies its
  table entries by 10 (`scale=10`). Section 4.1 writes the summary as a sum over pairs; the tables and Appendix E
  average over pairs, which is what is implemented. The matrices here are indexed `[stage j, task i]`; CORA's
  diagnostic tables are the transpose.
* **Learning-speed FT** follows Continual World's denominator `1 − AUC_i^ref`. Kessler et al. print `1 − AUC_i`, which
  appears to be a typo. `AUC_i` is the nAUC of task `i`'s normalised return over its own training window
  (`task_training_auc`); `AUC_i^ref` is the same for a single-task reference run with the same actor width. CW
  defines it on success rates in [0, 1]; here it runs on normalised returns, which is an adaptation. Neither log
  records a step-0 evaluation of a task, so the nAUC spans the first to the last checkpoint of the task's window
  rather than CW's full budget `N`. The old report's `ft_auc` is a plain mean over checkpoints, without the trapezoid
  or the boundary evaluation, so it is not reproduced exactly.
* **Learning curves.** `LearningCurve` stores every task's return at each checkpoint (cumulative interactions,
  non-decreasing). `task_learning_curve(..., window="training")` is the current-task curve. `window="sequence"` is the
  task's whole continual-evaluation curve: before training (future task), during training (current task) and after
  training (previous task). The AUC functions reject unsorted interaction counts. Repeated counts raise
  (`duplicates="raise"`) or are averaged (`"mean"`). NaN measurements raise (`missing="raise"`) or are dropped, so the
  trapezoid interpolates across the gap (`"drop"`).

## Retention metrics (project-specific extension)

None of these are taken from the four reference papers. `J_i^min` is the minimum acceptable return of task `i` (NaN:
no requirement). Rows are evaluated policies with `current_task[n]`. For `R`, row `k` has current task `k`. The **old
tasks** of a row are `i < current_task` (`include_current=True` adds `i = current_task`).

| Metric | Function | Definition |
|---|---|---|
| Violation | `threshold_violations` | `V[n, i] = max(0, J_i^min − R[n, i])` on old tasks |
| Max / mean violation per row | `maximum_threshold_violation`, `mean_threshold_violation` | `V_n^max = max_{i old} V[n, i]`; mean over old tasks (compliant tasks count 0) |
| Number / fraction violating | `threshold_violation_counts` | `#{i old: V[n, i] > tol}` over `#{i old with a threshold}` |
| Retention margin | `retention_margins`, `minimum_retention_margin` | `M[n, i] = R[n, i] − J_i^min`; minimum over old tasks |
| Checkpoint violation rate | `checkpoint_violation_rate` | `#{evaluated checkpoints with ≥ 1 violation} / #{eligible evaluated checkpoints}` |
| Worst violation during training | `worst_training_violation` | `V^worst = max_n max_{i old} V[n, i]`, raw and `/ c_i` (normalised) with the locations |

* A checkpoint is **eligible** when it has at least one old task with a threshold, so checkpoints before any task is
  old are excluded. The rate counts **evaluated checkpoints**, never optimizer updates: updates between two
  evaluations are not observed, and `CheckpointViolationRate.unit` says so. Applied to `R`, it is the rate over stage
  boundaries (`stage_violation_rate` in the summary).
* `tolerance` (default 0; the report CLI uses 1e-9 for exact floating-point returns) affects counting only.
* `thresholds_relative_to_learned(R, ρ, floor)` gives `floor + ρ (R[i, i] − floor)`, the certified method's own
  target. It is data-dependent and differs between runs and methods. Prefer fixed per-task thresholds for comparisons
  across methods. The report offers fixed values, a fraction of a documented reference return, the certified run's
  per-seed guarantees, or this relative form, and it records the choice.

## Certificate-quality metrics (project-specific extension)

`L[k, i]` (`ContinualRun.lower_bounds`) is the certified lower bound on `R[k, i]`, with NaN where nothing is
certified. `continual_certified.py` logs `guaranteed[i] = 0` for a task it did not certify ("nothing to retain"); the
loader leaves those bounds NaN rather than counting a placeholder 0 as a certificate. `ContinualRun.lower_bound_confidence` is the joint probability with which all bounds hold. It is `1 − Kδ`
for per-task confidence sets with a union bound, and 1 for certificates on known models.

| Metric | Function | Definition |
|---|---|---|
| Certificate gap | `certificate_gaps`, `summarize_certificate_gaps` | `G[k, i] = R[k, i] − L[k, i]` on old tasks (`previous_only=False` adds `i = k`); mean, max, min, per task, number negative |
| Normalised gap | `normalized_certificate_gaps` | `G[k, i] / c_i` with an explicit, documented `c_i > 0` |
| Certification success rate | `certification_success_rate` | successful / attempted, with a breakdown over `CERTIFICATION_OUTCOMES` (`not_attempted` excluded from the denominator; point-only certificates count as successes by default but appear separately) |
| Coverage audit | `certificate_coverage_audit` | records every certified entry with `J_i(π) < L[k, i]` |

* A small negative gap from **Monte Carlo** returns can be sampling error, not proof of an invalid certificate. The
  audit with `kind="monte_carlo"` flags a shortfall as significant only when a one-sided upper confidence bound on the
  return is still below `L`. That bound is Hoeffding's, `mean + (b − a) √(ln(1/α)/(2n))` (finite-sample, needs the
  return range), or the normal approximation `mean + z·se` (asymptotic). No multiple-comparison correction is applied.
* With **exact** returns (true model, e.g. the FrozenLake and finite-MDP control suites), a shortfall beyond
  `tolerance` is a certificate failure.
* For the FrozenLake certified runs, `metadata["region_true_model_values"]` holds the robust value of each stage's
  whole certified region under the true model. Auditing it against `L` checks the certificate for every policy in the
  region, not only the deployed one.

## Computation and storage overheads

The logs' costs fill `ResourceUsage`, and the summary reports them as `env_interactions`, `gradient_steps`,
`replayed_samples`, `wall_clock_hours`, `training_hours`, `certification_hours`, `inference_parameters`,
`stored_parameters`, `memory_transitions`, `memory_bytes` and `mask_bits` (Wang et al. 2024, Sec. 2.3, after
Chaudhry et al. 2019). The report adds a "Cost and storage" table.

* A quantity a runner does not log stays unavailable, with the field named. A total is only formed when every task
  logged the value.
* Environment interactions include extra rollouts that only feed a certificate's confidence set
  (`extra_transitions`).
* Certification time is the box-search time (`box_search_seconds`). Confidence-set construction and region
  re-certification are not timed separately.
* Wall-clock time depends on machine load and on the jobs co-scheduled with the run. The 5x5 baselines ran about 90
  at a time, so wall-clock differences between methods are not controlled timings.

| Log | Interactions | Gradient steps | Replay | Wall-clock | Training time | Certification time | Storage |
|---|---|---|---|---|---|---|---|
| FrozenLake baselines | yes | yes | yes | yes | yes | – | parameters, memory, masks |
| FrozenLake certified | PPO + extra rollouts | **no** | – | yes | yes | box search | **no** (only `actor_parameters` in newer runs) |
| Discrete-control runners | yes | **no** | **no** | yes | **no** | box search | **no** |

## Normalisation

`ReturnNormalizer(b, u, baseline_source, reference_source)` maps returns, thresholds and lower bounds by
`(x − b_i)/(u_i − b_i)` and differences by `d/(u_i − b_i)`. It requires `u_i > b_i` and documented anchors, and it never
clips to [0, 1]. Every metric can be computed on normalised returns, and the summary adds `normalized_*` variants of
AP, AF, BWT, FWT and plasticity. Violations and gaps are normalised by the same scale. The report's
`--normalize zero-to-optimum` for FrozenLake uses `b = 0`, the minimum achievable return since rewards are 0 or 1, and
`u` = the exact optimum logged in `optimal_returns`.

## Statistical uncertainty

| Quantity | Function | What it is |
|---|---|---|
| Mean, std, s.e. over seeds | `mean_std_se` | ddof = 1; fewer than 2 runs → NaN std/se with a warning |
| Bootstrap CI over runs | `bootstrap_metric_ci` | resamples **complete runs**; percentile or BCa (Efron & Tibshirani 1993); a custom statistic may take whole per-run matrices |
| Paired comparison | `paired_bootstrap_difference_ci`, `compare_methods_paired` | per-seed differences on **matched seeds**, resampled by seed; mismatched seed sets raise unless explicitly allowed |
| Monte Carlo return CI | `monte_carlo_return_ci` | one policy's expected return from its episodes: Hoeffding or empirical Bernstein (Maurer & Pontil 2009; finite-sample, known range) or normal (asymptotic) |
| Episode summaries | `summarize_episode_returns` | per-policy means, Monte Carlo s.e. (variation over **episodes**, not over training runs) and counts; unequal episode counts allowed |

Runs where a metric is undefined (e.g. `|r_max| = 0` for a task never learned) are dropped from that metric's
aggregate. Tables then print `(n=…)` next to the value. The aggregate is conditioned on the metric being defined, which
is a selection effect; `n_undefined` in the aggregate CSV counts the dropped runs.

Bootstrap and seed intervals are **empirical** statements about the training procedure. They are not certificates and
not the confidence level of an MDP uncertainty set. Every aggregate row carries `interval_kind` to say so. With 10
seeds percentile intervals tend to under-cover; prefer BCa (`--bootstrap-method bca`) for skewed metrics.

## Missing data and undefined metrics

* `missing="propagate"` (default): a missing required evaluation gives NaN plus `MissingEvaluationWarning`.
* `missing="raise"`: raises `MissingEvaluationError`.
* `missing="omit"`: uses the available evaluations plus a warning. Report this, since it changes the definition.
* Metrics undefined for the input (forgetting/BWT/FWT with one task or at stage 0, AUC with fewer than two distinct
  counts, a CI with fewer than two runs, a success rate with no attempt) return NaN with an `UndefinedMetricWarning`.
  Per-stage arrays put NaN at stage 0 by definition, without a warning.
* `summarize_continual_learning_run` never leaves a metric silently empty. Every metric in `summary.METRICS` is either
  in `RunSummary.scalars` or in `RunSummary.unavailable`, which gives the data it needs. `RunSummary.notes` keeps the
  warnings raised.
* The learning-curve functions default to `missing="raise"` and accept `"drop"` as an alias of `"omit"`.
  `thresholds_relative_to_learned` accepts `"raise"` or `"omit"`, because a NaN threshold means "no requirement".
  `run_maximum_returns` uses the available evaluations, with a warning.

## Task-specific architectures and protocols

`InferenceProtocol` records whether one shared policy is evaluated, or task-specific parameters selected by the task
id: PackNet's mask of task `i`, PNN's column `i`, single-task networks. The loaders fill it from the logs.
`aggregate_run_summaries` refuses to pool runs that differ in method, evaluation protocol, inference protocol,
normalisation or threshold source. The report groups methods into shared policy / task-specific parameters / joint
oracle, and paired comparisons carry `same_inference_protocol`. Joint (multitask) training is marked
`sequential=False`: it gets AP only, since its columns are not sequential task boundaries.

## Integration with the experiment logs

`loaders.py` reads both logging formats. `report.py` writes the outputs.

```bash
# FrozenLake continual pipeline (result.json per seed)
python -m purl.certified_crl.metrics.report frozenlake \
  --sequence-dir artifacts/frozenlake/runs/slippery_5x5_sequence \
  --runs certified crl_finetune crl_ewc crl_lwf crl_clear crl_gem crl_agem crl_packnet crl_pnn crl_multitask \
  --normalize zero-to-optimum --thresholds fraction-of-reference:0.5 --initial-returns-from crl_finetune \
  --single-task-run crl_single_task --joint-reference 1=crl_single_task --joint-reference 5=crl_multitask \
  --paired-against certified --out <new dir> --figures

# Discrete-control runners (curve.csv + certificates.json per seed)
python -m purl.certified_crl.metrics.report discrete --run-dirs <run_dir> ... \
  --thresholds certified:<certified run_dir name> --paired-against <certified run_dir name> --out <new dir> --figures
```

`--single-task-run RUN` gives the single-task FWT reference `J_i(π̃_i) = R_RUN[i, i]`. With `--normalize` it also
gives the learning-speed transfer's reference AUCs (`--reference-auc-run` is an alias). `--joint-reference K=RUN`
(repeatable) declares that RUN's final policy was trained jointly on tasks 1..K, so its return on task K is
`J_K(π_K^joint)`. Both options work for either log format: a folder name for FrozenLake, a run directory for the
discrete runners. References pair with a run only on the same seed and actor width, and the report lists them.

Outputs:
* per-run, per-task and per-stage CSVs;
* aggregate CSV/JSON (mean, std, s.e., n, bootstrap CI);
* `run_summaries.json`, with all matrices;
* `paired_comparisons.csv`;
* `report.md`, with tables grouped by inference protocol, metric availability, warnings and protocols;
* `tables.tex` (booktabs);
* `figures/` with forgetting curves, retention-margin curves, learning curves and certificate gaps, as small multiples
  with fixed task colours.

The report refuses an existing output folder unless `--overwrite` is given, and it never deletes anything.

What the logs contain:

| Log | Return | Evaluated | Curves | Untrained returns | Bounds | Certification log |
|---|---|---|---|---|---|---|
| FrozenLake `continual_baselines.py` | exact, discounted (γ = 1 − 1/T) | every task at every stage (incl. pre-training) | yes, every 10 rollouts | yes | – | – |
| FrozenLake `continual_certified.py` | same | same | **no** | **no** (same seeded actor as the baselines: `--initial-returns-from`) | `guaranteed[i]`, `joint_confidence` | box-search fallbacks per task |
| `run_discrete_continual_rl.py`, `run_voloshin_mountaincar_continual_rl.py` | exact, undiscounted, `horizon` steps | every task at every checkpoint | yes, every `eval_every` steps | yes (`init` row) | `certificates.json` (exact model, probability 1) | `box_search` per stage; the last task is not certified |

### Data requirements per metric

| Needs | Metrics |
|---|---|
| Stage-boundary evaluations of seen tasks (`R[k, i]`, `i ≤ k`) | AP, AP_k, AF, AF_k, BWT, plasticity, retention metrics at stage boundaries, certificate gaps, coverage audit |
| Pre-training evaluations of future tasks (`R[i−1, i]`) + untrained returns | FWT (before training), CORA zero-shot transfer |
| Single-task reference runs (one network per task, trained from scratch, same per-task budget) | FWT (vs single-task) |
| Joint-training reference runs on every task prefix `1..k` | intransigence |
| Intermediate checkpoint evaluations (continual-evaluation curve) | isolated forgetting (`r_{i,all,max}`), zero-shot transfer, learning-curve AUC, anytime AUC, checkpoint violation rate, worst violation during training |
| Resource logs | computation and storage overheads |
| Single-task reference curves | learning-speed forward transfer |
| Certification attempt log | certification success rate |

### What the pipelines must additionally collect

1. **Continual-evaluation curves in `continual_certified.py`.** The baselines evaluate all tasks every 10 rollouts
   (`continual_baselines._record_curve`); the certified runner does not. Without curves, the certified method has no
   isolated forgetting, zero-shot transfer, learning-speed transfer, or checkpoint violation rate, which leaves an
   asymmetric comparison. An evaluation-only callback is enough; training is unchanged.
2. **The untrained actor's returns in `continual_certified.py`** (`initial_returns_greedy/sampled`). Today they are
   borrowed from a baseline run with the same seed. The actor is seeded identically, but logging them removes the
   dependency.
3. **Failed certification attempts.** `certify_with_fallback` and `search_box` raise when no box passes, and the run
   then writes no `result.json`. The success rate over logged runs is therefore conditioned on success
   (survivorship). Log each attempt's outcome (default, retry, point, failure with cause) before raising.
4. **Evaluated checkpoints vs updates.** The checkpoint violation rate covers evaluated checkpoints only (every
   20,480 steps on FrozenLake). Covering every optimizer update needs an evaluation after each update. For the
   certified method, PGD keeps every iterate inside the certified region, so the bound itself covers every update;
   only the empirical rate is limited to checkpoints.
5. **Raw episode returns for Monte Carlo audits.** The FrozenLake baselines log only the mean and s.e. of 1,000
   episodes, and only for seen tasks. Hoeffding intervals need `n` and the return range (FrozenLake: [0, 1]). The
   empirical-Bernstein interval and any re-analysis need the raw returns.
6. **Single-task reference runs for the control suites.** These are needed for both single-task-referenced forward
   transfers; FrozenLake already has `crl_single_task`. It trains every task with the first task's PPO settings
   (entropy 0.02, while the sequential methods use 0.1 from the second task), but with the same 1M-step budget.
7. **Joint-training runs on task prefixes** (intransigence). FrozenLake has the two ends only:
   * prefix 1: `crl_single_task`'s task-1 network;
   * prefix 5: `crl_multitask`, trained jointly on all five tasks for 5 × the per-task budget.

   Prefixes 1..2, 1..3 and 1..4 need new joint runs on those tasks (e.g. `k` × 1M steps), three per seed. The control
   suites need all of them. The multitask runner's intermediate snapshots do not qualify: they are joint training on
   *all* tasks, not on a prefix.
8. **Costs the certified and discrete runners do not log.** These are gradient steps and storage: the actor, the
   certified box (lower and upper bound per parameter) and each task's confidence-set counts. Without them the cost
   table cannot compare the certified method's storage with the baselines'.

## Verification

* `python -m unittest discover -s purl/certified_crl/metrics -p 'test_*unittest.py' -t .`: 159 tests (including regression tests for the review findings). They cover
  the specification's worked example, single-task sequences, missing evaluations, negative returns, positive backward
  transfer, different reward scales, unequal episode counts, multiple seeds, empty certification collections,
  insufficient samples, wrong shapes, non-monotonic interaction counts, FWT with and without pre-training
  evaluations, the loaders on synthetic logs, and BCa against `scipy.stats.bootstrap`.
* Cross-check on the real 5x5 FrozenLake runs: ACC, forgetting (`before_current`), BWT and FWT before training (the old report's
  `fwt_zero_shot`, which is GEM's FWT with the untrained actor as `b`, not CORA's zero-shot transfer) equal
  `continual_baselines_report.py`'s `metrics_per_seed.csv` exactly (280 values, maximum absolute difference 0).

## Limitations

* The matrix is square: one stage per task, one cycle of the sequence. Repeated cycles (CORA's `M` cycles) are not
  modelled.
* Isolated forgetting and learning-curve metrics are only as fine as the evaluation grid. Curves of seeds with
  different checkpoints are interpolated linearly in the figures, never in the metrics.
* The coverage audit applies no multiple-comparison correction across entries.
* The learning-speed forward transfer adapts Continual World's success-rate definition to normalised returns.
* The certification outcomes `failed_numerical` and `infeasible` exist in the schema, but no current log records them
  (see item 3 above).
