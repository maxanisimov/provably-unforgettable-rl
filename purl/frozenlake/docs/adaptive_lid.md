# Adaptation-aware LID construction for certified continual RL

Code: `core/methods/adaptive_lid/` (importance, lookahead, box construction, training hooks),
`core/methods/continual_adaptive_lid.py` (runner), `settings/continual/adaptive_lid.yaml` (strategies),
`tests/test_adaptive_lid_unittest.py`, analysis `core/analysis/adaptive_lid_report.py`.

## Sources

- L. Elmecker-Plakolm, P. Fasterling, P. Sosnin, C. Tsay, M. Wicker, *Provably Safe Model Updates*,
  arXiv:2512.01899 (v2, 18 Mar 2026). Relevant parts: Sec. III-B4 (LID biasing: pruning, regularisation, lookahead
  buffers), Sec. IV-B/IV-D (primal-dual LID search, early stopping and checkpointing, choosing among several LIDs),
  Sec. V-C and Table I (pruning proportions with and without lookahead).
- Authors' code: <https://github.com/leoelm/ProvablySafeModelUpdates> (MIT licence, commit `1aa3f5a`, inspected
  2026-11-06). Consulted, not vendored: it is a supervised (classification) pipeline built on Cooper and abstract
  gradient training, with accuracy specifications, so nothing in it runs on our RL certificate. Files that fixed the
  details below: `src/trainer/FisherTrainer.py`, `src/trainer/SITrainer.py`, `src/helpers/SITracker.py`,
  `src/trainer/IntervalTrainer.py` (`_project_parameters`: strategies `closest`, `sample_closest`,
  `sample_largest_closest`, `best_loss`), `src/interval_utils.py` (`compute_rashomon_set`: masks via gradient hooks,
  `checkpoint` every n iterations, `outer_bbox` clipping).
- SI: Zenke, Poole & Ganguli (2017), through the project's port of their pathint code
  (`crl_baselines/regularizers.py`). EWC / Fisher: Kirkpatrick et al. (2017).

## What stays exactly as before

The certificate, the confidence sets and the guarantee are untouched: `adapt_certified.certify_source` (interval bounds
through the actor, robust greedy value over the confidence set), `task_models.confidence_model`, and the guarantee
LB_j = rho * certified lower value of theta_j (rho = 1). Every box the new code returns is
1. found by the existing `_grow_box` search (with one of the options below),
2. rounded inwards to float32 and certified by `certify_source`,
3. intersected with the box the parameters lie in, and
4. re-verified by `lid_search.verify_candidate`: non-empty, contains theta_j, and certifies **every** retained task's
   guarantee under that task's own confidence set.

Only boxes that pass step 4 are ever used. Failed searches and failed verifications are logged in
`result.json` (`lid_attempts`) and dropped. If nothing passes, the point box {theta_j} is used and flagged
`lid_degenerate` (it is always certified: it is theta_j's own certificate).

`_grow_box` gained options that all default to the old search, bit for bit (tested): `frozen` (coordinates pinned at
theta, width 0, left out of the objective), `extra_objective` (a differentiable term added to the searched
objective), and `cfg` keys `checkpoint_every`, `early_stop_patience`, `early_stop_tol`, `init_log_jitter`, `init_seed`.
They change which certified box is kept, never what certification means.

PPO now runs through the hook trainer `crl_baselines.trainer.continual_ppo_train` with `adaptive_lid.training.RegionHooks`
doing the PGD projection (the project's `project_to_interval_union`). With one box this reproduces `ppo_train` with
`actor_param_bounds_l/u` bit for bit (tested), and the task-1 cache records whether its actor equals the existing
`certified_box3000_rerun` actor.

## Methods

Notation: theta_j the actor after task j, beta a per-parameter importance, d_p = max(u_p - theta_p, theta_p - l_p) the
largest displacement the box allows parameter p.

| Config | Paper | What it does here |
|---|---|---|
| MaxLID | Def. 3, Sec. IV-B | the existing search: largest mean log-width box whose certificate holds |
| Hard-Fisher / Hard-SI (A1) | Sec. III-B4, pruning | freeze the top fraction of parameters by current-task importance (width 0), search the rest |
| Hard, lookahead (A2) | Sec. III-B4, lookahead | freeze the fraction *least* important to the next task; the next task's important parameters stay movable |
| Soft-Fisher / Soft-SI (B1) | Sec. III-B4, R(T) = -beta^T d | objective mean log width - lam * mean_p beta~_p d~_p |
| Soft, lookahead (B2) | Sec. III-B4, lookahead | objective mean log width + lam * mean_p beta~_p d~_p |
| Lookahead-Gradient (C) | new | importance \|g\|, g a REINFORCE estimate of the next task's objective gradient; soft variant uses the displacement in sign(g)'s direction |
| Checkpoint-LID (D) | Sec. IV-D | every certified checkpoint of the search is a candidate; optional early stop |
| Multi-LID (E) | Sec. IV-D | candidates from several constructions; selection rule picks the box to project onto |

Importance estimators (`adaptive_lid/importance.py`):
- **Empirical Fisher** (current task): mean squared gradient of log pi(a_t | s_t) over the task's last 20,480 training
  transitions (its last 10 PPO rollouts, the data closest to theta_j), exact over the distinct (cell, action) pairs.
  This is the reference code's estimator with the logged action in place of the class label.
- **SI** (current task): Zenke's per-task Omega = relu(w / (Delta^2 + xi)), xi = 0.1, with w the path integral of
  -g * delta over the task's own PPO run (g: unclipped gradient of PPO's actor loss; delta: the change made by Adam and
  the projection). The reference code instead takes a short adaptation on a data batch after training; the online
  path integral is Zenke's original formulation and needs no extra data.
- **Lookahead Fisher**: the empirical Fisher on the buffer's pairs.
- **Lookahead SI**: the reference code's short adaptation (`SITracker`): 50 full-batch Adam steps (lr 1e-3) on a copy of
  the actor, here on PPO's clipped surrogate over the buffer, accumulating the raw path integral (no normalisation);
  relu is applied so it can be used as a weight.
- **Lookahead gradient** (new, RL-specific): g = mean_t A_t grad log pi(a_t | s_t), A the normalised discounted
  return-to-go of the buffer's observed (training) rewards; importance |g|, direction sign(g). For a box, the largest
  first-order gain on the next task's objective is sum_p |g_p| d_p^{dir(g_p)}, which the directional soft objective
  rewards. A small buffer gives a noisy local estimate; nothing about it is a guarantee of next-task utility.
- **Random** (control): uniform scores, the same mask size.

Normalisation (soft objective): beta~ = beta / mean(beta) over the searched parameters (mean 1), d~ = d / (max_width/2)
(the search's own cap), so the extra term lies in [0, lam * max beta~] and lam is comparable across estimators.

Mask selection: exactly round(fraction * n_eligible) parameters, ties broken by a seeded random key. The reference code
thresholds at `torch.quantile` with strict inequalities, which with many tied scores selects far fewer than requested
(63% of the task-1 actor's weights have zero Fisher, from units inactive in every visited cell). Eligible parameters
exclude the unbounded ones (first-layer weights of an input that is 0 in every state) and coordinates already pinned by
the outer box.

Lookahead buffer (`adaptive_lid/lookahead.py`): `transitions` steps (default 2048 = one PPO rollout) of the current
actor theta_j sampled at temperature 1, in the next task's training environment (no model or reward table is read).
The next task's PPO run is shortened by the buffer size, so lookahead and non-lookahead runs use the same number of
interactions; `lookahead_maxlid` is the control that pays for a buffer and ignores it.

Selection rules (`adaptive_lid/training.py`, applied after every optimiser step):
- `largest` (E1): the largest-mean-width candidate, fixed.
- `closest` (E2): argmin over candidates of ||Pi(theta') - theta'||^2; a proposal already inside a candidate is kept.
- `best_objective` (E3): a proposal inside a candidate is kept; otherwise the candidate whose projection has the
  lowest PPO actor loss on the current minibatch (data PPO already collected on the new task: no extra interaction,
  no old-task data). This is the reference code's `best_loss`.
- `fixed_closest`, `fixed_best_objective` (E4): the dynamic rule runs for a warm-up of `lock_after` = 200 optimiser
  steps (about 1% of a task's ~19,500), then the candidate it chose most often is kept for the rest of the task.
  Locking at the very first step is not meaningful: Adam's first step moves every coordinate by about lr, so the first
  proposal already leaves every candidate and the one-step losses differ by noise (seen in a smoke test, where it
  locked the tiny step-300 checkpoint). `fixed_lookahead_gain`: chosen before the task by the largest first-order gain
  on the buffer's gradient estimate. Without lookahead, the only choice that is fixed before the task is
  data-free, i.e. `largest` (E1).

Switching between candidates keeps the per-iterate guarantee because every candidate was verified for every retained
task, and every iterate lies in the candidate it was projected onto (tested, including the float32 greedy actions).
The union of candidates is never treated as one box. After task j+1 the next search runs inside the candidate holding
theta_{j+1} (so all of task j+2's candidates are subsets of it, and certified for tasks <= j+1).

## Differences from the source paper

- **Specification.** The paper certifies (minimum) accuracy on held-out samples, with Hoeffding / Chebyshev finite-sample
  corrections. Here the specification is the expected discounted return of the greedy policy, certified by the robust
  Bellman value over a confidence set of MDPs (unknown dynamics), which already holds with probability >= 1 - delta.
- **Search.** The paper uses Cooper's alternating gradient descent-ascent on interval widths with a soft-accuracy
  surrogate; this project's search is an augmented Lagrangian on log half-widths with a logit-margin surrogate and a
  sound certificate checked every 10 steps (unchanged). Freezing is a pinned coordinate rather than a zeroed gradient
  (equivalent at initial width 0).
- **Checkpoints are filtered.** The reference code keeps every checkpoint and reports each one's certified accuracy;
  here a checkpoint enters the collection only if it certifies the full guarantee for every retained task.
- **Multiple tasks with several candidates.** Each candidate is grown inside the box the parameters lie in after the
  previous task (as the reference code's `outer_bbox` = the last-used box), and is explicitly re-verified for every
  earlier task.
- **Soft regularisation (B1/B2)** is described in the paper but not evaluated or implemented in the reference code.
- **Lookahead gradient importance** and **directional displacement** are new, RL-specific.
- **Online SI** for the current task instead of the reference code's post-hoc short adaptation.
- **Exact-count masks** instead of quantile thresholds (above).
- **Mask fractions**: the paper's Table I reports "pruning proportion" for lookahead runs as the frozen fraction of
  least-important parameters (best 0.825) and for current-task runs as small fractions (best 0.05). Here `fraction` is
  always the frozen share of the eligible parameters.

## Settings

The setting of the main experiment is the reported PPO-PGD run: `slippery_5x5_sequence`, greedy certificate,
confidence sets with delta = 0.01 per task (joint 0.95), rho = 1, 3000 box-search steps, 1M PPO steps per task.

## Results (slippery 5x5 sequence, 10 seeds, run 2026-11-06/07)

Full tables and figures: `artifacts/runs/slippery_5x5_sequence/adaptive_lid/report/` (`report.md`, `summary.csv`,
`transitions.csv`, `scan.csv`, `final_returns`, `new_task_heatmap`, `scan_size_vs_downstream`,
`sequence_size_vs_downstream`). 290 sequence runs (29 configurations x 10 seeds) and a two-task scan (37 task-1
candidate types x 5 seeds, task 2 trained separately inside each).

**Soundness.** 290/290 runs keep every guarantee (each task's return after every later task >= its certified bound).
1,944 box searches all found a certified box; all 3,312 candidates passed re-verification for every retained task; no
point-box fallback was needed. The deployed float32 actor's greedy action was certified in 2,742/2,742 checks. The
stricter tie check (every action within the float32 rounding-error bound of the best logit is certified) failed in 17,
all in hard-isolation runs, where PPO drives the movable weights large and the rounding bound reaches ~0.01: the deployed
policy is certified, but a different floating-point evaluation order could pick an uncertified action. MaxLID through
the new pipeline reproduces `certified_box3000_rerun` exactly (returns and guarantees, 10/10 seeds).

**Guarantees are the same rule for every method**: rho = 1 times the confidence-set certified value of each task's
learned policy. Task 1's guarantee is identical across methods (shared theta_1); later guarantees differ only because
methods reach different policies.

Final mean return over the five tasks (exact, greedy), paired difference from MaxLID (Wilcoxon p):

| Config | Final | Δ vs MaxLID | p |
|---|---|---|---|
| MaxLID | 0.427 ± 0.040 | | |
| Soft-SI (lam 1) | 0.458 ± 0.039 | +0.031 ± 0.052 | 0.70 |
| Hard-SI (5%) | 0.449 ± 0.027 | +0.022 ± 0.042 | 0.56 |
| Lookahead soft gradient (lam 1, directional) | 0.449 ± 0.022 | +0.022 ± 0.032 | 0.49 |
| Multi-LID, closest | 0.446 ± 0.036 | +0.019 ± 0.046 | 0.85 |
| Soft-Fisher (lam 1) | 0.424 ± 0.022 | -0.004 ± 0.027 | 0.85 |
| Hard-Fisher (5%) | 0.401 ± 0.023 | -0.026 ± 0.027 | 0.49 |
| Hard-Fisher / Hard-SI (50%) | 0.323 / 0.304 | -0.10 / -0.12 | 0.06 / 0.04 |
| Checkpoint-LID: best objective / closest / fixed | 0.372 / 0.277 / 0.234 | -0.06 / -0.15 / -0.19 | 0.70 / 0.08 / 0.01 |
| Lookahead hard 80% (Fisher / SI / gradient) | 0.170 / 0.206 / 0.185 | -0.22 to -0.26 | < 0.01 |
| Controls: random mask 20% / lookahead MaxLID | 0.413 / 0.425 | -0.014 / -0.003 | 0.77 / 1.00 |

**Answer to the research question (on this benchmark): no measurable gain.** No adaptation-aware construction beats
MaxLID significantly under the same guarantees. Soft biasing (SI, lookahead gradient), 5% SI isolation and multi-LID
selection tie MaxLID within noise (+0.02 to +0.03, s.e. 0.03 to 0.05). Hard isolation hurts monotonically with the frozen
fraction, for current-task and lookahead importance alike. The paper's best lookahead setting (freeze ~80% least
next-task-important) is the worst configuration here, below a random mask of the same size. Checkpoint selection
hurts: the closest and fixed rules settle in small early boxes (geometric-mean width 0.16 and 0.08 vs 0.60).

**Size vs downstream.** Volume does not predict the next task's return: in the scan the within-seed Spearman correlation
of the geometric-mean width with task-2 return is -0.02 (search step +0.16). The box's first-order gain on the next task's
true objective (analysis only: it uses the true model) predicts it well: +0.63 in the scan, +0.43 to +0.60 per
transition in the sequence runs. Direction matters more than volume, but neither current-task importance nor a
2,048-transition lookahead estimate recovers that direction well enough to help. In the scan, MaxLID checkpoints from
step 1,500 on all reach task-2 returns of 0.57-0.60 (the final box 0.571); earlier ones are worse. The paper's
"best LID appears early" effect is within noise here.

**Plasticity cost of projection.** Even MaxLID's projection removes 73% of the norm of each proposed Adam step (tasks
2-5); hard isolation raises this to 82-100%.

**Cost.** LID construction (search, float32 certification, verification, analysis) takes ~2 min per run for one
construction per task and ~14-15 min for the 7-construction multi-LID; lookahead uses 2,048 transitions per task,
charged to the next task's PPO budget, so every configuration uses exactly 5M interactions.

**Not run.** The lookahead buffer-size sweep (only 2,048 was evaluated), multiplicity from random initialisations
(`init_log_jitter`, implemented and tested but not in the experiment), and the 8x8 sequence.
