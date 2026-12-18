# certified_crl

Certified continual RL. After training on a task, the package certifies a box of actor parameters. The box comes with a
lower bound on that task's expected return, which holds for every policy in the box. Later tasks train inside the
intersection of all certified boxes, so every earlier bound keeps holding.

The code moved here verbatim from the experiments, so results are unchanged. The sources were the FrozenLake pipeline
(`purl/frozenlake/core/methods/{adapt_certified,continual_certified,task_models}.py`) and the
MountainCar/CartPole/Acrobot scripts (`purl/experiments/{mountaincar_certified_retention,continual_confidence_bounds}.py`).
Those modules now import from here and keep re-exporting the old names.

## Modules

| Module | What it does |
|---|---|
| `networks` | Linear/ReLU actors as parameter lists, free first-layer weights, float32 box rounding and deployment check |
| `bounds` | interval bounds over a parameter box: logit gaps, possible greedy actions, softmax probabilities |
| `tabular` | dense tabular (dict) models: Bellman backup, worst case over a confidence set (`interval_min`), greedy and sampled certificates, exact return |
| `box_search` | the augmented-Lagrangian box search (`grow_box`) and the certification of one task on tabular models (`certify_source`, `certify_with_fallback`) |
| `exact_model` | sparse exact models (`ExactTaskModel`, torch CSR kernel, start distribution, per-state reward) and the retention target worst + ρ(J − worst) |
| `retention` | certification of one task on sparse models (`certify_task`, `search_box`), region intersection and re-certification |
| `confidence` | KL confidence intervals; sparse confidence sets of a kernel from rollouts, and robust values over them |

## Evaluation metrics

The subpackage `metrics/` computes continual-RL evaluation metrics for this method and for the baselines:
* standard metrics: AP, forgetting, BWT/FWT, AUC, CORA isolated forgetting;
* retention against thresholds;
* certificate gaps, success rate and coverage;
* normalisation, and bootstrap and Monte Carlo intervals.

It reads both run-log formats. Run `python -m purl.certified_crl.metrics.report` for tables and figures; definitions are in
`metrics/README.md`. It lives in a subpackage so that the runners' source hashes (`purl/certified_crl/*.py`,
non-recursive) do not change.

## Assumptions to know

- **Two model representations.**
  - Dense dict models (`tabular`, `box_search`) have a single integer `start` state and an optional `gamma`.
  - Sparse `ExactTaskModel`s (`exact_model`, `retention`, `confidence`) have a start distribution and are undiscounted.
- **`certify_source` assumes non-negative returns.** Its target is `retain_fraction` × the certified value. The sparse
  `certify_task` instead targets worst + ρ(J − worst), which handles costs.
- **Default target action sets need a deterministic model with a `goal`.** That default (`target_action_sets`) applies
  only when `grow_certified_orthotope` gets no explicit `target`.
- **Two near-duplicates are kept as separate variants**, so results stay bitwise identical:
  - `tabular.kappa_action_sets` vs `exact_model.kappa_action_sets`;
  - `box_search.certify_with_fallback` vs `retention.search_box`.

## Tests

From the repo root: `python -m unittest discover -s purl/certified_crl -p 'test_*unittest.py' -t .`
