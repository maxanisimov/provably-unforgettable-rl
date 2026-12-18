# Continual-RL baselines: source provenance and compatibility

All repository facts were checked on 2026-11-05: commit SHAs and dates through the GitHub API, licences from each
repository's LICENSE file, and the files themselves downloaded at the pinned commit and read. "Decision" uses the task's
cases:

- **A**: reused directly.
- **B**: adapted.
- **C**: incompatible, so reimplemented with reference code consulted.
- **D**: no usable code, so implemented from the paper.

Code paths are relative to
`purl/frozenlake/core/methods/crl_baselines/`. The code was developed in the CertifiedContinualLearning research
repository ("this repository" below); the in-repo files it names now live under `purl/shared/`.

## What was copied, ported or written

- **Vendored verbatim:** `vtrace.py` only. Its single change is an added provenance header; the Apache-2.0 header is
  kept and the licence is in `THIRD_PARTY_LICENSES/`.
- **Ported (translated or adapted, with attribution):** pieces whose logic was taken from licensed (MIT) code. The
  attribution sits in each module's docstring, and the licence texts are in `THIRD_PARTY_LICENSES/`:
  - pathint (SI);
  - Avalanche (LwF KD loss, PNN `MLPAdapter`, A-GEM projection);
  - continual_rl (CLEAR losses and reservoir, P&C structure).
- **In-repo reuse:**
  - EWC uses the project's `purl/shared/ewc_ppo.py` unchanged.
  - Every method trains with the project's PPO, through a hook copy of `ppo_utils.ppo_train`
    (`crl_baselines/trainer.py`) that is bit-identical to it.
- **Reimplemented from the paper:** GEM, MAS, Policy Consolidation, PackNet, ER and the multitask oracle. For these the
  original or reference code was read but not copied, because it is unlicensed, research-only or CC-BY-NC.

## Provenance table

| Baseline | Source repository | Version / commit | Licence | Decision | Compatibility notes |
|---|---|---|---|---|---|
| Sequential fine-tuning | this repository, `purl/shared/ppo_utils.py` (`ppo_train`) | working tree | repo | **A** (in-repo) | Bit-identical to `continual_certified --mode unconstrained` (tested). |
| EWC (Kirkpatrick et al. 2017) | this repository, `purl/shared/ewc_ppo.py` (`compute_ewc_state`, `ewc_penalty`) | working tree | repo | **A** (in-repo) | Bit-identical to `continual_certified --mode ewc`. Fisher = sampled-action estimator on 10k training states. Reference for the exact categorical Fisher: GMvandeVen/continual-learning `e6d795aa81b9` (2025-11-05, MIT). |
| SI (Zenke et al. 2017) | https://github.com/ganguli-lab/pathint (official) | `86c5e07c5603` (2018-08-14) | MIT | **B**: ported from TF1 | `PATH_INT_PROTOCOL` (`omega_decay='sum'`): unregularised gradient × actual update, relu on the running Ω, quadratic penalty. ξ = 0.1 (pathint's permuted-MNIST setting). Cross-check: Avalanche `synaptic_intelligence.py`. |
| MAS (Aljundi et al. 2018) | https://github.com/rahafaljundi/MAS-Memory-Aware-Synapses (official) | `c3e6a855cdde` (2018-10-08) | none ("research purposes") | **C** | Official code consulted, not copied. Ω = mean per-state \|∂‖logits‖²/∂θ\|. Summed over tasks as in the official `accumelate_reg_params` (Avalanche decays by 0.5 instead). |
| LwF (Li & Hoiem 2016) | https://github.com/ContinualAI/avalanche `avalanche/training/regularization.py` | `eb075be393e1` (2025-03-11; release v0.6.0, 2024-10-29) | MIT | **B** | KD loss ported (`kl_div(log_softmax(s/T), softmax(t/T), batchmean)`, T = 2). "Old heads" become old task ids substituted into the input (see the README). The official lizhitwo/LearningWithoutForgetting is MATLAB. |
| Experience Replay | — (Continual World's perfect-memory replay is SAC/TF2 with no licence; no PPO implementation found) | — | — | **D** | Implemented as CLEAR without behavioural cloning (the CLEAR paper's ablation). This is the valid replay for an on-policy learner: off-policy V-trace correction, persistent critic. |
| A-GEM (Chaudhry et al. 2019) | https://github.com/facebookresearch/agem (official, archived) | `45421499483b` (2019-02-28) | MIT | **B** | The projection is ported from Avalanche `agem.py` (`eb075be`, MIT). The RL memory loss follows Continual World `methods/agem.py` (`73f63bb4fa0b`; consulted only, since it has no licence). |
| GEM (Lopez-Paz & Ranzato 2017) | https://github.com/facebookresearch/GradientEpisodicMemory (official, archived) | `34c6b8e9a060` (2018-10-22) | **CC-BY-NC-4.0** | **C** | Not copied. aimagelab/mammoth `models/gem.py` (`e75a491c69fd`, 2026-05-20) also carries the GEM licence header, so it was not copied either. The dual QP is solved exactly by active-set enumeration, cross-checked with `scipy.optimize.nnls`. quadprog is GPL and not installed, so it is not used. |
| CLEAR (Rolnick et al. 2019) | no official code. Reference: https://github.com/AGI-Labs/continual_rl `continual_rl/policies/clear/` | `f2754bb28275` (2023-06-02) | MIT | **B** | Losses and reservoir are ported; the learner changes from IMPALA to the shared PPO. V-trace is vendored from https://github.com/facebookresearch/torchbeast `torchbeast/core/vtrace.py` `0af07b051a21` (2021-09-15, Apache-2.0, archived). |
| Policy Consolidation (Kaplanis et al. 2019) | https://github.com/ChristosKap/policy_consolidation (author code: TF1 + OpenAI baselines ppo2) | `8e3710c1123e` (2019-05-12) | **none** | **C** | Reimplemented from paper eqs. 7–9. Defaults match `run_single.py` (cascade 8, ω = 4, ω₁,₂ = 1, β = 0.5, lr·ω^−k, `var_init='equal'`, `full_kl=True`). The `tc.py` entropy sign error is not reproduced. |
| PackNet (Mallya & Lazebnik 2018) | https://github.com/arunmallya/packnet (official) and https://github.com/awarelab/continual_world `continualworld/methods/packnet.py` | `7b6032cd0890` (2018-10-07); CW `73f63bb4fa0b` (2023-05-18) | none / none | **C** | Continual World's RL schedule is reimplemented: owner masks, `left/(left+1)` pruning with CW's threshold rule, biases frozen after task 1. The licensed cross-reference is Avalanche `models/packnet.py` (MIT). Retraining uses 10% of each task's environment steps; CW's default is 0. |
| PNN (Rusu et al. 2016) | https://github.com/ContinualAI/avalanche `avalanche/models/pnn.py` | `eb075be393e1` | MIT | **B** | `MLPAdapter` (α, V, ReLU, U) is ported. Laterals enter every layer after the first, including the policy output (Avalanche's classifier head has none). |
| Progress & Compress (Schwarz et al. 2018) | no official code. Reference: https://github.com/AGI-Labs/continual_rl `continual_rl/policies/progress_and_compress/` | `f2754bb28275` | MIT | **B** | Ported onto PPO: active-column reset, KL(AC‖KB), online EWC (γ = 0.99, "full" Fisher normalisation), progress/compress split ½/½. The paper's α scale on the adaptors, which continual_rl omits, is added. |
| Multitask oracle | — | — | — | **D** (native) | The project's PPO on `MultiTaskEnv` (task drawn per episode). |
| Single-task networks (reference) | — | — | — | **D** (native) | Fresh network per task. Used as the forward-transfer reference. |
| KL-PPO (PC control) | — | — | — | **D** (native) | PC with N = 1. Separates the change of PPO objective from consolidation. |

## Libraries considered and why none is installed

| Library | Version checked | Why not used directly |
|---|---|---|
| ContinualAI/avalanche | v0.6.0 / `eb075be` | Supervised strategy templates: plugins hook into `SupervisedTemplate` callbacks and datasets, not an RL loop. Installing it pulls in torchvision and other dependencies; the venv was left unchanged. |
| ContinualAI/avalanche-rl | `0ee4a2d543a7` (2023-04-13) | Pins `avalanche-lib==0.3.1`, `gym==0.23.1`, `numpy==1.23.5`; incompatible with torch 2.10 / numpy 2.2 / gymnasium 1.3. Only EWC. |
| awarelab/continual_world | `73f63bb4fa0b` | TF2 SAC; no licence. Consulted only. |
| TTomilin/COOM | `7929801176c6` (2026-03-05), MIT | TF 2.11 discrete SAC; its EWC Fisher is a summed-logit heuristic. |
| aimagelab/mammoth | `e75a491c69fd`, MIT (gem.py: GEM licence) | Supervised `ContinualModel.observe`. |
| AGI-Labs/continual_rl | `f2754bb28275`, MIT | IMPALA/monobeast learner; ported pieces only. |
| facebookresearch/salina (salina_cl) | `8be2e0461a04` (archived), MIT | Brax/SAC agent API; Gaussian-policy Fisher. |
| lebrice/Sequoia | `7e12ff8ed67f`, GPL-3.0 | Copyleft, unmaintained, heavy dependencies. |
| mikelma/componet (PackNet/ProgNet on PPO) | `7257a17e9dbb` (2024-07-20), GPL-3.0 | Closest match, but copyleft; not consulted for code. |
| quadprog / qpsolvers | 0.1.13 (py3.10) / 4.13.0 | GPLv2+ / LGPLv3. The GEM QP has at most 4 constraints and is solved exactly without them. |

**Environment changes: none.** The baselines use only the existing `.venv` packages (torch 2.10.0, numpy 2.2.6,
scipy 1.15.3, gymnasium 1.3.0), already pinned in `requirements.txt`.
