# Colosseum continual-RL sequences

Continual-RL task sequences built from [Colosseum](https://github.com/MichelangeloConserva/Colosseum) MDP families
(`colosseum.mdp`), run under the FrozenLake continual protocol with the baselines of
`../frozenlake/core/methods/crl_baselines` and the certified method (PURL).

- `core/tasks.py`: a task = one Colosseum instance (family, Colosseum seed, `mdp` kwargs). The exact kernel, rewards and
  start distribution are read from the instantiated graph; the actor sees hand-picked features plus the task id.
- `core/env.py`: Gymnasium env stepping the exact kernel (Colosseum's own dynamics), with the transition log the
  confidence sets use.
- `core/confidence.py`: per-task MDP confidence set from the training transitions (KL intervals on transitions,
  empirical-Bernstein intervals on rewards, union bound over entries, counts and tails).
- `core/runner.py`: one method x one seed over a sequence; `result.json` in the FrozenLake schema (readable by
  `purl.certified_crl.metrics.report frozenlake`).
- `settings/sequences.yaml`: `minigrid_rooms_sequence`, `taxi_sequence` (5 tasks each); `settings/baselines.yaml`.
- `cli/launch_sweep.py`: pinned multi-seed launcher; `cli/report.py`: summary tables and figure per sequence.

Colosseum (v1.2, GitHub main) is installed on the tmpfs locallib used for the runs (`pip install --no-deps` of the
clone plus dm-env, gin-config, sparse, toolz, pydtmc, numba, ...); its `mdp_creation.py` needs a one-line patch for
numpy 2 (`numpy.core._exceptions` import). The returns are undiscounted H-step returns; the model dicts carry a virtual
start state so that `certified_crl.tabular` (single start state) applies to Colosseum's start distributions.
