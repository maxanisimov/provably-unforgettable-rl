# Provably Unforgettable RL (PURL)

PURL trains a policy on each task of a sequence in turn. After each task it certifies a box of actor parameters with a
lower bound on that task's return, and constrains later training to stay inside every earlier box, so all earlier
bounds keep holding. Training and certification happen in the same run.

## Install

Python 3.10 or later, from the project root:

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt  # CPU-only torch: add --extra-index-url https://download.pytorch.org/whl/cpu
```

`requirements.txt` installs the package in editable mode with the test and plotting extras. `pip install -e .`
installs only what training needs.

## Run PURL

Run every command from the project root, and give each experiment a fresh output directory:

```bash
mkdir -p artifacts && OUT=$(mktemp -d "$PWD/artifacts/purl-run.XXXXXXXX")
```

### FrozenLake and Four Rooms

```bash
python -m purl.frozenlake.core.methods.continual_certified \
  --sequence slippery_5x5_sequence --mode certified --critic-protocol persistent \
  --seed 0 --outputs-root "$OUT"
```

- Sequences: `slippery_5x5_sequence`, `slippery_8x8_sequence`, `four_rooms_sequence`
  ([sequences.yaml](purl/frozenlake/settings/continual/sequences.yaml)).
- Result: `$OUT/<sequence>/certified_sharedcritic/seed_0/result.json` (`returns`, `guaranteed`, `guarantee_holds`).

### MountainCar, CartPole and Acrobot

Each run has two steps. `--setup` records the settings and source checksums, then one worker runs per seed with the
same options:

```bash
args=(purl/experiments/run_discrete_continual_rl.py --suite cartpole --algo sac --method certified
      --target-entropy-ratio 0.5 --run-dir "$OUT/run")
python "${args[@]}" --setup --seeds 0      # for several seeds: --seeds 0 1 2, then one worker each
python "${args[@]}" --seed 0
python "${args[0]}" --report "$OUT/run"    # optional: aggregate finished seeds into report.md
```

For the other tasks, replace everything before `--run-dir`:

| Task | `args` |
|---|---|
| CartPole | `purl/experiments/run_discrete_continual_rl.py --suite cartpole --algo sac --method certified --target-entropy-ratio 0.5` |
| Acrobot | `purl/experiments/run_discrete_continual_rl.py --suite acrobot --algo ppo --method certified` |
| MountainCar | `purl/experiments/run_voloshin_mountaincar_continual_rl.py --algo sac --method certified` |

Results are written to `seed_0/certificates.json` (bounds and earlier-task checks) and `seed_0/stages.json` (returns).
Workers refuse to run if the source files changed after setup, so start a new run directory after editing code.

### Useful options

- `--certificate-model confidence|exact`: certify against a confidence set learned from rollouts, or against the
  exact model. FrozenLake defaults to `confidence` and the control tasks to `exact`. The control tasks' confidence
  set collects 10⁹ transitions per task by default (`--cert-transitions`).
- `--retain-fraction ρ`: the guarantee keeps a fraction ρ of each task's certified return.
- `--policy sampled` (FrozenLake only): certify the softmax policy instead of the greedy one.
- `--method <baseline>`: run a baseline on the control tasks instead (`lwf`, `clear`, `ewc`, `packnet`, ...). See
  `--help`.

### Quick check (under 2 min each on CPU)

Short runs may give weak or zero bounds. For the control tasks, add the options to `args` so that `--setup` records
them; a worker given options that differ from setup refuses to run.

| Task | Append |
|---|---|
| FrozenLake | `--total-timesteps-override 2048 --box-steps-override 20 --extra-transitions 1000000` |
| CartPole, MountainCar | `--steps-per-task 4096` |
| Acrobot (with `--suite acrobot_m6v4`) | `--steps-per-task 4096 --certificate-model confidence --cert-transitions 100000 --cert-streams 50` |

## Outputs

Default output roots are under `artifacts/`. Set `PURL_ARTIFACTS` to change them. The figure scripts in
[plots/](purl/plots/) read previously saved runs from the directory in `PURL_LEGACY_ROOT`.

## Code

- [certified_crl](purl/certified_crl/README.md): the method (interval bounds, box search, retention, confidence sets)
  and [evaluation metrics](purl/certified_crl/metrics/README.md).
- [frozenlake](purl/frozenlake/): PPO training, task sequences and
  [continual-RL baselines](purl/frozenlake/docs/continual_baselines/README.md).
- [experiments](purl/experiments/), [discrete_state_envs](purl/discrete_state_envs/), [shared](purl/shared/): control
  runners, finite-MDP task models and training utilities.
- [colosseum](purl/colosseum/README.md) (MiniGridRooms, Taxi; needs the external Colosseum package) and
  [bellman_certificate](purl/bellman_certificate/scripts/) (continuous MountainCar).

## Tests

```bash
python -m pytest purl  # about 4 min on CPU
```
