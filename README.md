# World-model planning benchmark

A harness to benchmark world-model planning loops.

How much search is worth doing when your world model is wrong? This CPU-first
benchmark separates the **environment**, **world model**, and **planner** so you
can change one at a time. Start with exact dynamics, introduce a systematic
bias, then train a tiny Joint-Embedding Predictive Architecture (JEPA) and plan
in its learned latent space.

## Quickstart

From the repo root with Python 3.10+ (a virtual environment is recommended):

```sh
pip install -e . && wmpb run --output runs/quickstart && wmpb report runs/quickstart/results.json
```

Open `runs/quickstart/leaderboard.md`, `success.png`, and
`trajectories.png`. This runs CEM with the exact model on four seeded reach
episodes, without PyTorch. Add `--env door` to the `run` command to
try the obstructed task.

### Train the JEPA and reproduce the benchmark

On Linux or Windows, install PyTorch from the CPU wheel index first to avoid
downloading GPU dependencies. On macOS, skip the first line and let the extra
install PyTorch from PyPI. The commands use CPU on either platform.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[learned]'

wmpb train --env reach
wmpb train --env door
wmpb sweep --env reach door --model oracle biased jepa \
  --planner random cem mppi gradient --samples 64 256 1024 --episodes 5 \
  --output runs/example
wmpb report runs/example/results.json
```

Training writes one checkpoint per environment under `checkpoints/`. The
sweep evaluates every requested combination, records unsupported gradient/oracle
pairs as skips, and writes `results.json` (including trajectories, per-plan
latencies, and skips) and `episodes.csv` (one scalar-only row per episode).
Use `wmpb sweep --help` for seeds, horizon, replanning cadence, and other controls.
With no arguments, `wmpb sweep` runs the oracle and biased baselines without a checkpoint.

## Example results

The committed plots and [full leaderboard](docs/results/leaderboard.md) come
from the commands above: seeds 0–4, horizon 20, execute 3 actions before
replanning, at most 60 environment steps, and 4 search rounds for iterative
planners. These are small teaching experiments, not performance claims; times
vary by hardware. Success rates are based on only five episodes per cell.

Best-ranked planner per model at 1,024 candidates per plan (success is ranked
first, then mean final distance):

| Env | Model | Planner | Success | Mean final distance |
| --- | --- | --- | ---: | ---: |
| Door | Oracle | MPPI | 80% | 0.120 |
| Door | Biased | CEM | 20% | 0.527 |
| Door | JEPA | Gradient | 0% | 0.816 |
| Reach | Oracle | CEM | 100% | 0.056 |
| Reach | Biased | MPPI | 40% | 0.287 |
| Reach | JEPA | MPPI | 100% | 0.062 |

In this run the JEPA was usable for reaching. On the door task, only random
shooting scored any JEPA successes (one of five at 64 and at 256); increasing
the budget to 1,024 did not close the gap to exact dynamics.

![Success rate against candidate budget for each planner and model](docs/results/success.png)

![Paired-seed point-mass trajectories for the best planner per model](docs/results/trajectories.png)

The trajectory panels show one matched seed per environment, at the largest
budget, with the best-ranked planner for each model. The circle is the goal
region; the wall gap is the only passage on the door task.

## How it works

1. **Environment.** Both tasks use a 2D point mass. Actions in `[-1, 1]^2`
   displace it up to 0.16 on each axis. The goal is reached within Euclidean
   distance 0.10. On `door`, the spawn and target are both below the door and
   on opposite sides of the wall: moving directly toward the target gets stuck.
2. **World model.** The oracle rolls out exact transitions; the biased oracle
   applies the wrong action gain and a fixed drift. The JEPA encodes positions
   and predicts future embeddings with a residual, action-conditioned network.
   It learns from random four-step rollouts and predicts stop-gradient future
   embeddings, not pixels or rewards. A variance floor prevents a constant
   embedding from satisfying the objective, and a weak covariance penalty
   discourages redundant latent dimensions. Checkpoints are selected on
   independent validation rollouts, not benchmark success.
3. **Planner.** Each minimizes terminal latent distance plus 0.1 times mean
   distance along the predicted trajectory. Random shooting picks the best of
   uniform samples. CEM refits a Gaussian to its best samples. MPPI uses a
   softmin-weighted update of its sampling mean. Gradient planning optimizes
   bounded action sequences with Adam through the frozen JEPA; the oracles
   don't offer action derivatives.
4. **Model-predictive control (MPC).** The planner proposes `H` actions.
   The harness executes only the first `k` on the real environment, then encodes
   the new observation and replans. Success and final distance are measured
   in the environment, not the model. Seeds are matched across configurations.

The budget is a cap on candidate trajectories scored **per plan**, not per
iteration. Random shooting uses one batch; CEM and MPPI split the budget across
batches. Gradient planning uses an equal number of restarts per round (rounding
down if necessary), counts its final forward evaluation, and requires at least
two samples and two rounds. These costs aren't identical: backpropagation takes
extra compute even at equal candidate counts. A **model call** is one batched
rollout evaluation, not one candidate or one latent step. The report includes
success rate, mean final distance and steps, median wall-clock time per plan,
and mean calls per episode; the raw outputs also count actual candidate rollouts.

## Extend it

- **Environment:** Implement `Env` in [envs.py](wmpb/envs.py): expose an
  action dimension, a goal observation, seeded reset, step, distance, and
  success. Register the new environment in `ENV_NAMES` / `make_env`.
  Observation images are optional; the included task models use only state.
  To use the exact baselines, provide a vectorized `transition`. The example
  JEPA data sampler and report's geometry are specific to the two toy tasks;
  adapt those for new observation spaces or environments.
- **Model:** Implement `WorldModel` in [models.py](wmpb/models.py):
  `encode` maps one observation to a latent, `predict` takes candidate
  actions of shape `(batch, horizon, action_dim)` and returns
  `(batch, horizon, latent_dim)`, and `distance` scores future latents
  against the goal. Register the name in `MODEL_NAMES` and construction in
  `benchmark.sweep`. To enable gradient planning, also implement
  `DifferentiableModel.differentiable_distances` in PyTorch.
- **Planner:** Implement `Planner.plan` in [planners.py](wmpb/planners.py).
  Use the supplied RNG, return one bounded action sequence with observed
  batch-call and candidate counts, and register it in `PLANNER_NAMES` /
  `make_planner`. Use the shared cost to compare search methods rather than
  changing the cost and the planner at the same time.

To run the checks locally:

```sh
pip install -e '.[dev]'
ruff check . && ruff format --check . && pytest
```

The PyTorch test is skipped if the learned extra is not installed.
