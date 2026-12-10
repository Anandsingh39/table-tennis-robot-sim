# Table tennis robot simulation

MAE 547 course project by Anandsingh Chauhan (individual). OpenArm v2 arms with
paddles in MuJoCo: ball juggling with a heuristic hitting law, two-robot rallies
with MPC swings, and a self-play reinforcement-learning shot strategy.
Camera perception is not required: controllers see the simulator's ball position
plus specified Gaussian noise (σ = 2 mm per axis at 200 Hz).

## Quick start: one click (instructor's laptop)

1. Install **Python 3.10 or newer, 64-bit**, from https://www.python.org
   (Windows: tick "Add python.exe to PATH").
2. Run the launcher for your system:
   - **Windows:** double-click `run_demo.bat`
   - **macOS:** double-click `run_demo.command` (or run `bash run_demo.sh` in Terminal)
   - **Linux:** `bash run_demo.sh`
3. The **first run** creates a private environment `.venv-demo/` and installs the
   packages, CPU only (about 5 minutes, once). Then three demos run in a row and
   each video opens when it is ready (files in `results/demo/`):

| Demo | What it shows | Time on a laptop CPU |
|---|---|---|
| `juggle` | one arm juggles with noisy sensing + EKF and the heuristic hitting law | ~15 s |
| `rally` | two arms on rails exchange flat drives, every swing an MPC solution | ~35 s |
| `learned` | the trained self-play policy plays 2 points against the hand-designed controller; prints the score | ~5–8 min |

The trained policy is included (`trained/flat_selfplay_policy.pt`), so nothing is
retrained. To run one demo, or to watch it in MuJoCo's interactive viewer instead
of a video:

```bash
run_demo.bat rally                 # Windows (macOS/Linux: bash run_demo.sh rally)
run_demo.bat juggle --viewer       # interactive window (on macOS the viewer needs mjpython)
.venv-demo/bin/python scripts/play_learned.py --points 10   # evaluate the policy on more points
```

The launcher was tested from a fresh clone in a clean environment.

Retraining note: self-play data and game models record a signature of the exact controller
(configuration and `tt/` source). After any edit to `tt/`, retraining starts with a fresh data
collection (see "Adaptive MPC and motion-aware self-play" below); running or evaluating the
included policy is not affected.

## Repository map

| Path | Contents |
|---|---|
| `tt/` | the simulation and control modules (table below); every module starts with a docstring naming its block and key equations |
| `scripts/` | one runnable script per experiment (table below); each takes `--config`, most take `--video` / `--snapshot` / `--viewer` |
| `config/` | all parameters (YAML), each with its source; experiment configs `extends:` `default.yaml` |
| `trained/` | `flat_selfplay_policy.pt`: the trained self-play PPO policy (no retraining needed) |
| `tests/` | unit and integration tests (`python -m pytest`) |
| `results/` | result summaries, figures and videos used in the presentation |
| `run_demo.py`, `run_demo.bat/.command/.sh` | the one-click demonstration (see Quick start) |

### Modules by architecture block (`tt/`)

| Block | Module(s) | Method |
|---|---|---|
| M1 scene / robot | `model.py` | OpenArm v2 MJCF edited with MjSpec: one arm, torque motors, paddle at the flange, ball, table (rail for rallies) |
| M2 ball flight | `aero.py` | dv/dt = g − k_d‖v‖v + k_m(ω × v) applied through `xfrc_applied` |
| M3 contact | `contact.py` | impulse law J_n = −m(1+e)u_n + Coulomb friction, impact-time rewind |
| M4 sensing + estimation | `sensing.py` | 200 Hz position + Gaussian noise; EKF on [p, v]; χ² bounce detection |
| M5 prediction | `predictor.py` | RK4 rollout to the hitting height / plane (with the table bounce) |
| M6 hitting law | `juggle_law.py` (juggling), `shot.py` (rally) | n = (v_out − v_in)/‖·‖, v_p·n = (v_out·n + e v_in·n)/(1+e); shooting for rally shots |
| M7 planning | `kinematics.py`, `planner.py`, `trajectory.py` (juggling); `mpc.py`, `fk_casadi.py`, `feasibility.py` (rally) | IK + quintic; MPC swing (CasADi/IPOPT) |
| M8 control | `control.py` | computed torque τ = M(q̈_d + K_p e + K_d ė) + h |
| M9 evaluation | `metrics.py`, `log_utils.py`, `render.py`, `evaluation.py` | metrics from logs, NPZ logs, videos, rally statistics |
| orchestration | `sim.py` + `juggler.py` (juggling), `rally.py` (one arm), `rally2.py` + `rally_player.py` (two arms), `launcher.py` (serves) | main loops and state machines chaining M2–M8 |
| RL (extra credit) | `strategy.py`, `game_model.py`, `ppo_policy.py`, `selfplay_ppo.py`, `selfplay_data.py`, `selfplay_protocol.py` | shot strategy, learned game model, PPO league self-play, data and scoring |
| infrastructure | `config.py` | YAML loading with `extends:` |

### Scripts

| Script | Purpose |
|---|---|
| `inspect_model.py`, `view_scene.py` | Phase 0–1: model report; hold the ready pose |
| `validate_ballistics.py`, `drop_tests.py` | Phase 2–3: ball-flight and contact validation |
| `workspace_scan.py`, `tracking_test.py` | Phase 4: hit-plane choice; stroke tracking test |
| `juggle.py`, `monte_carlo.py`, `make_figures.py` | Phase 5–7: juggling runs, Monte Carlo, figures and tables |
| `rally_feasibility.py`, `rally_return.py`, `two_robot_rally.py`, `compare_controllers.py` | extra credit: feasibility, one-arm return, two-robot rallies, controller ablation |
| `selfplay_es.py`, `collect_transitions.py`, `train_game_model.py`, `train_selfplay_ppo.py`, `eval_selfplay_ppo.py`, `run_selfplay_rounds.sh` | RL: CEM baseline; data collection, game model, PPO, evaluation, the 3-round pipeline |
| `play_learned.py` | evaluate / film the trained policy (vs the controller or vs itself) without retraining |
| `plot_selfplay_training.py`, `make_showreel.py`, `make_rally_video.py` | training curves and presentation videos |

## Results: where each reported number lives

| Result | Evidence in this repository |
|---|---|
| Juggling Monte Carlo (15 conditions × 50 seeds, all reach 200 bounces; apex error −0.85 ± 1.05 mm at σ = 2 mm) | [results/mc_summary.md](results/mc_summary.md), figures `results/mc_*.png`, comparison with the papers in [results/replication_table.md](results/replication_table.md) |
| MPC single-arm return (100/100 balls, landing RMS 6.8 mm) | [results/e1_summary.md](results/e1_summary.md), [results/mpc_formulation.md](results/mpc_formulation.md) |
| Two-robot MPC rallies: lob, rail and flat drives (flat: 20/20 rallies at the 30-hit cap, 12,822 / 12,858 solves converged, median 27 ms) | [results/e2_summary.md](results/e2_summary.md), [results/e2_rail_summary.md](results/e2_rail_summary.md), [results/e2_flat_summary.md](results/e2_flat_summary.md), video [results/e2_flat_rally.mp4](results/e2_flat_rally.mp4) |
| Long flat-drive rally (seed 3: 140 shots, ended only by the 140-shot cap) | [results/rally_long.mp4](results/rally_long.mp4), hit times and end reason in [results/rally_long_clips/broadcast.json](results/rally_long_clips/broadcast.json) (one file per camera) |
| RL final test (200 held-out points per opponent; vs cooperative 159 W / 0 L / 41 D) | [results/selfplay_ppo_flat_final_summary.md](results/selfplay_ppo_flat_final_summary.md), full log [results/selfplay_gpu/flat/final_eval.log](results/selfplay_gpu/flat/final_eval.log); evaluated policy = [trained/flat_selfplay_policy.pt](trained/flat_selfplay_policy.pt) (byte-identical to `ppo_flat_r3_s1/policy_best.pt`) |
| RL training pipeline (2200 + 1540 + 1540 = 5,280 points, 8-member ensemble, 3 seeds × 4,000 PPO iterations per round, seed selection) | [results/selfplay_gpu/flat/driver.log](results/selfplay_gpu/flat/driver.log), `results/selfplay_gpu/flat/collect_r*.log`, `results/selfplay_gpu/game_model_flat_r*.md`, `results/selfplay_gpu/ppo_flat_r*_s*/best_full_evaluation.json` |
| RL training curves (in-model reward vs cooperative 0 → ~+0.75; rally length 30 → ~5 strokes) | [results/selfplay_gpu/flat/plots/ppo_reward.png](results/selfplay_gpu/flat/plots/ppo_reward.png), plus `ppo_losses.png`, `full_mujoco.png`, `game_model.png` in the same folder (drawn by `scripts/plot_selfplay_training.py`) |
| Earlier CEM shot-strategy add-on | [results/rl_summary.md](results/rl_summary.md), [results/rl_training.png](results/rl_training.png) (CEM curves, not the PPO run) |

Raw data (transition shards, game-model checkpoints, the 111 MB per-point evaluation JSON) stay local; every
summary above was generated from them by the scripts listed under "Scripts".

## Manual setup (development)

Use Python 3.10 or newer in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements-demo.txt   # simulation + trained-policy evaluation
python -m pip install -r requirements.txt        # everything, incl. training and tests
```

On a headless Linux machine choose a renderer before starting Python:
`export MUJOCO_GL=egl` (GPU) or `export MUJOCO_GL=osmesa` (CPU). The launcher does
this automatically.

## Architecture and model assumptions

```mermaid
flowchart TD
    S["MuJoCo scene, ball flight and contact"] --> B["Ball state"]
    B --> E["Noisy position and EKF: juggling"]
    B --> T["True state: rallies"]
    E --> J["Flight predictor and juggling law"]
    T --> R["Flight predictor and shot planner"]
    J --> Q["IK and quintic trajectory"]
    R --> M["MPC swing"]
    Q --> C["Computed-torque control"]
    M --> C
    C --> S
    S --> L["Logs and evaluation"]
```

| Module | Implementation | Responsibility |
|---|---|---|
| M1: model | `tt/model.py` | OpenArm modification, paddle, table, mirrored opponent, optional rail |
| M2-M3: physics | `tt/aero.py`, `tt/contact.py` | Gravity, drag, optional Magnus force, event-based impacts |
| M4: sensing | `tt/sensing.py` | Seeded position noise, delay/dropout, juggling EKF |
| M5-M6: prediction and shots | `tt/predictor.py`, `tt/juggle_law.py`, `tt/shot.py` | Impact prediction, desired outgoing ball velocity and paddle state |
| M7-M8: planning and control | `tt/planner.py`, `tt/mpc.py`, `tt/control.py` | Joint trajectories, constrained MPC swings, torque tracking |
| M9: evaluation | `tt/metrics.py`, `tt/evaluation.py`, `scripts/two_robot_rally.py` | Trial statistics, provenance, timing diagnostics, logs and plots |

Physical parameters, gains and assumptions are documented in `config/default.yaml`;
other YAML files inherit with `extends`. Paths in `extends` are relative to the
containing file. Cycles and non-mapping configurations are rejected.

Ball-paddle and ball-table impacts use the explicit impulse model; their native
MuJoCo contacts are disabled. MuJoCo can produce bouncing soft contacts through
its solver parameters; the explicit model makes the chosen restitution law and
impact timing directly testable. Ignoring paddle reaction from the lightweight
ball and the selected contact/aerodynamic coefficients are modeling assumptions.

The two-robot controller currently uses **true ball states**, even if an inherited
`sensing` section configures an EKF for juggling. Rally noise/delay robustness must
not be inferred from that section. Rallies are cooperative returns, not a claim
of competitive human-level play. Initial serving uses a launcher; subsequent
hits are performed by the two simulated arms.

## Evaluate the extra-credit task

The full configurations keep their existing settings. Use held-out seeds and a
separate tag for each condition:

```bash
python scripts/two_robot_rally.py --config config/rally2.yaml --rallies 50 --max-hits 30 --target-hits 20 --seed-start 1000 --workers 4 --tag nominal --output-dir results/evaluation --save-logs
```

For a rail experiment, use `--config config/rally_rail.yaml`. A configuration
derived from one of these files can override `mismatch.true_drag_coefficient` or
`mismatch.true_paddle_restitution` while keeping the controller's nominal model
unchanged. Keep evaluation seeds consistent between comparisons. Do not tune on
the held-out evaluation seeds.

Outputs are:

| Output | Contents |
|---|---|
| `<tag>_evaluation.json` | Effective configuration, source/config hashes, dependency versions, execution settings, summary and trial records |
| `<tag>_trials.csv` | One row per seed, including fault, hit count, wall time and execution error |
| `<tag>_runs/seed_XXXXXX.json` | Atomic checkpoint for each trial, including solver records and timing samples |
| `<tag>_runs/seed_XXXXXX.npz` | With `--save-logs`: ball state, actual/desired joint states, torques, paddle pose, planning timings and contact events |
| `<tag>_summary.md`, `<tag>_rally.png` | Report and plots, including the case where no hits succeed |

Append `--resume` to the same command to reuse compatible completed trials.
Execution errors are retried; missing requested NPZ logs cause a trial to rerun.
Changed parameters, source, numerical dependency versions, worker settings or
runtime platform reject old checkpoints; use a new tag for a new experiment.

Execution errors remain in the success-rate denominator and cause a nonzero
exit status. They are distinct from physical misses. Add
`--min-success-rate 0.8` to require at least 80% of requested trials to reach
`--target-hits`; otherwise physical faults are reported without making the
evaluation command itself fail. This is a user-selected engineering threshold,
not an instructor-specified grading rule.

Confidence intervals use independent seeded trials as the unit of replication,
not hits within a rally. Hit statistics describe observed, capped runs; reaching
the cap does not establish an uncapped lifetime or indefinite stability.

The simulator runs synchronously: **physics pauses during optimization**. Reports
separate MPC solve time, the planning tick for both players, and simulation/wall
time. Budget-overrun counts are diagnostics; these experiments do not inject
solver latency into the plant or establish real-time hardware execution. Timing
also depends on the machine and worker count. Acceleration limits in the MPC
approximate torque feasibility; executed torque saturation is reported separately.

## Validation

The lightweight regression tests need NumPy and PyYAML but no physics engine:

```bash
python -m unittest discover -s tests -p test_evaluation.py -v
```

With core simulation dependencies and pytest installed, run the existing physics,
controller and rally tests without optional PyTorch tests:

```bash
python -m pip install pytest
python -m pytest --ignore=tests/test_selfplay_ppo.py
```

Install the full requirements to include the PPO tests. The lightweight tests
cover failed/empty trials, confidence intervals, strict JSON, interrupted-run
checkpoints, incompatible resumes, configuration inheritance and juggling timing
bookkeeping. They do not replace the physics/rally integration tests.

The historical summaries and videos under `results/` are existing experiment
artifacts. Fresh performance claims should cite a newly generated evaluation
bundle and the commit/configuration used to produce it. See
`results/mpc_formulation.md` and `results/related_work.md` for the existing
formulation and references.

## Adaptive MPC and motion-aware self-play

The proposed controller is opt-in: `config/rally_adaptive.yaml` enables it on
the rail rally. Existing configurations keep the legacy controller behavior.
No performance gain or new video is claimed until these configurations are run
in the full simulator.

The normal contact plane is attempted first. A converged normal strike does
not launch additional searches. After failure, the controller ranks alternate
contact planes with a small IK/velocity screen and tries at most two additional
hard MPC problems. Screening is a heuristic, not a feasibility certificate.
Only a converged full MPC probe replaces the normal choice; failed probes do
not replace the selected warm start or a converged plan in execution.

The adaptive controller can interrupt a return trajectory when the next ball
arrives. It starts the accepted replacement plan from the current desired
position/velocity, and includes the strategy's rail recovery target in the
MPC terminal cost. It retains the existing follow-through and motor limits.
The added solve budget can increase wall time; evaluate it alongside hit rate.
See `rally.adaptation` in `config/rally.yaml` for all screening settings.

Run a small paired comparison first:

```bash
python scripts/compare_controllers.py --rallies 4 --max-hits 6 --workers 2
```

The four conditions are baseline, contact search only, recovery only, and both.
All use the same serve seeds and physical settings. Results include per-condition
evidence plus `comparison.json` and `comparison.md`. A final comparison should
use more held-out serves. Existing nominal results already reach their hit cap,
so improvements may appear only under harder shots. Try the existing flat-shot
scenario with `--config config/rally_flat.yaml`; report ties and regressions too.

To rerender the same baseline/adaptive serve after successful simulations,
append `--videos --video-hits 6`. This generates actual MP4s using the existing
camera settings. No prerecorded result is substituted if simulation fails.

For a single adaptive demo:

```bash
python run_demo.py rally --config config/rally_adaptive.yaml --rallies 1 --max-hits 6 --workers 1
```

The new self-play configuration, `config/selfplay_adaptive.yaml`, uses 25
features: the original seven, time-to-contact, seven normalized own joint
positions, seven normalized own joint velocities, both rail velocities, and
remaining recovery time. Original CEM policies use the unchanged seven-feature
prefix. Old seven-feature PPO checkpoints cannot be used as 25-feature policies.

Collection records proposed and executed actions separately. The game model
continues to take the *proposed* action as input: its learned environment
includes the controller's feasibility adjustment. Executed actions are retained
for diagnosis, not substituted into the PPO likelihood calculation. Collection
shards and learned models record the controller/configuration signature;
changing the controller requires new data and retraining.

On a machine with the full dependencies, use fresh tags:

```bash
python scripts/collect_transitions.py --config config/selfplay_adaptive.yaml --points 2000 --workers 4 --tag adaptive_round1
python scripts/train_game_model.py --config config/selfplay_adaptive.yaml --data adaptive_round1 --tag adaptive_r1
python scripts/train_selfplay_ppo.py --config config/selfplay_adaptive.yaml --model results/selfplay_gpu/game_model_adaptive_r1.pt --tag adaptive_r1
```

The actor starts with its mean at the cooperative action. An optional outcome
uncertainty penalty changes the learning targets, not the recorded match score.
The model's observation bounds and training initial states come only from
training points; held-out points are reserved for model validation.

Every 250 training iterations, and at the end, the adaptive recipe evaluates
the policy in full MuJoCo against fixed opponents. This CPU step can be
expensive. Its six points per opponent are a checkpoint gate, not a final
performance estimate. `policy_best.pt` is selected only from completed full
evaluations; errors and time limits do not become draws. `policy.pt` remains
the latest iterate. `--skip-full-eval` permits a quick training check but does
not establish playing strength. The CEM opponent is labeled as the legacy
policy, not a newly trained baseline.

Run the final policy on a separate held-out serve block:

```bash
python scripts/eval_selfplay_ppo.py --config config/selfplay_adaptive.yaml --policy results/selfplay_gpu/ppo_adaptive_r1/policy_best.pt --tag adaptive_final --points 100 --workers 4 --seed-start 9000000
```

Full validation uses a different serve block from the periodic training checks.
For a later data round, pass `--policy` to the collector to gather current-policy
failures and then refit the model. Do not reuse incompatible old shards.

Additional checks:

```bash
python -m unittest discover -s tests -p test_adaptive_controller.py -v
python -m unittest discover -s tests -p test_selfplay_protocol.py -v
python -m unittest discover -s tests -p test_adaptive_learning.py -v
```

The neural tests are explicitly skipped without PyTorch. State-machine tests
with injected planning services do not validate OpenArm physics or rally success.
