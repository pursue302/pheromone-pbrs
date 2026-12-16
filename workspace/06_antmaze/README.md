# 06 · AntMaze Medium and Large

This extension studies whether pheromone potentials built from successful
trajectories improve navigation with the eight-actuator MuJoCo Ant. It tests
two uses of those potentials. One ranks action candidates during deployment.
The other changes the reward used to train a SARSA controller whose evaluation
policy has no access to the field. The original U-Maze SAC experiment is
available in [the historical study](legacy_u_maze/README.md).

## Methods and protocol

The main protocol uses AntMaze Medium-v5 and Large-v5 with sparse rewards,
a fixed goal cell, and noisy resets in two fixed starting cells per map. The
middle and far routes are 4 and 10 grid moves on Medium and 6 and 16 on Large.
The episode limits are 500 and 700 real steps, respectively. Goal success pays
+1 and ends the episode. The original discounted return is `0.99 ** (T - 1)`
for a success at step `T` and zero for a timeout.

The shared controller uses the known maze map and breadth-first search to
pick the next waypoint. At each decision it samples 12 candidates, simulates
each for 10 environment steps using the same MuJoCo model, and executes the
first 5 steps of the selected candidate. The unshaped controller ranks
candidates using waypoint distance. It uses the same map, reset seeds, and
simulation budget as the shaped controls.

The spatial field credits the last visit to each position bin in a successful
episode. Its score decays with the remaining steps, and shorter successful
trajectories receive more weight. `static` uses frozen teacher data, `dynamic`
uses recent successes, and `gate` mixes them with local dynamic weight
`0.5 * n / (5 + n)`, where `n` is the smoothed local success count.
`fixed50` uses equal weights. These fields include a posture factor calibrated
from teacher data. The `distance`, `posture`, and `distance_pose` arms isolate
parts of that heuristic. The main planning experiment adds a discounted
terminal field value to the candidate score. The field is frozen after the
collection budget and queried during evaluation.

The primary planning study uses 1,000 real collection steps per start tier,
12 confirmation seeds (31–42), and 8 fresh evaluation resets per tier and
seed. Development seeds 11–13 select the weight, which was 30 for both maps.
The teacher uses 36 candidates per decision and supplies three successes per
tier. Its recorded collection cost is 1,213 real steps on Medium and 1,979 on
Large, in addition to the per-arm budget.

| CLI protocol | What it tests | Main code |
| --- | --- | --- |
| `planning` | Candidate ranking with spatial fields, plus simulation-budget and posture controls | [complex_study.py](complex_study.py) |
| `sarsa` | The same SARSA controller with the field in the TD reward, candidate ranking, or both | [complex_sarsa.py](complex_sarsa.py) |
| `training`, `training-replication` | Candidate-feature SARSA with PBRS in the real training reward and the field disabled at evaluation | [complex_learner.py](complex_learner.py) |
| `exact` | Terminal-aware planning with the same shaping coefficient in the TD reward and simulated candidate score | [complex_exact.py](complex_exact.py) |
| `transfer` | Local progress fields transferred from three Medium middle-start demonstrations | [complex_transfer.py](complex_transfer.py) |
| `novel`, `coverage` | Held-out long-route cells and a switch based on teacher coverage | [complex_coverage.py](complex_coverage.py) |
| `options` | Finite-depth planning with a learned macro-action transition model | [complex_option_planner.py](complex_option_planner.py) |

The training-only student adds a potential difference over each action block
to the sparse reward. Its discount is `0.99 ** k` for a block of `k` real steps.
The field is fixed within each episode and is zero at success or timeout.
The student updates its action-value weights during training and retains the
shared waypoint and physics planner at evaluation. The learner uses 2,000
real training steps per start tier, with no information from the frozen
evaluation bank during training.

The local transfer field indexes experience by projected distance and velocity
toward the next waypoint. Online deposition can use completed segments from
episodes that never reach the goal. The shared transfer weight of 4 was chosen
on Medium development data. `terminal_local` allows online deposition only
from successful episodes, and `segment_nopose` removes the posture factor.
The GeneratedA and GeneratedB maps have far routes of 28 and 36 grid moves.

## Results from the archived runs

On Medium, the matched SARSA comparison used eight seeds (61–68) with
six far-start evaluations per seed. Success was **25/48** without the field,
**7/48** with training alone, **48/48** with planning alone and **32/48**
with both. The following fixed-start planning study used a separate cohort.

| Fixed far start | Paired seeds | Adaptive success | Unshaped success | Mean original return, adaptive / unshaped |
| --- | ---: | ---: | ---: | ---: |
| Medium | 12 | 91/96 | 34/96 | 0.04744 / 0.01081 |
| Large | 12 | 91/96 | 27/96 | 0.00680 / 0.00084 |

All 12 fixed-start seeds on each map improved over the unshaped planner.
The main comparisons had Holm-adjusted `p = 0.00098` for each map. For Medium,
distance-only reached 77/96, distance plus posture reached 93/96, and static
reached 96/96. The results establish the benefit of adding the adaptive field
to this fixed-start planner. The stronger controls leave the separate
contribution of adaptive mixing unresolved.

The primary training-only comparison recorded 40/48 versus 30/48 on Medium
(8 pairs, `p = 0.25`) and 22/24 versus 15/24 on Large (4 completed pairs,
`p = 0.50`). These are far-start results from the field-free evaluation.
The later replication is reported separately because it uses a fresh cohort
and only a subset of the planned pairs was completed.

In local transfer, static, dynamic, and adaptive fields all improved far-start
success over the unshaped planner on the two official maps. The adaptive arm
scored 28/30 versus 13/30 on Medium and 20/30 versus 7/30 on Large. Posture
alone scored 26/30 on Medium and 27/30 on Large. On held-out Medium starts
in the spatial study, the adaptive field scored 167/272 versus 199/272.
A post hoc coverage split favored the field on covered routes (63/64 versus
47/64) and favored the baseline on uncovered routes (104/208 versus 152/208).

On GeneratedA the adaptive local field reached the goal in 24/25 versus 8/25
episodes while averaging a lower original discounted return. On GeneratedB it
reached the goal in 8/20 versus 1/20. The physical audit of GeneratedB seed
154 recorded a goal arrival at step 217 using a shortcut over an obstacle.
The trajectory changed cells 14 times on a map whose shortest ground route
requires 36 moves. These runs measure environment goal arrivals. Only the
checked trajectories support statements about the ground route.

## Reproduction

Run from the repository root using Python 3.11 or 3.12. The
[requirements](requirements.txt) include the shared packages, Gymnasium-Robotics
and MuJoCo 3.3.7. Install [experiment 07](../07_placement_v2/) separately.

```bash
python -m pip install -r workspace/06_antmaze/requirements.txt

# Replay one paired SARSA seed. Repeat with seeds 62 through 68 for all pairs.
python workspace/06_antmaze/run_complex.py --maze Medium --protocol sarsa --arm none --seed 61
python workspace/06_antmaze/run_complex.py --maze Medium --protocol sarsa --arm gate --placement td --seed 61
python workspace/06_antmaze/run_complex.py --maze Medium --protocol sarsa --arm gate --placement planning --seed 61
python workspace/06_antmaze/run_complex.py --maze Medium --protocol sarsa --arm gate --placement both --seed 61

# Examples from the other protocols
python workspace/06_antmaze/run_complex.py --maze Medium --arm none --seed 31
python workspace/06_antmaze/run_complex.py --maze Medium --arm gate --seed 31
python workspace/06_antmaze/run_complex.py --maze Medium --protocol training --arm gate
python workspace/06_antmaze/run_complex.py --maze Large --protocol transfer --arm gate
python workspace/06_antmaze/run_complex.py --help
```

Each command creates a new directory under `runs/antmaze/` by default.
Use `--out` for an explicit new directory. Each protocol defaults to its
first registered seed and evaluation bank, and the registered strength is
read from its lock file. Add `--trace` to planning to save the far-start
trajectories. Use `--verify-reference` to check for exact episode-by-episode
agreement with the frozen record. In the tested Linux environment, replays of
four configurations matched the original scripts row for row, while
the same replays differed from their frozen records. For example, Medium
seed 31 with no shaping reached the goal in 5/8 far-start resets locally and
4/8 in the handoff record. Recomputing the paired statistics from the frozen
records reproduces the published tables.

Rebuild the paired tables, the three figures, and the coverage diagnostics
from the frozen data without running MuJoCo. These commands need only the root dependencies. The analysis writes `paired_summary.json` and `results_tables.md` under `runs/antmaze/`.

```bash
python workspace/06_antmaze/complex_analysis.py
python workspace/06_antmaze/complex_figures.py
python workspace/06_antmaze/complex_diagnostics.py
```

Replay the audited GeneratedB episode using:

```bash
python workspace/06_antmaze/complex_fast_audit.py
```

[data/](data/) contains frozen demonstration inputs, development locks, and
per-seed records bundled by stage. Each stage file maps the original run
filename to its record. The `rows` field uses
`[is_training, start_tier, step_count, goal_reached]`, with tier 0 for middle
and tier 1 for far. Paired analyses use the intersection of completed training
seeds and the original environment reward. Physically simulated candidates and
real environment interactions are counted separately.
