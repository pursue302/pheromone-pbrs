# Pheromone Potentials for Learning and Planning

**CS4620J Reinforcement Learning · Group 13**

How can a controller use experience from successful trajectories? We compare shaping the training reward with ranking simulated movements at decision time. On AntMaze Medium, planning guidance reached the far goal in 48/48 trials, compared with 25/48 without guidance and 7/48 with training-only shaping. Results changed on unfamiliar routes.

[Read the paper](paper/main.pdf) · [Compile the paper or regenerate its figures](paper/README.md)

## Getting Started

Use Python 3.11 or 3.12 in a fresh environment. Run these commands in a terminal with Git and Python on your PATH.

```bash
git clone https://github.com/pursue302/pheromone-pbrs.git
cd pheromone-pbrs
python -m pip install -r requirements.txt
python run.py list
```

The root [requirements](requirements.txt) provide NumPy and Matplotlib. Each experiment's requirements file includes these packages, so you can also go straight to the experiment and run its install command. Use separate environments for experiments 05–06 and 07 because the simulators require different MuJoCo versions. All guides assume the repository root as the working directory.

## Experiments

| Guide | Question and evidence |
| --- | --- |
| [01 · Goal Preservation](workspace/01_goal_preservation/) | Exact planning shows when repeated bonuses distract an agent from the goal and how potential differences preserve it. |
| [02 · Source Audit](workspace/02_source_audit/) | A MountainCar replication isolates the effect of resetting eligibility traces between episodes. |
| [03 · Controlled Study](workspace/03_controlled_study/) | Grid navigation and MountainCar comparisons test return estimates, adaptive mixing and retention of early experience. |
| [04 · Navigation Validation](workspace/04_navigation_validation/) | Independent seeds test ten methods on three layouts with paired comparisons. |
| [05 · PointMaze](workspace/05_pointmaze_medium/) | Continuous navigation tests whether adaptive memory improves learning across eight starts. |
| [06 · AntMaze](workspace/06_antmaze/) | A shared controller compares training rewards and planning guidance, then tests route transfer. |
| [07 · Placement Follow-Ups](workspace/07_placement_v2/) | Truncated demonstrations, reduced friction and robotic pushing test the limits of guidance. |

## Repository Map

| Path | Contents |
| --- | --- |
| [paper/](paper/) | Manuscript, compiled PDF, figure inputs and build instructions. |
| [run.py](run.py) and [configs/](configs/) | Entry point and named experiment presets for the early studies and paper build. |
| [workspace/environments/](workspace/environments/) and [workspace/policies/](workspace/policies/) | Shared [grid dynamics](workspace/environments/gridworld.py), [MountainCar environment](workspace/environments/historical.py), [SARSA updates](workspace/policies/sarsa.py) and reference agents. |
| [tools/](tools/) | [Trace-reset driver](tools/run_direct_reset.py) and analysis scripts for the [controlled study](tools/recompute_controlled.py) and [independent validation](tools/recompute_fresh.py). |
| [docs/](docs/) | [Experiment inventory](docs/INVENTORY.json), [archived source hashes](docs/FROZEN_SOURCE_HASHES.json) and [historical verification records](docs/verification/). |
| [MANIFEST.json](MANIFEST.json) | File sizes and SHA-256 hashes. Run `python run.py verify` to check this checkout. |

The runner creates `runs/` or `analysis_results/` as needed. These local outputs are ignored by Git. Choose a fresh output name when repeating a command. Some historical raw training records and models are distributed separately. Each guide identifies the saved evidence available here and the commands for new runs.

## References

### Pheromone Learning and Source Code

- Bromuri, S. (2019). [Dynamic Heuristic Acceleration of Linearly Approximated SARSA(λ): Using Ant Colony Optimization to Learn Heuristics Dynamically](https://doi.org/10.1007/s10732-019-09408-x). *Journal of Heuristics*, 25, 901–932. The [source audit](workspace/02_source_audit/) uses [RLACOSarsaLambda at commit 95786b3](https://github.com/SB-BISS/RLACOSarsaLambda/tree/95786b39b9ee8c5e004e71ccfa790304cbb3f684).
- The historical MountainCar experiments use [OpenAI Gym v0.10.5](https://github.com/openai/gym/tree/v0.10.5) and [Gehring’s tile coding implementation](https://github.com/gehring/tilecoding). See the [upstream files and licenses](workspace/02_source_audit/upstream/) and [compatible policies](workspace/policies/).
- The [pinned source snapshot](workspace/02_source_audit/upstream_author/) includes the [original license](workspace/02_source_audit/upstream_author/LICENSE). The experiments use the [ported agents](workspace/policies/author_port/) and [reference policy variants](workspace/policies/paper_author/).

### Reward Shaping and Temporal-Difference Learning

- Ng, A. Y., Harada, D., & Russell, S. (1999). [Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf).
- Wiewiora, E. (2003). [Potential-Based Shaping and Q-Value Initialization Are Equivalent](https://arxiv.org/abs/1106.5267).
- Devlin, S., & Kudenko, D. (2012). [Dynamic Potential-Based Reward Shaping](https://eprints.whiterose.ac.uk/id/eprint/75121/2/p433_devlin.pdf).
- van Seijen, H., & Sutton, R. S. (2014). [True Online TD(λ)](https://proceedings.mlr.press/v32/seijen14.html).
- Grześ, M. (2017). [Reward Shaping in Episodic Reinforcement Learning](https://www.ifaamas.org/Proceedings/aamas2017/pdfs/p565.pdf).
- Müller, H., & Kudenko, D. (2025). [Improving the Effectiveness of Potential-Based Reward Shaping in Reinforcement Learning](https://arxiv.org/abs/2502.01307).

Selected [papers and theory checks](workspace/03_controlled_study/references/) are included in the repository. See the [project paper](paper/main.pdf) for the full bibliography.

### Project Contributions and Attribution

The project builds on established potential-based reward shaping and Monte Carlo estimation. Our work covers compatibility with the historical environment, eligibility-trace repair, terminal potential handling, trajectory-return estimates, memory mixing and comparisons of training-time and planning-time guidance. The experiment guides link to protocols, scripts and saved results. AI tools assisted with coding and writing.
