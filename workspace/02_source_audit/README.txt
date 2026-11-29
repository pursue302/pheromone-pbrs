Replication of the paper's static pheromone experiment
====================================================

Formal training runs the original author's complete learn() methods in
paper_author/. The earlier experiment.py supplies the index projection and
FastCoder, which were checked against the original tile coder. This experiment
uses the original TD loop and omits mixing, exploration bonuses, and adaptive
weights.

Start with replication_results.html, replication_results.txt, and summary.json.
PROTOCOL.txt records the settings fixed before the results were available.
results/manifest.json records source digests. run_replication.py runs the
experiment, and analyze_replication.py calls the original author's statistics.
author_metrics.py extracts find_best_results from the public PlotResultsM3D.py.
It preserves the zero-based index of the best episode and the author's ATBS
definition, which accumulates elapsed time up to the start of that episode.

paper_author/       Complete original SARSA, HA, and PA classes and minimally
                    altered versions.
PA_frozen.patch     Adds the local dynamic check to freeze the static field
                    fully. The original static switch is a separate control.
PA_*eq38.patch      Replaces the TrueOnline shaping expression with equation 38
                    from the paper for sensitivity checks.
gym_legacy/         Historical Gym v0.10.5 MountainCar and seeding, with
                    import compatibility changes.
upstream/           Retrieved plotting and statistics code, historical Gym
                    files, and provenance.
source_versions.json records the code versions. build_sources.py records
the generation process. This experiment keeps the original treatment of
eligibility traces, initial and terminal potentials, and success labels.

The offline archive contains the following training artifacts.

results/priors/       Teacher records at 200 episodes and the mature checkpoint,
                      original tile coding, actual cost, and stability checks.
                      Project-generated pickle files transfer tau and the coder.
results/teachers/     Full episode, timing, quality, and model records for four teachers.
results/runs/         920 student runs with 200 full episodes, original rewards,
                      and the original author's metrics.
results/models/       Final Q, eligibility traces, and pheromone. All student Q
                      values start at zero.
results/trajectories/ Step-by-step samples for seven methods on the first main seed.
smoke/                Short integration checks outside the formal statistics.

package_inventory.json preserves the original archive digests. Entries with
path_encoding use percent-encoded UTF-8 for the archived filename.

The main comparison uses 100 new student seeds, historical Gym, the original
script's exploration decay, and a prior trained for at least 1,000 episodes.
All 100 static runs load the same pheromone file and coder, as in the original
script. The study also retains an early prior, the original static switch,
unshaped controls using the same coder, and files from two more teachers.

The paper and source differ in their environment and equation 38. The archive
retains all independent 20-seed sensitivity comparisons. The exact Gym version
and the original static file are unknown, so the study is an approximation.

Reference environment: Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3, Numba 0.61.0,
six 1.17.0, and Matplotlib 3.10.0. The historical Gym source is ported directly.
The code uses feedback/experiment.py and the shared author_port. The original
standalone archive called the former pheromone_feedback_2019/experiment.py.
The source checks also use five compatibility files and LICENSE from the
author_direct_comparison_20261120/author_agents snapshot, supplied by the
standalone archive independently of the earlier training records.

Run these commands from this directory:

  python -m unittest -v test_replication
  python run_replication.py --workers 8
  python analyze_replication.py

Training refuses to overwrite an existing manifest. Run a new cohort and
write its report in the new data directory with:

  python run_replication.py --out results_again --workers 8
  python analyze_replication.py --out results_again

Keep the frozen training files intact after the formal runs.

Author repository: https://github.com/SB-BISS/RLACOSarsaLambda
Pinned author revision: 95786b39b9ee8c5e004e71ccfa790304cbb3f684
Paper: https://link.springer.com/content/pdf/10.1007/s10732-019-09408-x.pdf
Historical environment: https://github.com/openai/gym/blob/v0.10.5/gym/envs/classic_control/mountain_car.py
