# Follow-up experiments

The manuscript and compiled report are in ../../paper. The antmaze directory contains the per-seed coverage and friction records. The push directory contains the final evaluator, geometry audit and frozen table. Archived outputs remain in push/data; new runs write to push/rerun.

Run python experiments/placement_v2/plot_results.py from the repository root to regenerate the three vector figures (Matplotlib and NumPy). Run python experiments/placement_v2/push/b1_closeout.py --help for the simulator verification, zero-weight and episode evaluation modes. The Push evaluation used Meta-World 3.1.2 and MuJoCo 3.3.0. The earlier uncorrected pilot is superseded. The episode comparison uses 20 matched initial seeds and a noisy scripted expert. It does not test reward shaping in SAC.

The authoritative coverage diagnostic is the per-state hit_rate in data/b2_geometry_rows.json under push. The delivered RESULT.md contains inconsistent constant-pool counts; the manuscript uses the per-state records.
