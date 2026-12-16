# 07 · When Does Planning Guidance Transfer?

These follow-ups test whether the AntMaze result survives changes to demonstrations and friction, then ask whether trajectory memory helps a robot push an object. The fixed-field experiments here use different runs from the adaptive SARSA comparison in [06](../06_antmaze/).

## AntMaze Medium

| Demonstrations | No field | Training only | Planning only | Both |
| --- | ---: | ---: | ---: | ---: |
| Full | 25/48 | 6/48 | 46/48 | 34/48 |
| First 40% removed | 25/48 | 10/48 | 48/48 | 27/48 |

After reducing friction from 1.0 to 0.7, success was 8/36 without guidance and 34/36 for static, dynamic and fixed mixtures. Adaptive guidance reached 36/36. Static guidance left only two failures, limiting the comparison between update rules.

The [AntMaze archive](antmaze/) contains per-seed results. The original follow-up training driver is absent. To reproduce the table, run the following Python code from the repository root. It excludes training episodes, middle starts and smoke runs.

```python
from pathlib import Path
import json

for folder in ("a1_high/a1", "a1_low/a1", "a3_f070"):
    counts = {}
    for path in (Path("workspace/07_placement_v2/antmaze") / folder).glob("*.json"):
        record = json.loads(path.read_text())
        arm = tuple(record["config"][1:3])
        counts.setdefault(arm, []).extend(
            ok for train, tier, steps, ok in record["rows"] if not train and tier == 1
        )
    for arm, trials in sorted(counts.items()):
        print(folder, *arm, sum(trials), "/", len(trials))
```

## Meta-World Push

The corrected evaluator gives all controllers the same noisy expert reference and 20 matched starts. The planners compare five candidate actions over two steps. The frozen potential was built from 60 demonstrations.

| Success criterion | Noisy expert | Distance | Distance + potential |
| --- | ---: | ---: | ---: |
| At any point | 6/20 | 8/20 | 9/20 |
| At the final step | 4/20 | 4/20 | 3/20 |

Adding the field gained five starts and lost four on within-episode success. There was no clear advantage over distance alone. The separate ten-step geometry audit found table hits on 0% of aligned queries and 2.3% of repositioning queries. Use the per-state `hit_rate` in [the geometry records](push/data/b2_geometry_rows.json) for this diagnostic.

## Reproduce the figures and Push evaluation

Use a fresh Python 3.11 or 3.12 environment from the repository root. The [requirements](requirements.txt) include shared packages, Meta-World 3.1.2 and MuJoCo 3.3.0. Keep this environment separate from 05 and 06.

```bash
python -m pip install -r workspace/07_placement_v2/requirements.txt
python workspace/07_placement_v2/plot_results.py
```

For plots alone, the root requirements suffice. The [plotter](plot_results.py) uses embedded AntMaze counts and [archived Push episodes](push/data/episode_rows.json). It overwrites `v2_coverage.pdf`, `v2_friction.pdf` and `v2_push.pdf` in `paper/figures/`.

Run the simulator checks, zero-weight comparison, full episode evaluation and geometry audit in order:

```bash
python workspace/07_placement_v2/push/b1_closeout.py --mode verify
python workspace/07_placement_v2/push/b1_closeout.py --mode zero
python workspace/07_placement_v2/push/b1_closeout.py --mode episodes
python workspace/07_placement_v2/push/b2_closeout.py
```

The scripts write to `workspace/07_placement_v2/push/rerun/`. Compare those files with [push/data/](push/data/). Repeating a mode replaces its rerun output. These commands evaluate deployment-time ranking. They do not train SAC.
