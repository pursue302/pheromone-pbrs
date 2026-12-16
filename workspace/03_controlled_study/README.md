# 03 · Controlled Study of Trajectory Memory

Can a state potential built from successful trajectories outperform raw pheromone scores? [True Online SARSA](study.py) first spends 25% of its budget on unshaped interaction. Return-Gate combines the frozen early memory with new last-visit returns. Shorter successful paths carry more weight. We also tested whether retaining early samples in a single dynamic memory explains the apparent gain.

The confirmation cohort used 80 MountainCar seeds and 30 per grid, starting at 31000. Each method received 60,000 interactions on MountainCar or 30,000 per grid. The entries below are mean final original returns. Higher is better.

| Method | U-detour | Four rooms | Slippery rooms | MountainCar |
| --- | ---: | ---: | ---: | ---: |
| SARSA | −16.93 | −15.80 | −22.86 | −240.13 |
| Raw static | −55.67 | −47.23 | −38.86 | −272.10 |
| Return-Gate | −17.00 | −15.67 | −20.32 | −202.74 |
| Full-history MC | −17.13 | −21.83 | −21.26 | −195.59 |

The gate improved on raw scores in the grids. The 20 primary comparisons did not establish an additional advantage of adaptive mixing. The full-history controls were supplementary. See [analysis.json](results/analysis.json) and [the evidence table](results/evidence_tables.csv).

## Directory guide

- [Results](results/) groups the aggregate statistics, audit, and learning curves by cohort. Start with [MountainCar](results/confirm_mc/learning_curves.png) or [grid navigation](results/confirm_grids/learning_curves.png).
- [The protocol](PROTOCOL.txt) and [selection record](SELECTION.json) document how the configuration was chosen. [References](references/) contains the papers and theory checks. [Provenance](provenance/) records the historical archive layout and hashes.
- [study_v1.py](study_v1.py) ran discovery. [study.py](study.py) ran confirmation. The [history](study_strong_controls.py) and [unbounded](study_unbounded_controls.py) variants implement the two supplementary comparisons.

## Reproduce the cohorts

Use Python 3.11 or 3.12 from the repository root. The [requirements](requirements.txt) include all shared dependencies.

```bash
python -m pip install -r workspace/03_controlled_study/requirements.txt
python run.py train discovery --out screen
python run.py train main-mc --out confirm-mc
python run.py train main-navigation --out confirm-grids
```

The eight discovery seeds selected the configuration before confirmation. The named [presets](../../configs/) already contain the selected settings. To repeat the additional history and update-size controls, run:

```bash
python run.py train history-mc --out history-mc
python run.py train history-navigation --out history-grids
python run.py train unbounded-mc --out unbounded-mc
python run.py train unbounded-navigation --out unbounded-grids
```

For a short check use `python run.py train main-navigation --seeds 1 --scenarios u_detour --out grid-check`. Each preset writes `runs/<name>/manifest.json` and per-seed JSON files under `runs/<name>/runs/`. Group the records by `scenario` and `method` and average `final.original_return` within each cohort. The archived joint analysis also uses [the source audit](../02_source_audit/) and requires the full offline evidence archive.
