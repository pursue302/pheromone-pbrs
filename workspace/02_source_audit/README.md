# 02 · MountainCar Source Audit

The released True Online SARSA learner retained eligibility traces between episodes. We [replayed the original learning loop](run_replication.py), then [cleared only the traces](direct_reset.py) before each episode. This isolates the effect of the reset from the effects of changing the reward or update equation.

Across 100 paired seeds (20000–20099), each trained for 200 episodes, final success rose from **13.8% to 99.8%**. Mean original return rose from −885.86 to −136.91. Of the 100 seeds, 99 improved. A repaired static-shaping learner reached 99.9%, so the large recovery is attributable to the implementation repair.

## Directory guide

- [Results](results/) contains the [source statistics](results/summary.json), learning curves, run manifests and [reset equivalence check](results/direct_reset_equivalence.json).
- [Provenance](provenance/) records the source versions, original archive inventory and patches for the frozen and equation 38 controls. The upstream [reference implementation](upstream_author/) and [historical Gym sources](upstream/) retain their licenses.
- [Comparison agents](comparison_agents/) and [earlier experiments](feedback/) supply the reference classes and compatibility code used in the audit.

## Reproduce the comparison

Use Python 3.11 or 3.12 from the repository root. The [requirements](requirements.txt) include the shared packages and the numerical dependencies for the bundled historical environment and reference policies.

```bash
python -m pip install -r workspace/02_source_audit/requirements.txt
python run.py train author-replication --out source
python run.py analyze source --input runs/source --out source-summary
python run.py train trace-reset --out reset
python run.py train repair --out repair
```

The first preset runs four teachers and 920 student runs across the original conditions. For a small execution check, use `python run.py train author-replication --quick --out source-quick` separately. The full analysis writes `analysis_results/source-summary/summary.json`. The reset and repair presets save per-seed records in `runs/reset/runs/` and `runs/repair/runs/`. Average the reset records' `final.success_rate` and `final.original_return` over the matched seeds.

See the [source summary](results/summary.json), [protocol](PROTOCOL.txt) and [combined repair comparisons](../03_controlled_study/results/analysis.json). The static prior uses a separately trained teacher. Its collection cost is additional to the student budget.
