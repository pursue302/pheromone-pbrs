# 04 · Independent Navigation Validation

We fixed ten configurations before evaluating 20 new paired seeds (40000–40019) in each of three grids. The [engine](experiments/engine.py) gives every method 30,000 interactions, including a shared warm-up. The full [validation preset](../../configs/validation.json) produces 600 runs and 18 million interactions.

| Mean original return | U-detour | Four rooms | Slippery rooms |
| --- | ---: | ---: | ---: |
| Raw static | −46.45 | −71.60 | −27.27 |
| Raw dynamic | −63.85 | −80.75 | −44.07 |
| Return-Gate | −17.10 | −15.80 | −27.45 |
| Unshaped SARSA | −17.00 | −15.90 | −22.49 |

Higher returns indicate shorter routes or fewer timeouts. The four deterministic comparisons against raw scores survived Holm correction. Neither slippery-room comparison did. Simple state-only controls also performed well. These seeds test repeatability on the same layouts.

## Reproduce the validation

Use Python 3.11 or 3.12 from the repository root. Install the [requirements](requirements.txt), then check the numerical pipeline and run the full study.

```bash
python -m pip install -r workspace/04_navigation_validation/requirements.txt
python run.py smoke
python run.py train validation --out validation
python run.py analyze fresh --input runs/validation --out validation-summary
```

The smoke check uses six methods and 1,000 steps each. Only the full run uses the reported budget. The [analysis](../../tools/recompute_fresh.py) verifies shared warm-up hashes and shaping identities, then computes paired intervals and adjusted tests. Compare `analysis_results/validation-summary/validation_summary.json` with the [saved summary](validation_summary.json).

See [plot_navigation.py](plot_navigation.py) for the grid layouts and validation plots. The [paper guide](../../paper/README.md) explains how to regenerate the published figures.
