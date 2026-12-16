# 01 · Does Shaping Preserve the Goal?

The [diagnostic](goal_diagnostic.py) solves a 5 × 7 grid exactly by finite-horizon dynamic programming. The agent has 40 moves to reach a goal worth +1. A second cell offers a repeatable bonus. We compare paying that bonus on arrival with using the same feature in a discounted potential difference. The score is the original discounted return.

The shortest route takes ten moves and earns 0.9135 at a discount of 0.99. With a direct bonus of 0.01–0.1, the agent delays the goal and earns about 0.676. At 0.3 and above it abandons the goal. PBRS preserves the original optimum at all nine strengths when the terminal potential is zero. This checks objective preservation independently of training speed.

## Reproduce the diagnostic

Use Python 3.11 or 3.12 from the repository root. The [requirements](requirements.txt) include all shared packages.

```bash
python -m pip install -r workspace/01_goal_preservation/requirements.txt
python run.py diagnostic
```

The runner prints the outcomes, writes `runs/goal_diagnostic_<id>/goal_diagnostic.json` and checks it against the [reference results](goal_diagnostic.json). The largest recorded value-identity error was approximately 1.22 × 10⁻¹⁵.
