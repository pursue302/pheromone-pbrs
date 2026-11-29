"""Calculate paired seed-level contrasts, preserve per-start and raw-return evidence."""
import argparse
import itertools
from pathlib import Path
from collections import defaultdict
import numpy as np

from complex_io import DATA_DIR, new_output, read_json, write_json

STAGES = {
    "confirmation": (12, "Fixed-start candidate planning"),
    "sarsa_confirm": (8, "SARSA shaping placement"),
    "learner_confirm": (8, "Training reward only, with the field disabled at evaluation"),
    "learner_replicate": (12, "Training-only replication with fresh seeds"),
    "novel_start_confirm": (8, "Held-out long-route starting cells"),
    "novel_coverage": (4, "Coverage-gated deployment on held-out starts"),
    "exact_confirm": (8, "Terminal-aware PBRS in simulation and SARSA"),
    "transfer_confirm": (6, "Local pheromone transfer from Medium demonstrations"),
    "option_confirm": (6, "Planning with a learned option model"),
    "compute_6": (6, "Planning with six candidates"),
    "compute_24": (6, "Planning with 24 candidates"),
}
NAMES = {
    "none": "Unshaped",
    "gate": "Adaptive",
    "both_gate": "Adaptive (training and planning)",
    "td_gate": "Adaptive (training reward only)",
    "planning_gate": "Adaptive (planning only)",
    "static": "Static",
    "dynamic": "Dynamic",
    "distance": "Distance",
    "posture": "Posture only",
    "distance_pose": "Distance and posture",
    "fixed50": "Fixed 50/50 mix",
    "terminal_local": "Dynamic segments with successful episodes only",
    "segment_nopose": "Dynamic segments without posture",
}
G=.99


def decode(d):
    c=d["config"]
    if len(c)>=8 and isinstance(c[3],int) and isinstance(c[2],(float,int)):
        # Learner: maze,arm,scale,seed,bank,n,stage,budget.
        maze,arm,_,seed,bank,n,stage=c[:7]
    elif len(c)==8:
        maze,mode,arm,_,seed,bank,n,stage=c
        arm="none" if arm=="none" else mode+"_"+arm
    else:
        maze,arm,_,seed,bank,n,stage=c
    return maze,arm,seed,bank,stage


def load(stage):
    result=defaultdict(lambda:defaultdict(dict))
    for d in read_json(DATA_DIR / f"{stage}.json").values():
        maze, arm, seed, _, _ = decode(d)
        assert seed not in result[maze][arm]
        result[maze][arm][seed] = d
    return result


def metric(rows,tier):
    rs=[r for r in rows if not r[0] and (tier is None or r[1]==tier)]
    return len(rs),sum(r[3] for r in rs),sum(G**(r[2]-1)*r[3] for r in rs)


def compare(arms,key,ref="none"):
    if ref not in arms:return None
    seeds=sorted(arms[key].keys()&arms[ref].keys())
    if not seeds:return None
    d_success=[];d_return=[];total=total_base=middle=middle_base=n=nmid=0
    far_return=far_return_base=mid_return=mid_return_base=0.
    matched_steps=matched_steps_base=0
    for seed in seeds:
        a,b=arms[key][seed],arms[ref][seed]
        assert decode(a)[3]==decode(b)[3]
        for i in (0,1):
            x,y=metric(a["rows"],i),metric(b["rows"],i)
            assert x[0]==y[0]
            if i:
                n+=x[0];total+=x[1];total_base+=y[1];far_return+=x[2];far_return_base+=y[2]
                d_success.append((x[1]-y[1])/x[0]);d_return.append((x[2]-y[2])/x[0])
            else:
                nmid+=x[0];middle+=x[1];middle_base+=y[1];mid_return+=x[2];mid_return_base+=y[2]
        matched_steps+=sum(r[2] for r in a["rows"] if r[0]);matched_steps_base+=sum(r[2] for r in b["rows"] if r[0])
    delta=np.array(d_success)
    sign=np.array(list(itertools.product((-1,1),repeat=len(seeds))))
    rng=np.random.default_rng(49203)
    ci=np.quantile(rng.choice(delta,(10000,len(seeds)),replace=True).mean(axis=1),[.025,.975])
    dr=np.array(d_return)
    rci=np.quantile(rng.choice(dr,(10000,len(seeds)),replace=True).mean(axis=1),[.025,.975])
    return dict(delta_original_return=float(dr.mean()),ci_original_return=rci.tolist(),
                p_original_return=float(np.mean(np.abs(sign@dr)>=abs(dr.sum())-1.e-12)),
                seeds=seeds,far=int(total),raw_far=int(total_base),n=n,middle=int(middle),raw_middle=int(middle_base),
                nmid=nmid,delta_pp=round(100*delta.mean(),3),ci_pp=(ci*100).tolist(),
                p=float(np.mean(np.abs(sign@delta)>=abs(delta.sum())-1.e-12)),
                seed_wtl=[int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum())],
                far_original_return=far_return/n,raw_far_original_return=far_return_base/n,
                mean_original_return=(far_return+mid_return)/(n+nmid),
                raw_mean_original_return=(far_return_base+mid_return_base)/(n+nmid),
                training_steps=int(matched_steps),raw_training_steps=int(matched_steps_base))



def summarize(output_dir):
    summary = {}
    lines = [
        "# AntMaze paired results",
        "",
        "Success uses the environment's goal condition. The original discounted return "
        "is 0.99 raised to the number of steps before the goal reward and is zero on failure.",
        "",
        "Each row provides a same-seed comparison with the unshaped controller on matched "
        "evaluation resets. The target seed count is shown alongside the number of complete "
        "pairs. Confidence intervals resample training seeds. The two-sided p-values in "
        "the JSON use an exact sign-flip test and are unadjusted.",
        "",
    ]
    for stage, (target_seeds, title) in STAGES.items():
        summary[stage] = {}
        for maze, arms in sorted(load(stage).items()):
            lines.extend([
                f"## {maze} — {title}",
                "",
                "| Method | Paired seeds | Middle successes | Far successes | Unshaped far successes | "
                "Far gain (pp) | Original far return | Unshaped original far return | Seed wins/ties/losses |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            comparisons = {}
            summary[stage][maze] = comparisons
            for arm in sorted(arms):
                result = compare(arms, arm)
                if result is None:
                    continue
                comparisons[arm] = result
                middle = f"{result['middle']}/{result['nmid']}" if result["nmid"] else "—"
                wins_ties_losses = "/".join(map(str, result["seed_wtl"]))
                lines.append(
                    f"| {NAMES.get(arm, arm)} | {len(result['seeds'])}/{target_seeds} | {middle} | "
                    f"{result['far']}/{result['n']} | {result['raw_far']}/{result['n']} | "
                    f"{result['delta_pp']:+.1f} | {result['far_original_return']:.5f} | "
                    f"{result['raw_far_original_return']:.5f} | {wins_ties_losses} |"
                )
            lines.append("")
            gate = next((arm for arm in ("gate", "both_gate", "planning_gate") if arm in arms), None)
            static = next((arm for arm in ("static", "both_static", "planning_static") if arm in arms), None)
            if gate and static:
                result = compare(arms, gate, static)
                if result:
                    comparisons["gate_vs_static"] = result
                    lines.extend([
                        f"Adaptive versus static on matched far resets was {result['far']}/{result['n']} "
                        f"versus {result['raw_far']}/{result['n']} "
                        f"({result['delta_pp']:+.1f} percentage points, p = {result['p']:.4f}).",
                        "",
                    ])
            if gate:
                for reference in (
                    "fixed50", "posture", "distance", "distance_pose", "planning_distance_pose",
                    "both_distance", "dynamic", "geodesic", "full",
                ):
                    if reference in arms:
                        result = compare(arms, gate, reference)
                        if result:
                            comparisons[f"{gate}_vs_{reference}"] = result
    write_json(output_dir / "paired_summary.json", summary)
    (output_dir / "results_tables.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New output directory")
    args = parser.parse_args()
    output_dir = new_output(args.out, "analysis")
    summarize(output_dir)
    print(output_dir)


if __name__ == "__main__":
    main()
