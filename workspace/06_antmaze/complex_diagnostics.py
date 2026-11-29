"""Paired evaluation diagnostics, separated by prior teacher coverage and failure type."""
import argparse
from fnmatch import fnmatch
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
from complex_analysis import load
from complex_io import DATA_DIR, new_output, read_json, write_json

def layout(d):
    grid=np.array(d["grid"]); size=d["cell_size"]; cx=d["x_center"];cy=d["y_center"]
    def cell(xy):
        return int(np.floor((cy-xy[1])/size)),int(np.floor((xy[0]+cx)/size))
    goal=cell(d["traces"][0]["goal"]); parents={goal:goal}
    q=deque([goal])
    while q:
        node=q.popleft()
        for dr,dc in ((0,1),(1,0),(0,-1),(-1,0)):
            k=(node[0]+dr,node[1]+dc)
            if k not in parents and grid[k]!=1:
                parents[k]=node;q.append(k)
    return cell,parents

def diagnostics(output_dir):
    result={};novel=load("novel_start_confirm")
    paths = read_json(DATA_DIR / "paths.json")
    confirmation = read_json(DATA_DIR / "confirmation.json")
    for maze in ("Medium","Large"):
        ref = next(record for name, record in paths.items() if fnmatch(name, f"{maze}_none_*.json"))
        cell,parents=layout(ref)
        teachers=read_json(DATA_DIR / f"{maze}_teacher.json")
        cover=defaultdict(int)
        for e in teachers:
            if e["ok"]:
                for k in set(map(cell,e["states"])):cover[k]+=1
        def trusted(k):
            route=[k,parents[k],parents[parents[k]]]
            return min(cover[x] for x in route)>=2
        stats={}
        for arm in ("none","gate"):
            name, o = next((name, record) for name, record in paths.items() if fnmatch(name, f"{maze}_{arm}_*.json"))
            assert o["rows"] == confirmation[name]["rows"]
            def classify(tr):
                path=np.array(tr["trajectory"])
                return {"seed":tr["reset_seed"],"ok":tr["ok"],"steps":len(path),
                        "inverted_steps":int((path[:,5]<0).sum()),
                        "last_xy":path[-1,:2].tolist(),"min_goal_distance":float(np.linalg.norm(path[:,:2]-tr["goal"],axis=1).min())}
            stats[arm]=list(map(classify,o["traces"]))
        subs={}
        arms=novel[maze]
        if "none" in arms and "planning_gate" in arms:
            for seed in sorted(arms["none"].keys() & arms["planning_gate"].keys()):
                for arm in ("none","planning_gate"):
                    d=arms[arm][seed];rows=[r for r in d["rows"] if not r[0]]
                    for k,r in zip(d["evaluation_cells"],rows,strict=True):
                        key=("covered" if trusted(tuple(k)) else "uncovered")+"_"+arm
                        s=subs.setdefault(key,[0,0]);s[0]+=r[-1];s[1]+=1
        result[maze]={"teacher_real_steps":sum(e["steps"] for e in teachers),
                      "teacher_imagined_steps":360*sum((e["steps"]+4)//5 for e in teachers),
                      "per_cell_teacher_successful_episodes":{str(k):v for k,v in cover.items()},
                      "paired_unseen_start_outcomes_by_coverage":subs,"fixed_far_seed31":stats}
    write_json(output_dir / "diagnostics.json", result)
    for m,d in result.items():print(m,d["teacher_real_steps"],d["teacher_imagined_steps"],d["paired_unseen_start_outcomes_by_coverage"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New output directory")
    args = parser.parse_args()
    output_dir = new_output(args.out, "diagnostics")
    diagnostics(output_dir)
    print(output_dir)


if __name__ == "__main__":
    main()
