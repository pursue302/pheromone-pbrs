"""Check whether limiting spatial shaping to demonstration-supported routes helps new starts."""
import numpy as np

from complex_io import DATA_DIR, read_json
from complex_study import Task, make_field
from complex_sarsa import run as run_sarsa


def run(cfg, output_dir):
    # Every reset receives identical geometry. Coverage is constructed only from training trajectories.
    maze,_,arm,_,_,_,_,_=cfg
    if arm in ("none","gate","posture","distance_pose"):
        return run_sarsa(cfg, output_dir, novel_starts=True)
    task=Task(maze)
    goal=task.goal
    centers=np.array([task.centers[k] for k in task.depth])
    keys=list(task.depth)
    size=task.map.maze_size_scaling
    cx=task.map.x_map_center;cy=task.map.y_map_center
    lookup={k:i for i,k in enumerate(keys)}
    def locate(xy):
        rc=np.column_stack((np.floor((cy-xy[:,1])/size),np.floor((xy[:,0]+cx)/size))).astype(int)
        return np.array([lookup[tuple(k)] if tuple(k) in lookup else int(np.argmin(((centers-pos)**2).sum(1))) for k,pos in zip(rc,xy)])
    teacher=read_json(DATA_DIR / f"{maze}_teacher.json")
    support=np.zeros(len(keys))
    for ep in teacher:
        if ep["ok"]:support[np.unique(locate(np.array(ep["states"])[:,:2]))]+=1
    # A start is trusted only when the next three route cells were each visited
    # by at least two distinct successful teacher episodes. Freeze the switch at reset.
    trusted={}
    for cell in keys:
        route=[cell]
        for _ in range(2):route.append(task.next.get(route[-1],goal))
        trusted[cell]=min(support[lookup[k]] for k in route)>=2
    task.env.close()
    class CoverageTask(Task):
        def reset(self,tier,reset_seed):
            super().reset(tier,reset_seed)
            self.use_spatial=trusted[self.starts[tier]]
        def choose(self,target,n,field,arm,weight,rank=0):
            if arm=="coverage":
                arm="gate" if self.use_spatial else "none"
            if arm=="coverage_pose":
                arm="gate" if self.use_spatial else "posture"
            return super().choose(target,n,field,arm,weight,rank)
    return run_sarsa(cfg, output_dir, task_factory=CoverageTask, field_factory=make_field, novel_starts=True)
