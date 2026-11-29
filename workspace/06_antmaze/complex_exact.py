"""Terminal-correct finite-horizon PBRS with equal coefficients in SARSA and simulation."""
import json

import mujoco
import numpy as np

from complex_io import DATA_DIR
from complex_study import G, Task, features, make_field
from complex_sarsa import run


class ExactTask(Task):
    def __init__(self,maze):
        super().__init__(maze)
        demos=json.loads((DATA_DIR/f"{maze}_teacher.json").read_text())
        speeds=[4*self.depth[self.starts[r["tier"]]]/r["steps"] for r in demos if r["ok"]]
        self.speed=np.median(speeds)

    def choose(self,target,n,field,arm,weight,rank=0):
        opts=self.rng.choice([-1.,1.],(n,2,8))
        scores=np.zeros(n);discount=np.zeros(n);ends=[]
        goal=self.obs["desired_goal"]
        dest=tuple(self.map.cell_xy_to_rowcol(target))
        tail_dist=self.depth[dest]*4
        cap=min(10,self.limit-self.env._elapsed_steps)
        for i,blocks in enumerate(opts):
            sim=self.sim
            sim.qpos[:]=self.ant.data.qpos;sim.qvel[:]=self.ant.data.qvel
            sim.qacc_warmstart[:]=self.ant.data.qacc_warmstart
            mujoco.mj_forward(self.ant.model,sim)
            for j in range(cap):
                sim.ctrl[:]=blocks[j//5]
                mujoco.mj_step(self.ant.model,sim,nstep=self.ant.frame_skip)
                hit=np.linalg.norm(sim.qpos[:2]-goal)<=.45
                if hit:break
            actual_timeout=self.env._elapsed_steps+j+1>=self.limit
            discount[i]=0. if hit or actual_timeout else G**(j+1)
            remaining=np.linalg.norm(sim.qpos[:2]-target)+tail_dist
            scores[i]=G**j*hit+discount[i]*G**(remaining/self.speed)
            ends.append(features(sim))
        if arm!="none":
            scores+=weight*discount*field(np.array(ends),arm,goal)
        return opts[np.argsort(-scores,kind="stable")[rank],0]


def centered_field(*args):
    underlying=make_field(*args)
    def phi(states,arm,goal):
        return underlying(states,arm,goal)-1.
    return phi


def job(config, output_dir):
    return run(config, output_dir, task_factory=ExactTask, field_factory=centered_field, td_scale=config[3])
