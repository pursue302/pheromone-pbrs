"""SARSA with candidate-specific action features. No trail access during evaluation."""
from collections import defaultdict
import json
import time

import mujoco
import numpy as np

from complex_io import DATA_DIR, DEADLINE
from complex_study import G, Memory, Task, features, make_field

class Student:
    """Learn to rank simulated candidates using waypoint and Ant features."""

    def __init__(self,task,prior):
        self.task=task
        self.prior=prior
        self.w=np.zeros(11)
        self.v=defaultdict(float)

    def candidates(self):
        task=self.task
        target=task.target(); start=task.obs["achieved_goal"]
        off=target-start
        direction=off/(np.linalg.norm(off)+1.e-9)
        perp=np.array([-direction[1],direction[0]])
        opts=task.rng.choice([-1.,1.],(12,2,8))
        raw=np.zeros(12);ends=[]
        for i,blocks in enumerate(opts):
            sim=task.sim
            sim.qpos[:]=task.ant.data.qpos
            sim.qvel[:]=task.ant.data.qvel
            sim.qacc_warmstart[:]=task.ant.data.qacc_warmstart
            mujoco.mj_forward(task.ant.model,sim)
            for block in blocks:
                sim.ctrl[:]=block
                mujoco.mj_step(task.ant.model,sim,nstep=5*task.ant.frame_skip)
                raw[i]-=np.linalg.norm(sim.qpos[:2]-target)
            ends.append(features(sim))
        st=np.array(ends)
        diff=st[:,:2]-start
        travel=diff@direction
        lateral=np.abs(diff@perp)
        vel=(st[:,2:4]@direction)*.5
        side=np.abs(st[:,2:4]@perp)*.5
        z=(st[:,4]-.5)*3
        up=st[:,5]
        # Include interactions between forward progress and stable posture.
        x=np.column_stack((travel,lateral,vel,side,z,up,z*travel,up*travel,up*vel,
                           np.maximum(.35-st[:,4],0)*5,np.maximum(.2-up,0)))
        x=np.clip(x,-3,3)
        x-=x.mean(axis=0)
        base=self.prior*(raw-raw.max())
        return opts[:,0],base,x,st

    def act(self,explore,training):
        opts,base,x,st=self.candidates()
        scores=base+x@self.w
        idx=int(explore.integers(12)) if training and explore.random()<.12 else int(np.argmax(scores))
        key=tuple(np.floor(self.task.obs["achieved_goal"]).astype(int))
        return key,opts[idx],base[idx],x[idx],st

def worker(cfg, output_dir):
    maze,arm,scale,seed,bank,n,_,budget=cfg
    out=output_dir/f"{maze}_{arm}_{scale}_{seed}.json"
    task=Task(maze)
    agent=Student(task,.09)
    demos=json.loads((DATA_DIR/f"{maze}_teacher.json").read_text())
    good=[np.array(r["states"]) for r in demos if r["ok"]]
    anchor,recent=Memory(),Memory()
    for path in good:anchor.add(path)
    quant=np.quantile(np.concatenate(good)[:,4:],.15,axis=0)
    grid=np.stack(np.meshgrid(np.linspace(-32,32,129),np.linspace(-32,32,129)),axis=-1)
    rows=[]
    def episode(tier,rs,training,cap):
        task.reset(tier,rs)
        rng=np.random.default_rng(rs+23)
        # Explicitly no potential table in evaluation.
        field=make_field(anchor,recent,quant,grid) if training and arm!="none" else None
        def phi():
            if field is None:return 0.
            return float(field(features(task.ant.data)[None,:],arm,task.obs["desired_goal"])[0])
        key,ctrl,base,x,_=agent.act(rng,training)
        before=phi();initial=before
        trace=np.zeros_like(agent.w);total=0.;discount=1.;path=[]
        while True:
            if time.time()>DEADLINE:raise TimeoutError()
            for j in range(min(5,cap-len(path))):
                path.append(features(task.ant.data))
                task.obs,r,t,u,_=task.env.step(ctrl)
                if t or u:break
            cut=len(path)>=cap
            disc=G**(j+1)
            after=0. if t or u else phi()
            F=scale*(disc*after-before)
            total+=discount*F;discount*=disc
            nxt=None if t or u else agent.act(rng,training)
            if training:
                bootstrap=0 if nxt is None else agent.v[nxt[0]]+nxt[2]+nxt[3]@agent.w
                err=G**j*r+F+disc*bootstrap-agent.v[key]-base-x@agent.w
                trace=.7*disc*trace+x
                agent.w+=.045*err*trace/(1.+trace@trace)
                agent.v[key]+=.12*err
            if t or u or cut:break
            key,ctrl,base,x,_=nxt;before=after
        assert abs(total-scale*(discount*after-initial))<1.e-9
        if training and r:recent.add(np.array(path))
        rows.append([training,tier,len(path),bool(r)])
        return len(path)
    ep=0;used=[0,0]
    while min(used)<budget:
        tier=ep%2
        if used[tier]<budget:used[tier]+=episode(tier,13100000+10000*seed+ep,True,budget-used[tier])
        ep+=1
    frozen=agent.w.copy()
    for tier in (0,1):
        for j in range(n):episode(tier,bank+10000*seed+tier*100+j,False,task.limit)
    assert np.array_equal(frozen,agent.w)
    far=[r for r in rows if not r[0] and r[1]==1]
    stats=[sum(r[3] for r in far),sum(G**(r[2]-1)*r[3] for r in far)]
    out.write_text(json.dumps(dict(config=cfg,rows=rows,weights=frozen.tolist(),stats=stats)))
    task.env.close();return stats
