"""Paired attribution on the same medium/large planning controller, with SARSA."""
from collections import defaultdict
import json
import time

import numpy as np

from complex_io import DATA_DIR, DEADLINE
from complex_study import G, Memory, Task, features, make_field

def run(config, output_dir, *, task_factory=Task, field_factory=make_field, td_scale=.1, novel_starts=False):
    maze,mode,arm,w,seed,bank,n,_=config
    f=output_dir/f"{maze}_{mode}_{arm}_{w}_{seed}.json"
    task=task_factory(maze)
    records=json.loads((DATA_DIR/f"{maze}_teacher.json").read_text())
    successes=[np.array(r["states"]) for r in records if r["ok"]]
    anchor,online=Memory(),Memory()
    for path in successes:anchor.add(path)
    quant=np.quantile(np.concatenate(successes)[:,4:],.15,axis=0)
    grid=np.stack(np.meshgrid(np.linspace(-32,32,129),np.linspace(-32,32,129)),axis=-1)
    q=defaultdict(lambda:np.zeros(3))
    rows=[]
    def episode(tier,rs,training,cap):
        task.reset(tier,rs)
        eps_rng=np.random.default_rng(rs+19)
        field=field_factory(anchor,online,quant,grid) if arm!="none" else None
        use_td=mode in ("td","both") and arm!="none"
        use_plan=mode in ("planning","both") and arm!="none"
        def value():
            return float(field(features(task.ant.data)[None,:],arm,task.obs["desired_goal"])[0]) if use_td else 0.
        def state():
            return (tier,*np.floor(task.obs["achieved_goal"]).astype(int))
        def select(k):
            if training and eps_rng.random()<.15:return int(eps_rng.integers(3))
            return int(np.argmax(q[k])) if k in q else 0
        k=state();a=select(k);path=[]
        start_value=value();total=0.;discount=1.
        while True:
            if time.time()>DEADLINE: raise TimeoutError()
            torque=task.choose(task.target(),12,field,arm if use_plan else "none",w,a)
            before=value()
            for j in range(min(5,cap-len(path))):
                path.append(features(task.ant.data))
                task.obs,r,t,u,_=task.env.step(torque)
                if t or u:break
            g=G**(j+1)
            k2=state();a2=select(k2)
            # The macro-action discount uses the actual number of real steps.
            tail=0. if t or u else value()
            shaped=td_scale*(g*tail-before)
            total+=discount*shaped;discount*=g
            if training:
                target=G**j*r+shaped+(0 if t or u else g*q[k2][a2])
                q[k][a]+=.12*(target-q[k][a])
            if t or u or len(path)==cap:break
            k,a=k2,a2
        if training and r:online.add(np.array(path))
        error=abs(total-td_scale*(discount*tail-start_value));assert error<1.e-9
        rows.append([training,tier,len(path),bool(r)])
        return len(path)
    used=[0,0];ep=0
    while min(used)<1200:
        tier=ep%2
        if used[tier]<1200:
            used[tier]+=episode(tier,6900000+10000*seed+ep,True,1200-used[tier])
        ep+=1
    evaluation_cells=[]
    if novel_starts:
        # Select all long-route start cells before looking at any evaluation return.
        original=set(task.starts); cutoff=int(np.ceil(.6*max(task.depth.values())))
        keys=sorted(k for k,d in task.depth.items() if d>=cutoff and k not in original)
        for index,key in enumerate(keys):
            task.starts[1]=key
            for j in range(n):
                episode(1,bank+10000*seed+index*20+j,False,task.limit)
                evaluation_cells.append(key)
    else:
        for tier in (0,1):
            for j in range(n):
                episode(tier,bank+10000*seed+tier*100+j,False,task.limit)
                evaluation_cells.append(task.starts[tier])
    far=[r for r in rows if not r[0] and r[1]==1]
    stats=[sum(r[3] for r in far),sum(G**(r[2]-1)*r[3] for r in far)]
    f.write_text(json.dumps(dict(config=config,rows=rows,stats=stats,evaluation_cells=evaluation_cells)));task.env.close();return stats
