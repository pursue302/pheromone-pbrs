"""Option-level model-based PBRS. Same demonstration transition model for every method.

For a fixed episode potential, H shaped Bellman backups with terminal bootstrap B
have the same action ordering as raw backups initialized at B+Phi (telescoping).
The simulator for local locomotion only knows the chosen neighboring waypoint.
"""
import json
import time

import numpy as np

from complex_io import DATA_DIR, DEADLINE
from complex_study import G
from complex_transfer import TransferTask

MOVES=((-1,0),(0,1),(1,0),(0,-1),(0,0))


class Model:
    def __init__(self,task):
        self.task=task
        keys=list(task.depth)
        self.keys=keys;self.idx={k:i for i,k in enumerate(keys)}
        self.nodes=len(keys)
        self.ends=np.zeros((self.nodes,5, self.nodes))
        self.reward=np.zeros((self.nodes,5))
        self.count=np.zeros_like(self.reward)
        self.legal=np.zeros_like(self.reward,dtype=bool)
        self.destination={}
        for key,i in self.idx.items():
            for a,(di,dj) in enumerate(MOVES):
                k=(key[0]+di,key[1]+dj)
                if k not in self.idx or (a==4 and key!=task.goal):continue
                self.legal[i,a]=True;self.destination[i,a]=k
                self.count[i,a]=1.
                if a==4:
                    self.reward[i,a]=.7*G**12
                    self.ends[i,a,i]+=.3*G**20
                else:
                    self.ends[i,a,self.idx[k]]+=.8*G**32
                    self.ends[i,a,i]+=.2*G**44
        self.euclid=np.array([np.linalg.norm(np.subtract(k,task.goal)) for k in keys])
        self.depth=np.array([task.depth[k] for k in keys])

    def locate(self,xy):
        k=tuple(self.task.map.cell_xy_to_rowcol(xy))
        if k not in self.idx:k=self.keys[np.argmin(np.linalg.norm(self.task.points-xy,axis=1))]
        return self.idx[k]

    def add(self,i,a,j,dt,ok):
        self.count[i,a]+=1.
        if ok:self.reward[i,a]+=G**(dt-1)
        else:self.ends[i,a,j]+=G**dt

    def seed(self,records):
        for row in records:
            if not row["ok"]:continue
            path=[self.locate(x[:2]) for x in row["states"]]
            first=0
            for t,j in enumerate(path[1:],1):
                i=path[first]
                if i==j:continue
                delta=tuple(np.subtract(self.keys[j],self.keys[i]))
                if delta in MOVES:self.add(i,MOVES.index(delta),j,t-first,False)
                first=t
            i=path[-1]
            if self.keys[i]==self.task.goal:self.add(i,4,i,len(path)-first,True)

    def plan(self,phi,horizon):
        count=np.maximum(1,self.count)
        rates=self.reward/count
        rows=self.ends/count[:,:,None]
        value=.20*np.exp(-.24*self.euclid)+phi
        for _ in range(horizon):
            q=rates+np.einsum("sak,k->sa",rows,value)
            q[~self.legal]=-np.inf
            value=q.max(axis=1)
        return q


class Pheromone:
    def __init__(self,n):
        self.total=np.zeros(n);self.mass=np.zeros(n);self.n=np.zeros(n)

    def deposit(self,path):
        self.total*=.99;self.mass*=.99
        for k,t in {k:t for t,k in enumerate(path)}.items():
            w=1/len(path)
            self.total[k]+=w*np.exp(-(len(path)-1-t)/130)
            self.mass[k]+=w;self.n[k]+=1.

    def value(self):
        return np.divide(self.total,self.mass,out=np.zeros_like(self.mass),where=self.mass>0)


def run(cfg, output_dir):
    maze,arm,scale,seed,bank,n,_=cfg
    dst=output_dir/f"{maze}_{arm}_{scale}_{seed}.json"
    task=TransferTask(maze);model=Model(task)
    records=json.loads((DATA_DIR/f"{maze}_teacher.json").read_text())
    model.seed(records)
    anchor=Pheromone(model.nodes);online=Pheromone(model.nodes)
    for r in records:
        if r["ok"]:anchor.deposit([model.locate(s[:2]) for s in r["states"]])
    anchor_values=anchor.value()
    # Predetermined graph kernel; never diffuse across a wall.
    graph_dist=np.full((model.nodes,model.nodes),1.e3)
    np.fill_diagonal(graph_dist,0.)
    for (i,a),k in model.destination.items():
        if a!=4:graph_dist[i,model.idx[k]]=1
    for j in range(model.nodes):
        graph_dist=np.minimum(graph_dist,graph_dist[:,j,None]+graph_dist[None,j,:])
    discount=np.exp(-.25*graph_dist)
    rows=[]
    def episode(tier,rs,train,cap):
        task.reset(tier,rs);rng=np.random.default_rng(rs+17);path=[]
        a=anchor_values;d=online.value()
        b=.5*online.n/(online.n+5)
        phi=(1-b)*a+b*d
        if arm=="static":phi=a
        if arm=="dynamic":phi=d
        if arm=="diffuse":phi=np.max(discount*phi[None,:],axis=1)
        if arm=="distance":phi=np.exp(-.25*model.euclid)
        if arm=="geodesic":phi=np.exp(-.25*model.depth)
        if arm in ("none","full"):phi=np.zeros_like(a)
        horizon=(int(model.depth.max())+4 if arm=="full" else 3)
        q=model.plan(scale*phi,horizon)
        while True:
            if time.time()>DEADLINE:raise TimeoutError()
            key=model.locate(task.obs["achieved_goal"])
            scores=q[key]
            actions=np.flatnonzero(model.legal[key])
            best=actions[scores[actions]>=np.max(scores[actions])-1.e-12]
            action=int(rng.choice(actions if train and rng.random()<.12 else best))
            dest=model.destination[key,action]
            target=task.obs["desired_goal"] if dest==task.goal else task.centers[dest]
            idx=len(path)
            while len(path)-idx<60 and len(path)<cap:
                torque=task.choose(target,12,None,"none",0.)
                for _ in range(min(5,cap-len(path))):
                    path.append(model.locate(task.obs["achieved_goal"]))
                    task.obs,r,t,u,_=task.env.step(torque)
                    if t or u:break
                if t or u or model.locate(task.obs["achieved_goal"])!=key:break
            nextkey=model.locate(task.obs["achieved_goal"])
            # A budget cut is not an option completion observation.
            if train and (len(path)<cap or t or u):
                model.add(key,action,nextkey,len(path)-idx,bool(r))
                q=model.plan(scale*phi,horizon)
            if t or u or len(path)>=cap:break
        if train and r:online.deposit(path)
        rows.append([train,tier,len(path),bool(r)])
        return len(path)
    used=[0,0];ep=0
    while min(used)<1500:
        tier=ep%2
        if used[tier]<1500:used[tier]+=episode(tier,31200000+10000*seed+ep,True,1500-used[tier])
        ep+=1
    for tier in (0,1):
        for j in range(n):episode(tier,bank+10000*seed+tier*100+j,False,task.limit)
    far=[r for r in rows if not r[0] and r[1]==1]
    stats=[sum(r[3] for r in far),sum(G**(r[2]-1)*r[3] for r in far)]
    dst.write_text(json.dumps(dict(config=cfg,rows=rows,stats=stats)))
    task.env.close();return stats
