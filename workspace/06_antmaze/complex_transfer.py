"""Transfer local successful-transition pheromone from Medium to unseen layouts."""
from collections import deque
import json
import time

import gymnasium as gym
import mujoco
import numpy as np

from complex_io import DATA_DIR, DEADLINE
from complex_study import G, Task


def generated_layout(seed,rows,cols):
    rng=np.random.default_rng(seed)
    g=np.ones((2*rows+1,2*cols+1),dtype=int)
    visited={(0,0)};stack=[(0,0)];g[1,1]=0
    while stack:
        i,j=stack[-1]
        options=[(x,y) for x,y in ((i+1,j),(i-1,j),(i,j+1),(i,j-1))
                 if 0<=x<rows and 0<=y<cols and (x,y) not in visited]
        if not options:stack.pop();continue
        x,y=options[int(rng.integers(len(options)))]
        g[i+x+1,j+y+1]=0;g[2*x+1,2*y+1]=0
        visited.add((x,y));stack.append((x,y))
    closed=[(i,j) for i in range(1,len(g)-1) for j in range(1,len(g[0])-1)
            if g[i,j] and i%2!=j%2]
    rng.shuffle(closed)
    for k in closed[:2]:g[k]=0
    return g.tolist()


def distances(grid,goal):
    nxt={};depth={goal:0};q=deque([goal])
    while q:
        i,j=q.popleft()
        for k in ((i+1,j),(i-1,j),(i,j+1),(i,j-1)):
            if grid[k[0]][k[1]]!=1 and k not in depth:
                depth[k]=depth[(i,j)]+1;nxt[k]=(i,j);q.append(k)
    return depth,nxt


class TransferTask(Task):
    def __init__(self,maze):
        if maze in ("Medium","Large"):
            super().__init__(maze)
        else:
            params={"GeneratedA":(29113,4,5),"GeneratedB":(84319,5,5)}[maze]
            grid=generated_layout(*params)
            keys=[(i,j) for i,row in enumerate(grid) for j,c in enumerate(row) if c==0]
            _,self.goal,far=max((d,k,z) for k in keys for z,d in distances(grid,k)[0].items())
            self.depth,self.next=distances(grid,self.goal)
            self.starts=[min(keys,key=lambda k:(abs(2*self.depth[k]-self.depth[far]),k)),far]
            self.limit=min(1400,max(700,48*self.depth[far]))
            self.env=gym.make("AntMaze_Medium-v5",maze_map=grid,continuing_task=False,
                        max_episode_steps=self.limit,include_cfrc_ext_in_observation=False)
            self.env.unwrapped.position_noise_range=.1
            self.map=self.env.unwrapped.maze;self.ant=self.env.unwrapped.ant_env
            self.sim=mujoco.MjData(self.ant.model)
            self.centers={k:self.map.cell_rowcol_to_xy(k) for k in self.depth}
        self.keys=list(self.depth)
        self.points=np.array([self.centers[k] for k in self.keys])
        self.center_grid=np.empty((len(self.map.maze_map),len(self.map.maze_map[0]),2))
        self.depth_grid=np.empty(self.center_grid.shape[:2],int)
        self.goal_mask=np.zeros(self.depth_grid.shape,bool)
        for row,col in np.ndindex(self.depth_grid.shape):
            k=(row,col)
            if k not in self.depth:
                xy=self.map.cell_rowcol_to_xy(k)
                k=self.keys[np.argmin(np.linalg.norm(self.points-xy,axis=1))]
            nxt=self.next.get(k,self.goal)
            self.center_grid[row,col]=self.centers[nxt]
            self.depth_grid[row,col]=self.depth[k]
            self.goal_mask[row,col]=nxt==self.goal

    def local(self,states,goal):
        m=self.map; x,y=states[:,:2].T
        i=np.clip(np.floor((m.y_map_center-y)/m.maze_size_scaling).astype(int),0,len(self.depth_grid)-1)
        j=np.clip(np.floor((x+m.x_map_center)/m.maze_size_scaling).astype(int),0,self.depth_grid.shape[1]-1)
        targets=self.center_grid[i,j].copy()
        targets[self.goal_mask[i,j]]=goal
        delta=targets-states[:,:2]
        dist=np.linalg.norm(delta,axis=1)
        velocity=(delta*states[:,2:4]).sum(axis=1)/np.maximum(.05,dist)
        projected=np.linalg.norm(delta-.25*np.clip(states[:,2:4],-3,3),axis=1)
        return np.column_stack([projected,velocity]),self.depth_grid[i,j]


class SegmentTrails:
    """Accumulate progress in waypoint-relative features across layouts."""

    def __init__(self):
        self.raw={}
        self.segments=0

    def add(self,values):
        if not len(values):return
        self.segments+=1
        for row in self.raw.values():row[:2]*=.995
        for k,t in {tuple(v):t for t,v in enumerate(np.floor(values*2).astype(int))}.items():
            w=1/len(values)
            self.raw.setdefault(k,np.zeros(3))[:]+=[w*np.exp(-(len(values)-1-t)/45),w,1]

    def extract(self,task,path,success,goal):
        x,depth=task.local(path,goal)
        first=0;best=depth[0]
        # The first entry into a closer route cell closes the preceding segment.
        for t,d in enumerate(depth):
            if d<best:
                self.add(x[first:t]);first=t;best=d
        if success:self.add(x[first:])

    def table(self):
        xx,yy=np.meshgrid(np.arange(57)/4,np.arange(49)/4-6)
        a=np.zeros_like(xx);b=a.copy();n=a.copy()
        for (x,y),(val,count,num) in self.raw.items():
            k=np.exp(-((xx-(x+.5)/2)**2+(yy-(y+.5)/2)**2)/(2*.65**2))
            a+=k*val;b+=k*count;n+=k*num
        return a/np.maximum(b,1.e-12),n


def field_for(task,anchor,online,quant):
    a,_=anchor.table();d,n=online.table()
    beta=.5*n/(8+n)
    tables={"static":a,"dynamic":d,"gate":(1-beta)*a+beta*d}
    def value(states,arm,goal):
        loc,_=task.local(states,goal)
        penalty=np.maximum(quant-states[:,4:],0)
        posture=np.exp(-np.sum(penalty**2/[.02,.16],axis=1))
        if arm=="posture":return posture
        if arm=="distance_pose":return posture*np.exp(-loc[:,0]/4)
        x=np.clip(4*loc[:,0],0,55.999);y=np.clip(4*(loc[:,1]+6),0,47.999)
        i,j=x.astype(int),y.astype(int);u,v=x-i,y-j
        t=tables[arm]
        return posture*((1-u)*(1-v)*t[j,i]+u*(1-v)*t[j,i+1]+(1-u)*v*t[j+1,i]+u*v*t[j+1,i+1])
    return value


def source_memory():
    task=TransferTask("Medium")
    demos=json.loads((DATA_DIR/"Medium_teacher.json").read_text())
    memory=SegmentTrails();poses=[]
    index=[0,0]
    # Only the three middle-start source demonstrations; no full far demonstration.
    for row in demos:
        tier=row["tier"];rs=710000+100*tier+index[tier];index[tier]+=1
        if tier==1 or not row["ok"]:continue
        task.reset(tier,rs);p=np.array(row["states"]);poses.extend(p[:,4:])
        memory.extract(task,p,True,task.obs["desired_goal"])
    task.env.close()
    return memory,np.quantile(poses,.15,axis=0)


def job(config, output_dir):
    maze,arm,w,seed,bank,n,_=config
    dst=output_dir/f"{maze}_{arm}_{w}_{seed}.json"
    task=TransferTask(maze)
    anchor,quant=source_memory();online=SegmentTrails();rows=[]
    # The segment ablations use the dynamic field with one component changed.
    field_arm = "dynamic" if arm in ("terminal_local", "segment_nopose") else arm
    if arm == "segment_nopose":
        quant = np.full(2, -np.inf)
    for tier in (0,1):
        used=0;ep=0
        while used<1000:
            phi=field_for(task,anchor,online,quant) if arm!="none" else None
            states,ok=task.roll(tier,25200000+seed*10000+tier*100+ep,12,phi,field_arm,w,1000-used)
            if ok or arm != "terminal_local":
                online.extract(task,states,ok,task.obs["desired_goal"])
            used+=len(states);ep+=1;rows.append([True,tier,len(states),ok])
    phi=field_for(task,anchor,online,quant) if arm!="none" else None
    for tier in (0,1):
        for j in range(n):
            p,ok=task.roll(tier,bank+10000*seed+100*tier+j,12,phi,field_arm,w)
            rows.append([False,tier,len(p),ok])
    far=[x for x in rows if not x[0] and x[1]==1]
    stats=[sum(x[3] for x in far),sum(G**(x[2]-1)*x[3] for x in far)]
    dst.write_text(json.dumps(dict(config=config,source_segments=anchor.segments,online_segments=online.segments,
          starts=task.starts,depths=[task.depth[k] for k in task.starts],limit=task.limit,rows=rows,stats=stats)))
    task.env.close();return stats
