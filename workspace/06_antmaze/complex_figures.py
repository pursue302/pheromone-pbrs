"""Plot unshaped evaluation outcomes and all prespecified trajectories for seed 31."""
import argparse
from fnmatch import fnmatch
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from complex_analysis import load, metric
from complex_io import DATA_DIR, new_output, read_json

COLORS={"none":"#5d6575","distance":"#a77538","static":"#416b9c","dynamic":"#8f689d","gate":"#16806e","posture":"#948574","distance_pose":"#527c43"}
LABELS={"none":"Unshaped","distance":"Distance","static":"Static","dynamic":"Dynamic","gate":"Adaptive","posture":"Posture","distance_pose":"Distance + posture"}

def outcomes(output_dir):
    data=load("confirmation")
    fig,axs=plt.subplots(2,2,figsize=(10,6.4),layout="constrained")
    for col,maze in enumerate(("Medium","Large")):
        arms=data[maze]
        for row,ax in enumerate(axs[:,col]):
            for idx,arm in enumerate(COLORS):
                seeds=sorted(arms.get(arm,{}).keys() & arms.get("none",{}).keys())
                if not seeds:continue
                vals=[]
                for seed in seeds:
                    n,s,r=metric(arms[arm][seed]["rows"],1)
                    vals.append(s/n if row==0 else r/n)
                x=idx+np.linspace(-.19,.19,len(vals))
                ax.scatter(x,vals,c=COLORS[arm],s=11,alpha=.5)
                ax.plot([idx-.24,idx+.24],[np.mean(vals)]*2,c=COLORS[arm],lw=3)
            ax.set_xticks(range(len(COLORS)),[LABELS[a] for a in COLORS],rotation=32,ha="right",fontsize=8)
            if row==0:ax.set_title(maze+" | far start");ax.set_ylim(-.06,1.06)
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",alpha=.2)
    axs[0,0].set_ylabel("Goal success fraction")
    axs[1,0].set_ylabel("Original discounted return")
    fig.suptitle("Each dot is one training seed; bars show means",fontsize=13)
    fig.savefig(output_dir/"far_outcomes.png",dpi=160);plt.close(fig)

def paths(output_dir):
    fig,axs=plt.subplots(2,2,figsize=(9,7.8),layout="constrained",squeeze=False)
    records = read_json(DATA_DIR / "paths.json")
    for row,maze in enumerate(("Medium","Large")):
        for col,arm in enumerate(("none","gate")):
            obj = next((record for name, record in records.items() if fnmatch(name, f"{maze}_{arm}_*.json")), None)
            ax=axs[row,col]
            if obj is None:
                ax.set_visible(False)
                continue
            grid=np.array(obj["grid"])
            dx=obj["cell_size"];cx=obj["x_center"];cy=obj["y_center"]
            ax.imshow(grid,extent=(-cx,grid.shape[1]*dx-cx,cy-grid.shape[0]*dx,cy),cmap=ListedColormap(["#fafafa","#363d4a"]),interpolation="nearest")
            ok=0
            for item in obj["traces"]:
                p=np.array(item["trajectory"]);ok+=item["ok"]
                ax.plot(p[:,0],p[:,1],c="#178472" if item["ok"] else "#ce674c",alpha=.66,lw=1)
                ax.scatter(*p[0,:2],s=8,c="#36598b")
                ax.scatter(*item["goal"],s=22,c="#dea327",marker="*")
            ax.set_title(f"{maze} | {LABELS[arm]} | {ok}/{len(obj['traces'])}")
            ax.set_aspect("equal");ax.set_axis_off()
    fig.suptitle("Seed 31 | all eight paired far-start resets\nGreen reaches the goal; orange times out",fontsize=13)
    fig.savefig(output_dir/"paired_paths.png",dpi=160);plt.close(fig)


def local_outcomes(output_dir):
    data=load("transfer_confirm")
    fig,axes=plt.subplots(1,4,figsize=(12,4.1),layout="constrained",sharey=True)
    for ax,m in zip(axes,("Medium","Large","GeneratedA","GeneratedB")):
        arms=data[m]
        for idx,arm in enumerate(("none","static","dynamic","gate","posture")):
            seeds=sorted(arms.get(arm,{}).keys() & arms.get("none",{}).keys())
            if not seeds:continue
            vals=[]
            for seed in seeds:
                n,hits,_=metric(arms[arm][seed]["rows"],1);vals.append(hits/n)
            ax.scatter(idx+np.linspace(-.19,.19,len(seeds)),vals,s=13,c=COLORS[arm],alpha=.55)
            ax.plot([idx-.24,idx+.24],[np.mean(vals)]*2,color=COLORS[arm],lw=3)
        ax.set_xticks(range(5),["None","Static","Dynamic","Adaptive","Posture"],rotation=42,ha="right",fontsize=8)
        ax.set_title(m);ax.set_ylim(-.04,1.05);ax.spines[["right","top"]].set_visible(False);ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Far-start success")
    fig.suptitle("Local pheromone transferred from three Medium demonstrations",fontsize=13)
    fig.savefig(output_dir/"local_transfer.png",dpi=160);plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New output directory")
    args = parser.parse_args()
    output_dir = new_output(args.out, "figures")
    outcomes(output_dir)
    paths(output_dir)
    local_outcomes(output_dir)
    print(output_dir)


if __name__ == "__main__":
    main()
