"""Regenerate the ten main.tex figures from the released data and counts."""
import argparse
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, required=True, help='Destination for figure PDFs')
out = parser.parse_args().out
out.mkdir(parents=True, exist_ok=True)
workspace = here.parent / 'workspace'
data = json.loads((here / 'paper_data.json').read_text(encoding='utf-8'))
navy, teal, rust, gold, violet = '#314E69', '#007D75', '#BA5036', '#BC731F', '#786197'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8,
    'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#9CABBA','xtick.color':navy,'ytick.color':navy,
    'axes.labelcolor':navy,'pdf.fonttype':42,'axes.axisbelow':True,
    'xtick.major.size':0,'ytick.major.size':0})

def save(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.025)
    plt.close(fig)

def labels(ax,names):
    ax.set_xticks(range(len(names)),names,fontsize=7)
    ax.grid(axis='y',color='#e0e7ec',lw=.5)

fig,axes=plt.subplots(1,6,figsize=(7,.99),gridspec_kw={'width_ratios':[1,1,1,1.35,1.35,1.35]})
for ax,key,title in zip(axes,['u_detour','four_rooms','slippery_rooms'],['U-detour','Four rooms','Slip 0.15']):
    board=np.array([list(row) for row in data['layouts'][key]])
    ax.imshow(board=='#',cmap=ListedColormap(['#edf2f6',navy]),interpolation='nearest')
    for symbol,color in [('S',rust),('G',teal)]:
        y,x=np.argwhere(board==symbol)[0]
        ax.text(x,y,symbol,ha='center',va='center',weight='bold',color=color,fontsize=7)
    ax.set_title(title)
for ax,key,title in zip(axes[3:],['point','ant','push'],['PointMaze','AntMaze','Push']):
    ax.imshow(plt.imread(here / 'figures' / (key + '_env.png')))
    ax.set_title(title)
for ax in axes:ax.axis('off')
fig.subplots_adjust(wspace=.09,left=0,right=1,bottom=0,top=.89)
save(fig,'study_tasks')

paths=json.loads((workspace/'06_antmaze/data/paths.json').read_text(encoding='utf-8'))
fig,axes=plt.subplots(1,4,figsize=(7,1.5))
for ax,(maze,arm) in zip(axes,[(m,a) for m in ['Medium','Large'] for a in ['none','gate']]):
    v=next(v for k,v in paths.items() if k.startswith(maze+'_'+arm+'_'))
    x,y=v['x_center'],v['y_center']
    ax.imshow(np.array(v['grid'])==1,extent=(-x,x,-y,y),cmap=ListedColormap(['#f7fafb','#c5d0db']),interpolation='nearest')
    color=navy if arm=='none' else teal
    for trace in v['traces']:
        coords=np.array(trace['trajectory'])[:,:2]
        ax.plot(*coords.T,color=color,alpha=.64,lw=.75)
        if not trace['ok']:ax.scatter(*coords[-1],c=rust,marker='x',s=14,lw=.9,zorder=4)
    ax.scatter(*coords[0],c=navy,s=14,edgecolor='white',lw=.5,zorder=5)
    ax.scatter(*trace['goal'],c=gold,marker='*',s=50,edgecolor=navy,lw=.35,zorder=5)
    name='Baseline' if arm=='none' else 'Guided'
    ax.set_title(f'{maze} / {name}  {sum(t["ok"] for t in v["traces"])}/8',color=color,pad=3,weight='bold',fontsize=7.5)
    ax.axis('off')
fig.subplots_adjust(wspace=.08,left=0,right=1,top=.96,bottom=0)
save(fig,'paired_paths')

fig,ax=plt.subplots(figsize=(3.35,1.7))
seeds = workspace / '05_pointmaze_medium/results'
records = [r for seed in range(81000, 81020)
           for r in json.loads((seeds / f'seed_{seed}.json').read_text(encoding='utf-8'))]
for method,title,c,style in [('sarsa','SARSA',navy,'-'),('return_all','Return-D',gold,'--'),('fixed_mix','Fixed mix',violet,':'),('return_gate','Return-Gate',teal,'-')]:
    ys=np.array([[t['success_rate'] for t in r['records']] for r in records if r['method']==method])
    x=np.arange(11)*10
    mean=ys.mean(0)
    se=ys.std(0,ddof=1)/np.sqrt(len(ys))
    ax.fill_between(x,mean-se,mean+se,color=c,alpha=.09)
    ax.plot(x,mean,style,label=title,color=c,lw=1.35)
ax.set(xlim=(0,100),ylim=(0,.35),xlabel='Training interactions (thousands)')
ax.yaxis.set_major_formatter(PercentFormatter(1,0))
ax.grid(axis='y',alpha=.23)
ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.34))
save(fig,'point_curves')

fig,ax=plt.subplots(figsize=(3.25,1.55))
for j,(name,values,c) in enumerate([('Baseline',[199,47,152],navy),('Spatial',[167,63,104],teal),('Dist. + pose',[271,64,207],gold)]):
    for i,(a,b) in enumerate(zip(values,[272,64,208])):
        y=8-i*3.75-j
        ax.barh(y,100*a/b,height=.73,color=c,label=name if i==0 else None)
        ax.text(103,y,f'{a}/{b}',va='center',fontsize=7)
ax.set_yticks([7,3.25,-.5],['All starts','Covered','Other'],fontsize=7.5)
ax.set_xticks([0,50,100],['0%','50%','100%'],fontsize=7)
ax.set_xlim(0,131)
ax.spines[['left','bottom']].set_visible(False)
ax.grid(axis='x',alpha=.25)
ax.legend(ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.39,.96),columnspacing=.9,handlelength=1,handletextpad=.4)
save(fig,'route_support')

def bars(name,names,series,limit):
    fig,ax=plt.subplots(figsize=(3.35,1.18))
    labels(ax,names)
    for j,(key,counts,color) in enumerate(series):
        width=.36 if len(series)>1 else .59
        items=ax.bar(np.arange(len(names))+(j-(len(series)-1)/2)*width,counts,width,color=color,label=key)
        ax.bar_label(items,padding=1,fontsize=7.5)
    ax.set(ylim=(0,limit*1.19),yticks=[0,limit//2,limit],ylabel='Successes')
    if len(series)>1:ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,.96),ncol=2)
    save(fig,name)
bars('truncation',['Neither','Training','Planning','Both'],[('Full paths',[25,6,46,34],navy),('First 40% removed',[25,10,48,27],teal)],48)
bars('friction',['Baseline','Static','Online','Adaptive','50/50'],[('',[8,34,34,36,34],[navy,teal,teal,teal,teal])],36)
bars('push_results',['Noisy expert','Distance','Dist. + field'],[('Ever reached',[6,8,9],teal),('At final step',[4,4,3],navy)],20)

fig,ax=plt.subplots(figsize=(3.4,1.28))
methods=['plain','raw_static','raw_dynamic','state_raw_static','state_raw_matched','return_gate_unbounded']
values=np.array([[data['validation']['summary'][k][m]['original_return']['mean'] for k in ['u_detour','four_rooms','slippery_rooms']] for m in methods])
ax.imshow(-values,cmap='Blues',aspect='auto',vmin=10,vmax=90)
for (r,c),v in np.ndenumerate(values):
    ax.text(c,r,f'{v:.2f}',ha='center',va='center',color='white' if v<-52 else '#112f44',fontsize=8)
ax.set_xticks(range(3),['U-detour','Four rooms','Slippery'])
ax.xaxis.tick_top()
ax.set_yticks(range(6),['SARSA','Raw-S','Raw-D','State-S','Matched-S','Return-Gate'])
ax.spines[:].set_visible(False)
save(fig,'grid_means')

fig,ax=plt.subplots(figsize=(3.3,1.07))
for kind,name,c in [('naive','Arrival bonus',rust),('pbrs','PBRS',teal)]:
    trials=[r for r in data['diagnostic']['results'] if r['kind']==kind]
    ax.plot([r['beta'] for r in trials],[r['original_discounted_return'] for r in trials],'-o',ms=3,color=c,label=name)
ax.set_xscale('symlog',linthresh=.01)
ax.set(xlabel='Bonus strength',ylabel='Original return',ylim=(-.07,1.05))
ax.set_xticks([0,.01,.1,1,10],['0','0.01','0.1','1','10'])
ax.legend(loc='lower left',frameon=False)
save(fig,'bonus')

fig,(a,b)=plt.subplots(1,2,figsize=(4.4,1.7),gridspec_kw={'wspace':.43})
summary=data['previous_analysis']['repair']['summary']
for i,(m,c) in enumerate(zip(['source_sarsa','source_static_frozen','actual_source_reset_only','static_canonical'],[rust,gold,navy,teal])):
    r=summary[m]['final_return']
    a.barh(i,r['mean'],xerr=1.96*r['sd']/10,color=c,height=.62,error_kw={'lw':.8,'capsize':2})
a.set_yticks(range(4),['Released','Static','Reset','Static + reset'])
a.invert_yaxis()
a.set(title='Source audit',xlabel='Mean return')
for m,name,c in [('plain','SARSA',navy),('raw_static','Raw-S',rust),('return_gate_unbounded','Gate',teal),('return_dynamic_all_unbounded','Online + early',violet),('mc_dynamic_all_unbounded','MC',gold)]:
    runs=[r['records'] for r in data['mc_rows'] if r['method']==m]
    x=np.array([r['step'] for r in runs[0]])/1000
    y=np.array([[r['original_return'] for r in run] for run in runs])
    b.plot(x,y.mean(0),color=c,label=name,lw=1)
    if name=='Gate':
        error=1.96*y.std(axis=0,ddof=1)/np.sqrt(len(y))
        b.fill_between(x,y.mean(0)-error,y.mean(0)+error,alpha=.18,color=c)
b.axvspan(0,15,color=navy,alpha=.07)
b.set(title='Learning curves',xlabel='Steps (thousands)',xticks=[0,30,60])
b.legend(loc='lower right',fontsize=6.7,frameon=False,handlelength=1)
save(fig,'mountain')
