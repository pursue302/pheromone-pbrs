"""All registered cells, author-defined metrics and paired static contrasts."""
from pathlib import Path
import argparse
import hashlib
import html
import json
import copy
import pickle
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from author_metrics import find_best_results

HERE=Path(__file__).resolve().parent
DATA=HERE/'results'
REPORT=HERE
sys.path.insert(0,str(HERE.parent/'02_source_audit/feedback'))
from analyze import statistics,holm

NAMES={'sarsa': 'Author SARSA', 'dynamic': 'Author dynamic PA', 'static_flag': 'Original PA static switch', 'static_frozen': 'Fully frozen PA with mature prior', 'static_200': 'Fully frozen PA with 200-episode prior', 'sarsa_same_tiles': 'SARSA with matched tile coding', 'dynamic_same_tiles': 'Dynamic PA with matched tile coding'}
PAPER={'sarsa':dict(ABS=103.2,AIBS=96.8,ATBS=10.,ATST=17.6),
 'dynamic':dict(ABS=102.2,AIBS=89.,ATBS=15.,ATST=27.),
 'static_frozen':dict(ABS=101.4,AIBS=75.,ATBS=14.,ATST=27.)}
METRICS={'ABS':'values','AIBS':'indexes','ATBS':'times','ATST':'execution_times'}


def aggregate(rr):
    out=dict(n=len(rr))
    for label,key in METRICS.items():
        a=np.array([r['author_metrics'][key] for r in rr])
        out[label]=dict(mean=float(a.mean()),sd=float(a.std(ddof=1)),author_print_SEM=float(a.std(ddof=0)/np.sqrt(len(a))))
    out.update(actual_best_steps=float(np.mean([min(e['length'] for e in r['episodes']) for r in rr])),
       final_original_return=float(np.mean([r['final_greedy']['original_return'] for r in rr])),
       final_success=float(np.mean([r['final_greedy']['success'] for r in rr])),
       student_steps=float(np.mean([r['steps'] for r in rr])),
       donor_steps=float(np.mean([r['donor_steps'] for r in rr])),
       last20_training_return=float(np.mean([np.mean([e['original_return'] for e in r['episodes'][-20:]]) for r in rr])))
    return out


def contrast(a,b,tag):
    aa={r['seed']:r for r in a};bb={r['seed']:r for r in b};assert aa.keys()==bb.keys()
    return {label:statistics([aa[s]['author_metrics'][key]-bb[s]['author_metrics'][key] for s in sorted(aa)],tag+label)
        for label,key in METRICS.items()}


def audit():
    folder=DATA;m=json.loads((folder/'manifest.json').read_text());assert m['status']=='complete' and not m['smoke']
    for relative,expected in m['source_hashes'].items():assert hashlib.sha256((HERE/relative).read_bytes()).hexdigest()==expected,relative
    rr=[json.loads(p.read_text()) for p in sorted((folder/'runs').glob('*.json'))]
    assert len(rr)==len(list((folder/'models').glob('*.npz')))==920
    assert sum(r['steps'] for r in rr)==m['physical_student_steps']
    assert all(r['finite'] and r['backend']=='actual_author_learn' and len(r['episodes'])==200 for r in rr)
    # Pickle load can canonicalize ndarray layout and change byte serialization.
    # Compare the actual loaded coder payload, then verify projection equality.
    import run_replication as runner
    loaded_coder_hashes={};reencoding=[]
    for p in (folder/'priors').glob('*.pkl'):
        with p.open('rb') as f:payload=pickle.load(f)
        meta=json.loads(p.with_suffix('.json').read_text())
        h=hashlib.sha256(pickle.dumps(payload['coders'])).hexdigest();loaded_coder_hashes[p.stem]=h
        if h!=meta['coder_sha256']:reencoding.append(p.stem)
        teacher=json.loads((folder/'teachers'/f'{meta["bank"]}.json').read_text())
        _,_,reconstructed,_,_=runner.setup(teacher['kind'],teacher['seed'],'donor')
        for a in range(3):
            left=payload['coders'][a];right=reconstructed[a]
            assert left.size==right.size and len(left.tilings)==len(right.tilings)
            for x,y in zip(left.tilings,right.tilings):
                for key in ('offset','ntiles','index_offset'):np.testing.assert_array_equal(getattr(x,key),getattr(y,key))
                for xbound,ybound in zip(x.state_range,y.state_range):np.testing.assert_array_equal(xbound,ybound)
        clone=copy.deepcopy(copy.deepcopy(payload['coders']))
        probes=np.random.RandomState(78).uniform([-1.2,-.07],[.6,.07],(300,2))
        for s in probes:
            for a in range(3):np.testing.assert_array_equal(payload['coders'][a](s),clone[a](s))
    for r in rr:
        assert r['steps']==sum(e['length'] for e in r['episodes'])
        real=find_best_results([r['episode_seconds']],[r['author_last_steps']])
        for key,value in real.items():assert abs(float(value[0])-r['author_metrics'][key])<1e-8
        if r['role']=='static':assert r['live_change']==0.
        if r['donor_reference']:
            assert r['coder_sha256']==loaded_coder_hashes[r['bank']+'__'+r.get('stage','mature')],r['id']
            if not r.get('same_tiles'):assert r['static_tau_sha256']==r['donor_reference']['tau_sha256']
        # Actual rewards differ only in the explicitly named paper-text cell.
        for e in r['episodes']:
            expected=-float(e['length'])+(2 if r['kind']=='paper_text' and e['success'] else 0)
            assert e['original_return']==expected
    for p in (folder/'trajectories').glob('*.npz'):
        r=next(r for r in rr if r['id']==p.stem)
        with np.load(p) as d:
            assert len(d['reward'])==r['steps']
            assert np.count_nonzero(d['done'])==200
            assert d['reward'].sum()==sum(e['original_return'] for e in r['episodes'])
    return m,rr,dict(source_hashes_match=True,all_200_complete=True,all_finite=True,
        author_metrics_exactly_recalculated=True,loaded_prior_and_coders_verified=True,
        deserialized_coder_hashes=loaded_coder_hashes,pickle_reencoding_byte_changes=reencoding,
        coder_geometry_reconstructed_from_teacher_seed=True,
        frozen_versions_unchanged=True,all_rewards_verified=True,
        physical_student_steps=m['physical_student_steps'],physical_teacher_steps=m['physical_teacher_steps'])


def tables(headers,rows):return '\n'.join([' | '.join(headers)]+[' | '.join(map(str,row)) for row in rows])


def figures(groups):
    fig,axes=plt.subplots(1,2,figsize=(13,5.2),layout='constrained')
    colors={'sarsa':'#222222','dynamic':'#777fc1','static_flag':'#d29c45','static_frozen':'#167f82','static_200':'#bb6b77'}
    for name,color in colors.items():
        y=np.array([r['author_last_steps'] for r in groups['main'][name]])
        for ax,z in zip(axes,[y,np.minimum.accumulate(y,axis=1)]):
            mu=z.mean(axis=0);se=z.std(axis=0,ddof=1)/np.sqrt(len(z));x=np.arange(200)
            ax.plot(x,mu,label=name,color=color,lw=1.35);ax.fill_between(x,mu-1.96*se,mu+1.96*se,color=color,alpha=.07)
    axes[0].set(title='Training trajectory (raw author metric)',yscale='log',ylabel='Source last_steps')
    axes[1].set(title='Best trajectory found so far',ylabel='Minimum source last_steps')
    for ax in axes:ax.set_xlabel('Episode index (author zero-based)');ax.grid(alpha=.15)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=5,frameon=False,fontsize=9)
    fig.suptitle('Paper-near source implementation:100 repetitions,200 complete episodes\nOne fixed mature pheromone file; every method uses source exploration decay',fontsize=11)
    fig.savefig(REPORT/'paper_near_learning_curves.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for name,color in [('sarsa_same_tiles','#222222'),('dynamic_same_tiles','#777fc1'),('static_frozen','#167f82')]:
        y=np.array([r['author_last_steps'] for r in groups['main'][name]])
        axes[0].plot(np.arange(200),y.mean(axis=0),label=name,color=color)
        axes[1].plot(np.arange(200),np.minimum.accumulate(y,axis=1).mean(axis=0),label=name,color=color)
    axes[0].set(yscale='log',title='Same tile coding, training trajectories',ylabel='Source last_steps')
    axes[1].set(title='Same tile coding, best so far',ylabel='Minimum source last_steps')
    for ax in axes:ax.set_xlabel('Episode index');ax.grid(alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(REPORT/'same_tile_controls.png',dpi=160);plt.close(fig)


def report(out,groups):
    ss=out['summary']['main'];parts=[]
    def add(title,*p):parts.append((title,list(p)))
    qualitative=out['effect_assessment']['lower_mean_AIBS_than_both'] and out['effect_assessment']['no_worse_mean_ABS_than_both']
    judgement = (
        "The means suggest that static shaping found a good trajectory earlier. See the paired tests below."
        if qualitative else "The main comparison did not reproduce the earlier learning reported for static shaping."
    )
    lead=(
        f'{judgement} The mean AIBS was {ss["static_frozen"]["AIBS"]["mean"]:.2f} for fully frozen static PA, '
        f'{ss["sarsa"]["AIBS"]["mean"]:.2f} for SARSA, and {ss["dynamic"]["AIBS"]["mean"]:.2f} for dynamic PA. '
        'Each method ran 100 times. Lower is better. The replication used the available author code and '
        'regenerated priors, so its result applies to those conditions.'
    )
    add('1. Replication conditions',
        "This study tests the static pheromone effect in Table 7. It uses the author's complete SARSA, HA, and PA learn() methods, "
        "with the original TD updates and without mixing, exploration feedback, or adaptive control. The main cohort uses 100 new seeds "
        "and 200 full episodes per run.",
        'The main environment ports the Gym v0.10.5 MountainCar step, reset, and seed implementations. The goal is x=.5, '
        'each reward is -1, observations are float64 with float32 bounds, and seeding uses the historical RandomState and hash. '
        'The paper does not identify its exact Gym version. Settings are alpha=.5/10, gamma=1, lambda=.9, 10x10 tiles, ten tilings, and rho=.99. '
        "All methods start with epsilon=.025 and multiply it by .99 each step as in the author's script.",
        "Static arms load tau and its original tile coder from an independently pretrained HA teacher using the author's two setters. "
        'Students start with zero Q and traces and empty history. They inherit neither teacher Q nor activation flags. '
        'The original initial and terminal potentials, cross-episode traces, and success checks are retained. Fully frozen PA adds '
        'one local dynamic check. The original static switch remains a separate control.')
    add('2. Prior training and stability',
        tables(['Prior','Pretraining episodes','Interactions','Stability criterion met','Mean length, last 100 episodes','Success, last 100 episodes'],
            [[b,r['episodes'],r['steps'],r['stable'],f'{r["last100_mean_length"]:.2f}',f'{r["last100_success"]:.1%}'] for b,r in out['teachers'].items()]),
        'The teacher runs for at least 1,000 and at most 2,000 episodes. Plateau checks occur every 200 episodes as specified '
        'in PROTOCOL.txt. Passing establishes empirical stability by the prespecified criterion. '
        'Teacher seeds were fixed before student results were known. The archive also retains a 200-episode snapshot and reports the cost of collecting the prior.')
    add('3. Main cohort and Table 7',
        "ABS, AIBS, ATBS, and ATST use find_best_results from the author's PlotResultsM3D.py. ABS is min(last_steps). "
        'AIBS is the zero-based argmin. ATBS sums elapsed time only before the best episode. Time through the end of that episode '
        'is a different metric. SARSA and PA record actual steps minus one in last_steps.',
        tables(['Method','Paper ABS','Replication ABS','Paper AIBS','Replication AIBS','Paper ATBS (s)','Replication ATBS (s)','Replication ATST (s)'],
            [[NAMES[n],p['ABS'],f'{ss[n]["ABS"]["mean"]:.2f}',p['AIBS'],f'{ss[n]["AIBS"]["mean"]:.2f}',p['ATBS'],f'{ss[n]["ATBS"]["mean"]:.2f}',f'{ss[n]["ATST"]["mean"]:.2f}'] for n,p in PAPER.items()]),
        tables(['Method','Runs','Mean ABS ± author SEM','Mean AIBS ± author SEM','Mean student interactions','Final greedy original return','Final greedy success'],
            [[NAMES[n],r['n'],f'{r["ABS"]["mean"]:.2f} ± {r["ABS"]["author_print_SEM"]:.2f}',f'{r["AIBS"]["mean"]:.2f} ± {r["AIBS"]["author_print_SEM"]:.2f}',f'{r["student_steps"]:.0f}',f'{r["final_original_return"]:.2f}',f'{r["final_success"]:.1%}'] for n,r in ss.items()]),
        "The public script's Interval is std/sqrt(n), reported here as SEM. Paired intervals use a separate 95% bootstrap. "
        'The curves are unsmoothed. Timings reflect the local hardware, eight processes, and equivalent tile-projection optimization. '
        "Final policy results use ten fixed starts with the author's act(eps=0). The best-trajectory metric separately describes training.")
    add('4. Evidence for earlier learning with static shaping',
        lead,
        f'The 200-episode and mature priors from the same teacher yielded mean static AIBS values of '
        f'{ss["static_200"]["AIBS"]["mean"]:.2f} and {ss["static_frozen"]["AIBS"]["mean"]:.2f}. '
        'Use the paired table for estimates and uncertainty. An interval spanning zero leaves the direction unresolved.',
        json.dumps(out['effect_assessment'],ensure_ascii=False,indent=2),
        'Each contrast subtracts the baseline from fully frozen static PA. Negative values favor the static arm. '
        'The two primary contrasts across ABS and AIBS receive a four-test Holm correction. The paired bootstrap intervals '
        'resample 100 student seeds conditional on prior A. Variation across priors is outside those intervals.',
        tables(['Comparison','Metric','Mean difference','Paired 95% interval','Four-test Holm p'],
            [[tag,k,f'{r[k]["mean"]:+.3f}',str([round(x,3) for x in r[k]['ci95']]),f'{r[k]["p_holm4"]:.5f}'] for tag,r in out['primary'].items() for k in ('ABS','AIBS')]))
    add('5. Matched tile coding and prior sensitivity',
        'sarsa_same_tiles and dynamic_same_tiles use the teacher’s tile layout without loading its learned pheromone. '
        'These controls test whether the feature layout accounts for part of a static-prior advantage. '
        'The matched-coder contrasts are prespecified diagnostics with their own intervals.',
        'AIBS tracks each method’s own best trajectory, so the quality being timed can differ. Interpret AIBS alongside ABS, '
        'the intervals, and the complete learning curves.',
        tables(['Same-coder comparison','ABS difference','AIBS difference','Paired AIBS 95% interval'],[[tag,f'{r["ABS"]["mean"]:+.3f}',f'{r["AIBS"]["mean"]:+.3f}',str([round(x,3) for x in r['AIBS']['ci95']])] for tag,r in out['same_tile'].items()]),
        tables(['Independent prior','Student runs','Mean ABS','Mean AIBS','Final original return'],[[n,r['n'],f'{r["ABS"]["mean"]:.2f}',f'{r["AIBS"]["mean"]:.2f}',f'{r["final_original_return"]:.2f}'] for n,r in out['prior_summary'].items()]),
        'B and C are two additional prespecified teachers with 30 student runs each. Their student seeds start at 22000, '
        'and the main A cohort starts at 20000. Differences between A and the other two cohorts may also reflect the student seed streams. '
        'There are three independent historical-environment priors in total.')
    add('6. Sensitivity to differences between the paper and code',
        'The paper describes goal x=.6 and a +1 reward on arrival. The public MountainCar script calls default Gym, which uses '
        "goal x=.5 and reward -1 throughout. The paper_text control changes only the goal and terminal reward. It preserves the "
        "velocity-before-position update in the author's mc_model and historical Gym.",
        'Equation 38 uses rho*Pnext-Pold. The public PA TrueOnline branch uses (gamma*Pnext-Pold)/10. '
        'The equation control changes that expression alone, with no extra scaling. The main baseline remains fixed and all '
        '20-seed sensitivity results are retained.',
        tables(['Environment/formula','Method','Student runs','ABS','AIBS','Mean return, last 20 training episodes','Final greedy original return'],
            [[tag,n,r['n'],f'{r["ABS"]["mean"]:.2f}',f'{r["AIBS"]["mean"]:.2f}',f'{r["last20_training_return"]:.2f}',f'{r["final_original_return"]:.2f}'] for tag,cell in out['sensitivity_cells'].items() for n,r in cell.items()]))
    add('7. Costs, sources, and integrity',
        f'The formal cohort includes 920 student runs and four teacher runs, totaling '
        f'{out["audit"]["physical_student_steps"]+out["audit"]["physical_teacher_steps"]:,} training interactions. '
        f'Collecting prior A once costs {out["teachers"]["historical_A"]["steps"]:,} steps. Charge the full cost to a single '
        'cold-start task or report it separately amortized over 100 reuses. An earlier student best trajectory alone cannot establish a lower total cost.',
        json.dumps(out['audit'],ensure_ascii=False,indent=2),
        'The static pickle was absent from the pinned revision, its file history, and the releases checked. '
        'This study uses a regenerated prior and the public PA backward class. The original example currently selects a different APHARS model.',
        'Paper: https://link.springer.com/content/pdf/10.1007/s10732-019-09408-x\n'
        'Author code: https://github.com/SB-BISS/RLACOSarsaLambda/tree/95786b39b9ee8c5e004e71ccfa790304cbb3f684\n'
        'Historical environment: https://github.com/openai/gym/blob/v0.10.5/gym/envs/classic_control/mountain_car.py',
        'Records: results/runs, models, priors, and teachers. Sources: paper_author and gym_legacy. '
        'Changes: PA_*.patch. Protocol: PROTOCOL.txt. Author metrics: author_metrics.py. Full statistics: summary.json.')
    title = 'Replication of the Paper’s Static Pheromone Experiment'
    text=title+'\n\n'+lead+'\n\n'+'\n\n'.join(t+'\n\n'+'\n\n'.join(pp) for t,pp in parts)
    (REPORT/'replication_results.txt').write_text(text,encoding='utf8')
    body=[
        f'<h1>{title}</h1><p>100 main runs · 200 complete episodes · fixed mature prior · original learning loop</p>',
        '<p><a href="replication_results.txt">Plain-text report</a> · <a href="summary.json">Full statistics</a> · '
        '<a href="PROTOCOL.txt">Prespecified protocol</a></p>',
    ]
    body.append('<p style="padding:16px;background:#fff2dc;border-left:4px solid #bd842e">'+html.escape(lead)+'</p>')
    for section, pp in parts:
        body.append('<h2>'+html.escape(section)+'</h2>')
        for p in pp:
            ls=p.splitlines()
            if len(ls)>1 and all(' | ' in l for l in ls):
                body.append('<div class="scroll"><table>')
                for i,l in enumerate(ls):
                    tag='th' if i==0 else 'td';body.append('<tr>'+''.join('<'+tag+'>'+html.escape(v)+'</'+tag+'>' for v in l.split(' | '))+'</tr>')
                body.append('</table></div>')
            else:body.append('<p>'+html.escape(p).replace('\n','<br>')+'</p>')
        if section.startswith('3.'):body.append('<img src="paper_near_learning_curves.png" alt="Learning curves using the author’s metrics">')
        if section.startswith('5.'):body.append('<img src="same_tile_controls.png" alt="Matched tile coding controls">')
    css='body{font-family:Segoe UI,sans-serif;background:#f1f5f7;color:#203c48;line-height:1.85;margin:0}article{max-width:1250px;margin:22px auto;padding:34px;background:white}h1,h2{color:#145567}h2{margin-top:34px;border-bottom:1px solid #dbe5e8;padding-bottom:8px}p{overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border:1px solid #d6e2e6;padding:9px;text-align:left}th{background:#eaf3f5}tr:nth-child(even){background:#f7fafb}.scroll{overflow:auto;margin:20px 0}img{max-width:100%;height:auto}a{color:#147e90}@media(max-width:700px){article{margin:0;padding:16px}}'
    (REPORT/'replication_results.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+css+'</style></head><body><article>'+''.join(body)+'</article></body></html>',encoding='utf8')


def main():
    m,rr,checks=audit();groups={c:{} for c in ('main','prior','sensitivity')}
    for r in rr:groups[r['cohort']].setdefault(r['method'],[]).append(r)
    summary={c:{n:aggregate(a) for n,a in group.items()} for c,group in groups.items()}
    primary={};stats=[]
    for base in ('sarsa','dynamic'):
        tag='static_frozen__minus__'+base
        primary[tag]=contrast(groups['main']['static_frozen'],groups['main'][base],tag)
        stats.extend(primary[tag][k] for k in ('ABS','AIBS'))
    for s,p in zip(stats,holm([s['p_sign_flip'] for s in stats])):s['p_holm4']=float(p)
    same={base:contrast(groups['main']['static_frozen'],groups['main'][base],base) for base in ('sarsa_same_tiles','dynamic_same_tiles')}
    prior={'historical_A':summary['main']['static_frozen'],**summary['prior']}
    cells={}
    for kind,formula in [('historical','eq38'),('paper_text','source'),('paper_text','eq38')]:
        cells[kind+'__'+formula]={role:summary['sensitivity'][kind+'__'+(role if role=='sarsa' else role+'_'+formula)] for role in ('sarsa','dynamic','static')}
    frozen=summary['main']['static_frozen']
    assessment=dict(conditional_prior='historical_A',
       lower_mean_AIBS_than_both=all(frozen['AIBS']['mean']<summary['main'][b]['AIBS']['mean'] for b in ('sarsa','dynamic')),
       no_worse_mean_ABS_than_both=all(frozen['ABS']['mean']<=summary['main'][b]['ABS']['mean'] for b in ('sarsa','dynamic')),
       AIBS_both_Holm_p_below05=all(primary['static_frozen__minus__'+b]['AIBS']['p_holm4']<.05 and primary['static_frozen__minus__'+b]['AIBS']['mean']<0 for b in ('sarsa','dynamic')),
       numeric_reproduction_of_original_static_file=False)
    teachers={p.stem:json.loads(p.read_text()) for p in (DATA/'teachers').glob('*.json')}
    for r in teachers.values():
        for key in ('episodes_data','author_last_steps','episode_seconds','final_greedy'):r.pop(key,None)
    out=dict(summary=summary,primary=primary,same_tile=same,prior_summary=prior,sensitivity_cells=cells,
        effect_assessment=assessment,teachers=teachers,audit=checks,paper_table7=PAPER,labels=NAMES)
    (REPORT/'summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
    figures(groups);report(out,groups)
    print(json.dumps(dict(effect=assessment,main=summary['main'],primary=primary,sensitivity=cells),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='results');p.add_argument('--report',default=None);a=p.parse_args()
    DATA=HERE/a.out
    REPORT=HERE/a.report if a.report else (HERE if a.out=='results' else DATA/'report')
    REPORT.mkdir(parents=True,exist_ok=True)
    main()
