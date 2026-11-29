from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
cells = []
def markdown(text):
    cells.append({'cell_type':'markdown','id':f'cell-{len(cells)}','metadata':{},'source':text.splitlines(True)})
def code(text):
    cells.append({'cell_type':'code','id':f'cell-{len(cells)}','execution_count':None,'metadata':{},'outputs':[],
                  'source':text.splitlines(True)})

markdown('''# Exploration Feedback Based on the 2019 Implementation

Can feedback from local pheromone concentration and action counts improve original reward when pheromone-guided sampling concentrates too early?

Sources include the [2019 paper](https://doi.org/10.1007/s10732-019-09408-x) and the [author’s public code](https://github.com/SB-BISS/RLACOSarsaLambda). This study ports the implementation, applies common repairs, and tests a controlled extension to the Table 7 setup.

The main study and the state-potential robustness check use separate seed cohorts and are analyzed independently.''')
code('''from pathlib import Path
import json
from IPython.display import display, Image, HTML
HERE = Path.cwd()
if not (HERE / 'README.txt').exists():
    HERE = Path(r'E:\\homework\\462\\02_source_audit/feedback')
primary = json.loads((HERE/'results/summary.json').read_text(encoding='utf-8'))
state = json.loads((HERE/'state_results/summary.json').read_text(encoding='utf-8'))
print('Main study training steps:', primary['manifest']['unique_training_steps'])
print('State-potential check training steps:', state['manifest']['unique_training_steps'])
print('Numerical checks:', primary['audits'])
''')
markdown('''## Methods and budgets

The study retains the author’s SARSA, tile coding, local pheromone updates, global evaporation, and best-trajectory deposition.

The proposed feedback is $b(s,a)=C(s)/\\sqrt{1+N(s,a)}$, where $C(s)$ measures relative local pheromone concentration. Ordinary count exploration omits $C(s)$. The bonus changes scores for action sampling only. TD rewards and pheromone quality use no exploration bonus.

The fixed arm learns pheromone for the first 25% of the budget and then freezes both local and global updates while keeping Q. The dynamic arm continues updating. Warm-up counts toward the common budget, and the base exploration schedule is shared. Additional controls use stronger random exploration and unshaped SARSA.

Uniform pheromone gives $C(s)=0$, so the proposed feedback cannot help before the first success. State-based PBRS invariance does not directly cover action-dependent potentials. The robustness check averages action pheromone into a state potential and keeps the other rules fixed.''')
code('''print(json.dumps(primary['manifest']['config'], ensure_ascii=False, indent=2))
print((HERE/'EXPERIMENT_PROTOCOL.txt').read_text(encoding='utf-8'))
''')
markdown('''## Original returns on all tasks

Higher returns are better. Training and evaluation averages include failures and timeouts.''')
code('''def result_table(summary):
    methods = ['sarsa','fixed','dynamic','dynamic_count','dynamic_feedback','dynamic_random']
    rows = ['<table><tr><th>Task</th><th>Method</th><th>Original return</th><th>Original discounted return</th><th>Success rate</th><th>Return AUC</th></tr>']
    for scenario, values in summary['methods'].items():
        for method in methods:
            m = values[method]
            data = [scenario, method] + [f"{m[k]['mean']:.3f}" for k in
                ['original_return','original_discounted_return','success_rate','auc_original_return']]
            rows.append('<tr>' + ''.join('<td>'+v+'</td>' for v in data) + '</tr>')
    display(HTML(''.join(rows)+'</table>'))
result_table(primary)
''')
code('''display(Image(filename=str(HERE/'results/learning_curves.png')))
display(Image(filename=str(HERE/'results/feedback_effects.png')))
''')
markdown('''## Paired tests and effects specific to dynamic shaping

The primary outcome is final original discounted return. The 95% bootstrap intervals are pointwise, and the five-task primary tests use Holm correction. AUC, coverage, and other controls are secondary.

Dynamic-specific contrast = (dynamic with feedback − dynamic) − (fixed with feedback − fixed).

Extra effect beyond sampling = (dynamic with feedback − dynamic) − (SARSA with feedback − SARSA). Both interactions are exploratory.''')
code('''for scenario, comparisons in primary['contrasts'].items():
    print('\\n', scenario)
    for name in ['dynamic_feedback__minus__dynamic','dynamic_feedback__minus__dynamic_count',
                 'dynamic_specificity','extra_over_sampling_only']:
        d = comparisons[name]['original_discounted_return']
        print(name, 'difference', round(d['mean'],4), '95% CI', d['ci95'],
              'primary Holm p', d.get('p_holm_five_scenarios','exploratory'))
''')
markdown('''## State-potential robustness check

This cohort uses ten independent seeds, replacing the action-dependent score with a state potential from mean action pheromone. Its results are reported separately.''')
code('''result_table(state)
display(Image(filename=str(HERE/'state_results/learning_curves.png')))
display(Image(filename=str(HERE/'state_results/feedback_effects.png')))
''')
code('''print((HERE/'results/report.txt').read_text(encoding='utf-8'))
print((HERE/'state_results/report.txt').read_text(encoding='utf-8'))
''')
markdown('''## Exploratory strength checks and final assessment

Strengths 0.25 and 4 share the ten seeds and dynamic baseline used in the strength-1 comparison. All strengths are reported. Independent validation tests the setting selected from these exploratory results.''')
code('''print((HERE/'sensitivity_report.txt').read_text(encoding='utf-8'))
print((HERE/'fresh_followup.txt').read_text(encoding='utf-8'))
display(Image(filename=str(HERE/'fresh_followup.png')))
print((HERE/'final_mc_report.txt').read_text(encoding='utf-8'))
display(Image(filename=str(HERE/'final_mc.png')))
print((HERE/'findings.txt').read_text(encoding='utf-8'))
''')
markdown('''## Source code and replication

See `README.txt`, `PYTHON3_PORT.patch`, `STATE_POTENTIAL.patch`, and the two experiment protocols.

`test_experiment.py` compares weights, traces, and local pheromone along a full fixed trajectory in the port and accelerated version. It also checks tile projection, full freezing, reward telescoping, and the zero-feedback control.

The README lists execution commands. The curves describe the tested settings. General effectiveness and novelty require separate evidence.''')
nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
     'language_info':{'name':'python','version':'3.13.5'}},'nbformat':4,'nbformat_minor':5}
(HERE/'Pheromone_feedback_2019.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print('Wrote Pheromone_feedback_2019.ipynb')
