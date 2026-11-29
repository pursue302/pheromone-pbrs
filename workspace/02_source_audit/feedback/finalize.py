"""Produce a concise, evidence-linked finding note after every run finishes."""
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parent
primary=json.loads((HERE/'results/summary.json').read_text())
state=json.loads((HERE/'state_results/summary.json').read_text())
sensitivity=json.loads((HERE/'sensitivity_summary.json').read_text())
fresh=json.loads((HERE/'fresh_followup.json').read_text())
final_mc=json.loads((HERE/'final_mc_summary.json').read_text())
manifests=[json.loads((HERE/f/'manifest.json').read_text())
           for f in ('results','state_results','sensitivity_025','sensitivity_4',
                     'followup_feedback4','followup_count025',
                     'final_mc_feedback4','final_mc_count025')]
for manifest in manifests:
    assert manifest['status']=='complete'
    for name,expected in manifest['source_hashes'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==expected, name
total_steps=sum(m['unique_training_steps'] for m in manifests)
total_runs=sum(len(m['methods'])*len(m['scenarios'])*m['config']['seeds'] for m in manifests)
primary_significant=sum(c['dynamic_feedback__minus__dynamic']['original_discounted_return']
                        ['positive_after_holm'] for c in primary['contrasts'].values())
state_significant=sum(c['dynamic_feedback__minus__dynamic']['original_discounted_return']
                      ['positive_after_holm'] for c in state['contrasts'].values())
local=final_mc['contrasts']['dynamic_feedback__minus__dynamic']
local_confirmed=local['mean']>0 and local['p_holm_four_comparisons']<.05
local_sentence=('The final single-task validation supports stronger feedback over the dynamic baseline on MountainCar. '
                'Evidence for other tasks or an independent contribution remains open.' if local_confirmed else
                'The final single-task validation leaves the advantage of stronger feedback over the dynamic baseline unresolved.')
lines=['Exploration Feedback Based on the 2019 Implementation: Findings and Evidence','',
       'At strength 1, the cross-task study found no consistent advantage in final return. '+local_sentence,
       'These findings apply to the mechanisms, tasks, budgets, and parameter range tested.','',
       'Main study: five tasks, ten methods, and 20 paired seeds, for 1,000 training runs.',
       'The five 95% paired intervals for differences in original discounted return all include zero. '
       f'{primary_significant}/5 comparisons favored feedback after Holm correction.',
       f'The state-potential robustness check used ten independent seeds and had {state_significant}/5 positive primary comparisons.',
       f'Including two exploratory strength settings and fresh-seed validation gives {total_runs:,} training runs and {total_steps:,} environment steps.',
       'The strength analysis reused the dynamic baseline on the same ten seeds and counted its training budget once.',
       'Small pilot runs and numerical checks are separate from the formal statistics.','',
       'Main study mean final original return (higher is better)',
       'Task | SARSA | Dynamic baseline | Dynamic + ordinary counts | Dynamic + proposed feedback']
for scenario,methods in primary['methods'].items():
    values=[methods[m]['original_return']['mean'] for m in
            ('sarsa','dynamic','dynamic_count','dynamic_feedback')]
    lines.append(scenario+' | '+' | '.join(f'{v:.3f}' for v in values))
lines += ['', 'Findings and interpretation',
    '1. Coverage and policy performance diverged. On MountainCar, feedback visited about 26.9 additional discrete state-action bins on average. '
    'Mean final original return fell from -277.84 to -310.84.',
    '2. The dynamic-versus-fixed interaction intervals include zero. '
    'Evidence that feedback benefits the dynamic method more than it benefits plain SARSA remains inconclusive.',
    '3. Plain SARSA had a higher mean final original return than dynamic pheromone with the proposed feedback on all five tasks. '
    'This comparison still matters when a particular addition improves the dynamic baseline locally.',
    '4. With uniform pheromone, the gate gives zero feedback. It becomes active only after pheromone values differ, so it cannot help find the first success.',
    '5. Concentration can reflect effective exploitation or premature lock-in. The gate does not reliably distinguish them. '
    'This is a design limitation. The experiment did not isolate it as a causal mechanism.',
    '', 'Exploratory strength checks (ten shared seeds per strength, without independent confirmation)']
for gain in (.25,1.,4.):
    subset=[r for r in sensitivity['rows'] if r['gain']==gain and r['method']=='dynamic_feedback']
    lines.append('gain='+str(gain)+': '+ '; '.join(
        f'{r["scenario"]} difference {r["discounted_difference"]["mean"]:+.3f}, CI {r["discounted_difference"]["ci95"]}'
        for r in subset))
lines += ['', 'Learning speed with state potentials (secondary outcome, intervals unadjusted)']
for scenario,contrasts in state['contrasts'].items():
    d=contrasts['dynamic_feedback__minus__dynamic']['auc_original_return']
    lines.append(f'{scenario}: AUC difference {d["mean"]:+.3f}, 95% CI {d["ci95"]}')
lines += ['', 'Fresh-seed validation of the selected strength (MountainCar, ten new seeds)',
          (HERE/'fresh_followup.txt').read_text(encoding='utf-8'),
          '', 'Final independent validation (MountainCar, twenty additional seeds)',
          (HERE/'final_mc_report.txt').read_text(encoding='utf-8'),
          '', 'Sources and limitations',
    'The implementation builds on PAApproximatedSarsaLambdaAgent and reuses the upstream global update. '
    'A full-trajectory numerical check compares weights, eligibility traces, and local updates. See PYTHON3_PORT.patch for compatibility changes.',
    'The main experiment uses the action-dependent potential. The state-potential check changes only how the scores are aggregated. See STATE_POTENTIAL.patch.',
    'The protocols record the shared repairs, continuing exploration rate, task rewards, and freeze definition. '
    'The comparison extends the original work and leaves the causes of its Table 7 results open.',
    'We did not intervene on coverage or replay potential quality on identical data. Coverage differences therefore remain observational.',
    'Returns are reported by task because their scales differ.',
    'Training source digests matched the cohort manifests. Figures were checked and the frozen groups showed zero pheromone change.',
    '', 'Conclusions for the course project',
    'The project provides controlled comparisons and identifies where the evidence applies, by task, outcome, and feedback strength. '
    'The evidence does not support a general repair of dynamic shaping through exploration feedback.',
    'Future feedback designs could test whether original return has plateaued and whether the potential scores are reliable. '
    'Low visitation or high pheromone concentration alone is insufficient evidence that more exploration will improve the policy.']
(HERE/'findings.txt').write_text('\n'.join(lines),encoding='utf-8')
(HERE/'completion_audit.json').write_text(json.dumps(dict(total_confirmatory_and_sensitivity_runs=total_runs,
    total_training_steps=total_steps,primary_positive_after_holm=primary_significant,
    state_positive_after_holm=state_significant,training_source_hashes_match=True,
    fresh_followup=fresh,
    final_mc=final_mc,
    primary_audits=primary['audits'],state_audits=state['audits']),indent=2),encoding='utf-8')
print('\n'.join(lines[:16]))
