"""Build the reviewable research narrative from immutable per-run data."""
from pathlib import Path
import json, html, csv, re, hashlib
ROOT=Path(__file__).resolve().parents[1]/'workspace'
HERE=ROOT/'03_controlled_study'
TITLE = 'Pheromone-Inspired PBRS: Replication, Repair, and Hypothesis Testing'
NAMES={'plain':'Unshaped SARSA','raw_static':'Static raw pheromone','raw_dynamic':'Dynamic raw pheromone','raw_mix':'Fixed 50/50 mix of raw pheromone',
 'return_static':'Static return-calibrated potential','return_dynamic':'Dynamic return-calibrated potential','return_mix':'Fixed 50/50 mix of calibrated potentials',
 'return_gate':'Return-Gate with clipping','return_gate_unbounded':'Return-Gate without clipping (proposed method)',
 'mc_dynamic':'Monte Carlo control without trajectory-quality weights','velocity':'Velocity potential','velocity_shift':'Velocity potential + 1 (custom control)','manhattan':'Manhattan potential',
 'return_dynamic_all':'Dynamic calibrated potential with all early experience','mc_dynamic_all':'Dynamic Monte Carlo with all early experience',
 'return_dynamic_all_unbounded':'Dynamic calibrated potential with all experience and no clipping','mc_dynamic_all_unbounded':'Dynamic Monte Carlo with all experience and no clipping',
 'return_mix_unbounded':'Fixed 50/50 calibrated mix without clipping'}
TASKS={'mountain_car':'MountainCar','u_detour':'U-detour','four_rooms':'Four rooms','slippery_rooms':'Slippery four rooms'}
def esc(x):return html.escape(str(x))
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def val(x):return f"{x:.2f}"
def ci(t):return f"{t['difference']:+.2f} [{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}]"
def decision(t):
    if t['p_holm']<.05:return 'Improvement detected' if t['difference']>0 else 'Decline detected'
    return 'No difference detected'

def main():
    a=json.loads((HERE/'results/analysis.json').read_text(encoding='utf8'));rep=a['repair'];s=rep['summary'];c=a['confirmation_joint'];ss=c['summary'];tests=c['tests']
    selection=json.loads((HERE/'SELECTION.json').read_text());proposal=selection['proposal'];lit=json.loads((HERE/'references/literature.json').read_text())
    links={x['year']:x['url'] for x in lit}
    pp=[t for t in tests if t['p_holm']<.05 and t['difference']>0]
    nn=[t for t in tests if t['p_holm']<.05 and t['difference']<0]
    if pp:headline='The learning-loop repair improved performance. The new shaping method improved on some controls.'
    else:headline='The learning-loop repair improved performance. Exploratory comparisons favor the new shaping method over raw pheromone, while the additional benefit of mixing remains unresolved.'
    repairrows=[]
    for name,label in [('source_sarsa','Released SARSA'),('actual_source_reset_only','Original learn() with trace reset only'),('canonical','Standard Dutch trace with reset'),('source_static_frozen','Original PA with static field fully frozen'),('static_reset','Static PA with boundary repair and trace reset'),('static_canonical','Static PA with boundary repair and standard traces')]:
        z=s[name];repairrows.append([label,100,val(z['final_return']['mean']),f"{z['success']['mean']*100:.1f}%",val(z['ABS']['mean']),val(z['AIBS']['mean'])])
    paperrows=[['Paper SARSA',103.2,96.8,'Unreported'],['Paper dynamic RS',102.2,89.,'Unreported'],['Paper static RS',101.4,75.,'Unreported'],
        ['Released SARSA in our replication',s['source_sarsa']['ABS']['mean'],s['source_sarsa']['AIBS']['mean'],val(s['source_sarsa']['final_return']['mean'])],
        ['Released static PA in our replication',s['source_static_frozen']['ABS']['mean'],s['source_static_frozen']['AIBS']['mean'],val(s['source_static_frozen']['final_return']['mean'])],
        ['Standard SARSA with our repairs',s['canonical']['ABS']['mean'],s['canonical']['AIBS']['mean'],val(s['canonical']['final_return']['mean'])],
        ['Static PBRS with our repairs',s['static_canonical']['ABS']['mean'],s['static_canonical']['AIBS']['mean'],val(s['static_canonical']['final_return']['mean'])]]
    q=next(t for t in rep['tests'] if t['a']=='actual_source_reset_only');qe=next(t for t in rep['tests'] if t['a']=='canonical')
    audit = json.loads((HERE / 'results/AUDIT.json').read_text(encoding='utf8'))
    nnew, stepsnew = audit['total_runs'], audit['total_steps']
    parts=['<!DOCTYPE html><html lang="en"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+TITLE+'</title><style>body{font:16px/1.8 system-ui,sans-serif;color:#243247;background:#f3f5f8;margin:0}main{max-width:1160px;margin:auto;padding:32px 42px;background:white}h1{font-size:30px;line-height:1.4}h2{margin-top:44px;border-bottom:2px solid #dce7f2;padding-bottom:7px;color:#1a567c}h3{margin-top:28px}p{max-width:1060px}.callout{padding:16px 22px;background:#eaf3f9;border-left:5px solid #207eaa}.note{padding:12px 18px;background:#fff3de}table{border-collapse:collapse;width:100%;font-size:14px;margin:14px 0}th,td{border:1px solid #d5dfe6;padding:8px 10px;text-align:left}th{background:#e8eff5}tr:nth-child(even){background:#f6f8fa}.scroll{overflow-x:auto}img{max-width:100%;height:auto;border:1px solid #ddd}pre{white-space:pre-wrap;background:#eff3f7;padding:16px;font:14px/1.7 Consolas,monospace}a{color:#16649b}small{color:#526577}@media print{main{padding:10px}h2{break-after:avoid}table,img{break-inside:avoid}} </style><main>',
      f'<h1>{TITLE}</h1>',
      '<p class="callout"><b>'+headline+'</b><br>This report audits the released implementation, isolates a repair, compares results with the paper, tests the new method independently, and situates it in prior work. All performance metrics use the original environment reward.</p>',
      f'<p>This study added {nnew:,} training runs and {stepsnew:,} real training interactions and reused a 100-seed author-code control. Independent confirmation used 80 MountainCar seeds and 30 seeds for each of three grid tasks. The eight screening seeds and the confirmation seeds were disjoint.</p>',
      '<h2>1. Background and research question</h2>',
      '<p>How can trajectory experience provide a shaping potential that improves original return under a finite training budget? The 2019 work used trajectory quality to update pheromone for action heuristics or reward shaping. In its Table 7, static shaping found the best training trajectory earlier. Under our replication conditions, the released implementation sometimes succeeded during training, while its frozen policies usually failed.</p>',
      '<p>The audit concerns the reproducibility of the released implementation and the stability of its final policies. The original paper reports the best trajectory during training. We also evaluate the final policy separately.</p>',
      '<h2>2. Confirmed and unresolved issues in the released implementation</h2>',
      '<p><b>Cross-episode eligibility traces are the primary experimentally isolated issue.</b> The TrueOnline branch resets episode variables such as the old Q value while carrying eligibility traces forward. The Replacing branch clears them at each episode. A carried-over trace assigns some of the new episode TD error to states from the previous episode. We ran the author’s complete learn() and added only trace.fill(0) before each call, keeping actions, rewards, exploration, and update formulas fixed.</p>',
      table(['Implementation','Seeds','Final original return ↑','Final success ↑','ABS ↓','AIBS ↓'],repairrows),
      f'<p>The trace reset improved paired original return by <b>{ci(q)}</b>. The six repair tests use a common Holm correction (p={q["p_holm"]:.6f}). Of 100 seeds, {q["wins"]} improved and {q["losses"]} declined. The original code with the reset and our reset implementation agreed on training lengths, returns, and metrics across all 100 runs. The largest final weight error was 1.20×10⁻¹². See direct_reset_equivalence.json.</p>',
      '<p><b>The second difference is the order of Dutch trace updates.</b> The standard algorithm decays the old trace before adding the new contribution. The public code adds the contribution before decay and uses the standard γλ factor. We implemented the standard order and checked it against an independent dense-vector calculation. Relative to the reset alone, the mean return difference was '+ci(qe)+f' (adjusted p={qe["p_holm"]:.3f}). The data give no evidence that this second change improved final performance.</p>',
      '<p>For static PA, we also corrected the initial potential, zeroed the terminal potential, and fixed the local-update switch for a full freeze. The individual controls are in author_direct_comparison_20261120 in the archive, and some of their intervals span zero. The combined repair improved static PA substantially, with each boundary change’s contribution still unresolved.</p>',
      '<p class="note">The failure to reproduce the reported static speedup has additional unresolved causes. The original static pheromone file is absent from the public repository, and the paper and script differ on the goal position, reward, and shaping formula. We regenerated the prior and tested several mature priors, matched tile coding, and paper-text and formula variants. These controls did not recover the reported speedup or identify each discrepancy’s contribution.</p>',
      '<img src="repair_evidence.png" alt="Training and final policy returns before and after the eligibility-trace repair">',
      '<p><small>The left panel shows the 10-episode rolling mean of training return. The right panel shows the final frozen policy’s original return, with approximate 95% intervals across seeds.</small></p>',
      '<p>The policy can produce occasional successes while Q is being updated. Independent evaluation of the frozen policies showed that most runs of the released implementation still failed.</p>',
      '<h2>3. Replication and comparison with the paper</h2>',
      '<p>In the author’s analysis script, ABS averages each run’s shortest recorded training trajectory. SARSA and PA record actual steps minus one. AIBS averages the zero-based index of the first episode to set that record. Lower is better for both metrics. AIBS tracks each run’s own best trajectory, so a later improvement can increase AIBS even if it finds a shorter route.</p>',
      table(['Source and method','ABS ↓','AIBS ↓','Final frozen policy original return ↑'],paperrows),
      '<p>Repaired static PA achieved ABS=100.33, compared with the paper’s static mean of 101.4, and improved final return in our replication. Its AIBS was 115.3 versus the paper’s 75. The paper gives no directly comparable final greedy return. Repaired plain SARSA achieved ABS=99.79, so the data do not isolate a pheromone benefit for ABS.</p>',
      '<p>This is a descriptive comparison across different conditions. The paper’s uncertainty reporting differs from the public plotting script, and its per-seed data were unavailable. We report no cross-study p-value or hardware-dependent timing comparison. Our static ABS of 100.33 corresponds to 101.33 physical steps. The original table’s indexing cannot be rechecked, so the apparent difference of about one step offers limited evidence.</p>',
      '<p>These runs used historical Gym with 200 full student episodes capped at 1,000 steps each. A fixed independent HA teacher supplied the static prior at a cost of 1,000 episodes and 111,259 interactions. This comparison conditions on the learned prior and reports its cost separately from the later total-budget experiments.</p>',
      '<h2>4. Return calibration and local mixing</h2>',
      '<p><b>Hypothesis.</b> Pheromone concentration reflects both visitation and trajectory quality. Using concentration directly or allowing online memory to replace early experience can give unstable guidance. We normalize return-weighted trajectory memory into a state-value signal, retain an early static memory, and weight the dynamic component according to the number of new trajectories observed at each state.</p>',
      '''<pre>For a successful trajectory k with original rewards r and length T_k:
G_t = r_t + γr_(t+1) + …, q_k = 1/T_k
Count each state bin once per trajectory, using G_t at the last visit.
W(s) ← .99 W(s) + q_k
M(s) ← .99 M(s) + q_k G_t
V_ant(s) = M(s)/W(s), with a default of −200 if there are no successful samples.
Φ_static(s) = .1 V_offline(s)
Φ_online(s) = .1 V_online(s)
β(s) = .5 n_new(s)/(n_new(s)+5)
Φ(s) = (1−β(s)) Φ_static(s) + β(s) Φ_online(s)
F_t = γ Φ(s_(t+1)) − Φ(s_t), r_shaped = r_original + F_t</pre>''',
      '<p>The first 25% of the interaction budget uses unshaped training through the end of a full episode. All methods share this prefix and keep their learned Q values. Early memory is then frozen, and online memory receives new successful trajectories. Repeated reinforcement of a historical best trajectory supplies no new evidence. The potential is published every ten complete episodes and held fixed within each episode, with zero terminal potential. MountainCar uses a 30×30 state grid. Grid tasks use their actual cells. The method uses neither shortest-path labels nor evaluation trajectories.</p>',
      '<p>β(s) is a heuristic local gate based on the amount of evidence. Trajectory weighting, evaporation, Monte Carlo returns, PBRS, and static-dynamic mixing have precedents. The contribution is the specific combination, diagnosis, and evaluation of these components.</p>',
      '<p>The estimate is conditional on successful trajectories, uses quality weights, and takes the last visit. It is a heuristic for state value. The default −200, scale .1, maximum mixing weight .5, and count constant 5 were fixed before screening. Their systematic sensitivity remains open. Returns are computed after the actual trajectory ends using rewards already observed.</p>',
      '<p>We also tested a version that clips each potential update to magnitude 1. Its screened MountainCar return was −272.01, versus −164.15 without clipping. The screening set therefore selected the unclipped method before independent confirmation. All variants and negative results are preserved.</p>',
      '<p>The method combines ant-inspired trajectory-quality weighting with PBRS. Old information influences later trajectories indirectly through shaped Q values. The method uses only actual trajectories and adds no ACO term to action selection. Raw-pheromone controls still call the author’s global update and use the original local update formula.</p>',
      '<p>For a fixed published state potential, a full episode satisfies ΣγᵗF_t=−Φ(s₀). The code checks the identity every episode. Updating the potential between episodes aims to improve learning under a finite budget. The identity does not establish convergence or acceleration for SARSA with linear approximation and a fixed learning rate.</p>',
      '<h2>5. Matched tasks, methods, budgets, and results</h2>',
      table(['Task','Main challenge','Training interactions per method','Episode limit','Independent confirmation seeds'],[
          ['MountainCar','Continuous position and velocity. The car first moves away from the goal to build momentum.',60000,1000,80],
          ['U-detour','The route initially leads away from the goal and goes around a barrier.',30000,200,30],
          ['Four rooms','Walls and narrow doors test whether local experience generalizes.',30000,200,30],
          ['Slippery four rooms','The four-room layout with action slip probability .15.',30000,200,30]]),
      '<p>All shaping comparisons use the same repaired True Online SARSA, action-specific tile coding from the author, learning rate, and exploration rate ε=.025. MountainCar uses γ=1, grids γ=.99, and all use λ=.9. Offline memory collection counts toward the total budget. The warm-up trajectory hashes agree across methods for each seed. Evaluation provides no training updates and uses the same budget across methods. The outcomes describe performance at a fixed training budget.</p>',
      '<p>Final confirmation evaluates the frozen greedy policy on 20 fixed MountainCar starting positions, 20 episodes in the slippery task, and one fixed start per deterministic grid. We average evaluation episodes for each training seed and then average across seeds. Higher returns are better. Each step carries a penalty, and full timeouts yield −1000 on MountainCar or −200 on grids.</p>']
    methodorder=list(NAMES)
    for key,z in ss.items():
        parts.append('<h3>'+TASKS[key]+' — final original return and learning curves</h3>')
        rr=[]
        for m in methodorder:
            if m not in z:continue
            v=z[m];rr.append([NAMES[m],v['final_return']['n'],val(v['final_return']['mean']),val(v['final_return']['sd']),
                f"{100*v['success']['mean']:.1f}%",val(v['auc']['mean']),val(v['final_discounted_return']['mean'])])
        parts.append(table(['Method','Seeds','Final mean ↑','SD across seeds','Success ↑','Learning curve AUC ↑','Original discounted return ↑'],rr))
    parts+=['<p>AUC integrates the checkpoint original evaluation returns over training interactions and divides by the budget. Higher is better within a task. It describes the full learning curve. Reward scales and episode limits differ across tasks, so AUC is reported for each task. The offline archive retains complete curves, individual run records, and models.</p>',
      '<img src="confirm_mc/learning_curves.png" alt="MountainCar confirmation learning curves"><img src="confirm_grids/learning_curves.png" alt="Confirmation learning curves for three grid tasks">',
      '<h3>Primary comparisons against the components</h3>',
      '<p>The table reports paired mean differences (candidate minus control) with 95% bootstrap intervals. Paired sign-flip tests cover five controls in each of four tasks, with Holm correction across all 20 comparisons. Positive differences favor the proposed method. Statistical decisions use the adjusted p-values.</p>',
      table(['Task','Control','Paired original return difference [95% interval]','Holm p','Result'],[[TASKS[t['scenario']],NAMES[t['b']],ci(t),f"{t['p_holm']:.4f}",decision(t)] for t in tests]),
      f'<p>Of the 20 primary comparisons, {len(pp)} detected improvements and {len(nn)} detected declines. A comparison with no detectable difference leaves equivalence open. The results define the evidence against the static, dynamic, and SARSA controls.</p>',
      '<h3>Secondary comparisons for a simple raw-pheromone mix</h3>']
    secondary=c.get('secondary_tests',[])
    parts.append(table(['Task','Control','Fixed 50/50 mix minus control [95% interval]','Eight-test Holm p','Result'],[[TASKS[t['scenario']],NAMES[t['b']],ci(t),f"{t['p_holm']:.4f}",decision(t)] for t in secondary]))
    parts+=['<p>These prespecified secondary tests form their own family. Their comparisons against static and dynamic raw pheromone complement the results for the main candidate and plain SARSA.</p>',
      '<h3>Exploratory comparisons against raw pheromone concentration</h3>',
      '<p>These eight explanatory comparisons were added after the primary results. They reuse the fixed confirmation cohort, with candidate parameters unchanged, and receive their own Holm correction. The prespecified primary family had zero detected improvements.</p>',
      table(['Task','Raw-pheromone control','Candidate minus control [95% interval]','Exploratory Holm p','Result'],[[TASKS[t['scenario']],NAMES[t['b']],ci(t),f"{t['p_holm']:.4f}",decision(t)] for t in c['posthoc_raw_controls']]),
      '<p>All six raw-concentration contrasts on the grid tasks favored the proposed method. Its final means were −17.00 on U-detour, −15.67 on four rooms, and −20.32 on slippery four rooms. Static raw pheromone scored −55.67, −47.23, and −38.86. Dynamic raw pheromone scored −43.73, −77.60, and −42.49. The three tasks show a benefit over the raw components. The calibrated static and dynamic methods also performed well, leaving the contribution of mixing unresolved.</p>',
      '<p>On MountainCar, the candidate averaged −202.74, calibrated static −247.71, calibrated dynamic −303.62, fixed mixing −251.24, and plain SARSA −240.13. Velocity alone yielded −214.00. The difference from calibrated dynamic was +100.88, with an individual 95% interval of [30.42, 173.92] and 20-test adjusted p=.124. The interval against plain SARSA spanned zero. A separate exploratory family of 20 learning-curve AUC tests yielded no adjusted evidence of a speedup.</p>',
      '<h3>Stronger controls with matched history and update limits</h3>',
      '<p>The main dynamic potential uses only later trajectories while Q retains learning from the full run. Added controls retain all early trajectories in the dynamic estimate, retain all trajectories in an unweighted Monte Carlo estimate, and remove clipping from dynamic, Monte Carlo, and fixed mixing to match the proposed method. These post hoc controls keep the candidate and its settings fixed. Their 20 comparisons form one exploratory family.</p>',
      table(['Task','Stronger control','Candidate minus control [95% interval]','Exploratory 20-test Holm p','Result'],[[TASKS[t['scenario']],NAMES[t['b']],ci(t),f"{t['p_holm']:.4f}",decision(t)] for t in c.get('strong_control_tests',[])]),
      '<p><b>Retaining early experience narrowed the MountainCar gap.</b> Dynamic calibration with all experience averaged −208.01, or −209.75 without clipping, near the candidate’s −202.74. Unweighted Monte Carlo with all experience and no clipping averaged −195.59. None of the 20 additional tests detected a candidate advantage. Most of the roughly 100-point difference from later-only dynamic memory disappeared when early experience was retained. That suggests a role for memory retention while leaving the causal contributions of individual components open.</p>',
      '<p>The repaired learner with calibrated potentials improved on raw concentration in the grids. The results provide no consistent additional benefit of the proposed mix over calibrated components, plain Monte Carlo, or plain SARSA, and do not establish a need for quality weighting or local gating.</p>',
      '<h2>6. What the code and controls tell us about each component</h2>',
      '<p>The trace reset has the strongest causal evidence. One change substantially and reproducibly improved plain SARSA, which uses no pheromone. Shaping effects are harder to isolate after standardizing the learner, suggesting that numerical issues may have obscured the earlier comparisons.</p>',
      '<p>Local updates, global evaporation, and repeated best-trajectory deposition make raw concentration a different quantity from remaining original return. Normalization by accumulated weight and deduplication within each trajectory prevent a repeated visit from directly increasing the count. Predictive quality and policy performance still require evidence. The current policy influences online trajectories, so per-trajectory counts do not make the samples independent and identically distributed.</p>',
      '<p>Mixing may alleviate a weak information source or dilute noise. Return calibration, state representation, local weighting, and publication timing all changed, so the combined result cannot identify every component’s contribution. Static, dynamic, fixed mixing, unweighted Monte Carlo, and clipping controls narrow the interpretation. These comparisons have yet to show an additional effect of the gate over fixed mixing.</p>',
      '<p>Comparable or stronger unweighted Monte Carlo results would point to actual trajectories and normalization as influential factors. A fixed mix might help one task while yielding little benefit on another. Evidence must identify the contribution of ant-inspired quality weights independently of the Monte Carlo estimate.</p>',
      '<p>TD already propagates value across many steps and can learn long-run returns in an MDP. This study tests information quality and update schedules under finite budgets.</p>',
      '<h2>7. Related work and additional comparisons</h2>',
      table(['Study','Reported result or theorem','Comparison or implication for this project'],[
       ['Bromuri 2019','Table 7 static ABS 101.4 and AIBS 75. Dynamic ABS 102.2 and AIBS 89.','Use the author code and regenerated priors, add repair controls, and evaluate the final policy independently.'],
       ['Devlin & Kudenko 2012','In a single-agent maze, 100 runs of 1,000 episodes could reach the 41-step optimum. Their random dynamic potential learned more slowly.','Dynamic PBRS can preserve policy ordering. Learning speed depends on the chosen potential.'],
       ['Grześ 2017','A finite episode’s terminal potential can affect goal preferences.','At γ=.99, recreating the example gives 990 and 109.9 with the wrong terminal boundary. Setting it to zero restores 0 and 100.'],
       ['Wiewiora 2003','Fixed state PBRS and suitable Q initialization are equivalent under stated conditions.','A 5,000-step tabular check agrees in action choices, with maximum coordinate error 5.33e-15. Dynamic linear approximation is outside this check.'],
       ['Müller & Kudenko 2025','MountainCar DQN uses 250,000 steps and ten runs with an exponential velocity potential. Reward shift b=1 performed best and b=0 next. The other settings and the unshaped control did not converge within the budget.','We tested linear velocity, velocity + 1, and Manhattan potentials with our common learner. This evaluates related heuristics under a different protocol.']]),
      '<p>The 2025 study uses a potential shift Φ_b=Φ+b/(γ−1), an exponential base of 32, γ=.99, and a 200-step cap. Our linear velocity + 1 control uses γ=1 and a 1,000-step cap. The two offsets have different definitions. These comparisons motivate tests of heuristics and reward scale under matched conditions. The 2012 multi-agent findings differ from its single-agent results, which apply to the studied maze.</p>',
      '<p>Preserving the original objective is a foundation for PBRS. Constructing, normalizing, and updating a useful potential under finite training still requires experimental evidence. The project contributes a reproducible source diagnosis and tests a specific mechanism. Claims about outperforming individual calibrated methods depend on the independent confirmation.</p>',
      '<h2>8. Findings for the project report</h2>',
      '<p>We began with the 2019 ant-inspired shaping method. Static shaping did not reproduce the reported earlier training record, and best training trajectories and final policies told different stories. A source audit and a minimal intervention showed that carrying eligibility traces across episodes contributed to final policy instability. Resetting the traces substantially improved original return and success over 100 seeds.</p>',
      '<p>On the repaired common learner, we then tested information from pheromone separately from the learner repair. The proposed method weights memory by actual trajectory returns, retains early static experience, and mixes in dynamic evidence locally. Disjoint screening and confirmation seeds, several tasks, shared interaction budgets, and evaluation on the original reward support comparisons with the components.</p>',
      '<p>'+headline+'The primary and secondary tables specify the conditions. The repaired implementation had a lower mean shortest-trajectory record in our descriptive comparison with the paper. Its best record occurred later than the paper’s static AIBS. The evidence supports greater reproducibility and final policy stability, with task-dependent benefits from experience-based potentials.</p>',
      '<p class="note">The original folders retain negative outcomes from earlier experiments on fixed mixing, global return trend adaptation, and clipping. The confirmation cohort remains fixed for the reported evaluation.</p>',
      '<h2>9. Files, verification, and sources</h2>',
      '''<pre>study.py                  Numerical core, repair controls, methods, and common evaluation
study_v1.py               Screening version with a small float-buffer fix
../02_source_audit/direct_reset.py  Original learn() with traces reset each episode
test_study.py             Independent checks of formulas, counts, and environments
PROTOCOL.txt / SELECTION.json   Protocol and selection locked before confirmation
../02_source_audit/repair/ and direct_reset/  Records and models for 500 repair runs
discovery/                All eight-seed screens, including negative results
confirm_mc/               Independent confirmation with 80 seeds
confirm_grids/            Independent confirmation with 30 seeds per grid task
strong_*/ and unbounded_*/  Controls retaining all history and matching update limits
AUDIT.json                Verified run counts, budgets, finite models, and source digests
analysis.json             Means, intervals, permutation tests, and Holm comparisons
literature_checks.py / .json  Numerical checks of examples from the literature
literature.json           Paper links, code links, and comparison conditions
evidence_tables.csv       Final result tables for reuse
source_manifest.json      Source and protocol digests

python -m unittest discover -s workspace/03_controlled_study -p test_study.py -v
python workspace/03_controlled_study/literature_checks.py
python run.py analyze controlled
python paper/controlled_report.py

Use a fresh --out directory when retraining.
Dependencies: Python 3.13, NumPy 2.1, SciPy 1.15, Numba 0.61, Matplotlib 3.10, and six.</pre>''',
      '<p>The archive includes the author compatibility layer and course environment. workspace/02_source_audit/upstream_author holds the original author files. workspace/02_source_audit/paper_author holds the runnable compatibility copy. The project generated its own models and pheromone priors.</p>',
      '<ul>']
    for x in lit:parts.append('<li><a href="'+esc(x['url'])+'">'+esc(str(x['year'])+' · '+x['title'])+'</a></li>')
    parts+=['<li><a href="https://github.com/SB-BISS/RLACOSarsaLambda/tree/95786b39b9ee8c5e004e71ccfa790304cbb3f684">Author repository at the pinned revision</a></li></ul></main></html>']
    text='\n'.join(parts);(HERE/'results/research_summary.html').write_text(text,encoding='utf8')
    body=text.split('<main>',1)[1]
    plain=re.sub('<[^>]+>',' ',re.sub('</(?:p|h1|h2|h3|tr|pre|li)>','\n',body))
    lines=html.unescape(plain).strip().splitlines()
    (HERE/'results/research_summary.txt').write_text('\n'.join(line.rstrip() for line in lines)+'\n',encoding='utf8')
    with (HERE/'results/evidence_tables.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['scenario','method','n','final_original_return','sd','success','auc','discounted_return'])
        for k,z in ss.items():
            for m,v in z.items():w.writerow([k,m,v['final_return']['n'],v['final_return']['mean'],v['final_return']['sd'],v['success']['mean'],v['auc']['mean'],v['final_discounted_return']['mean']])
    (HERE/'provenance/source_manifest.json').write_text(json.dumps({str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))+sorted(HERE.glob('*.txt'))+sorted(HERE.glob('SELECTION.json'))},indent=2),encoding='utf8')
    print(json.dumps(dict(new_training_runs=nnew,new_training_steps=stepsnew,primary_positive=len(pp),primary_negative=len(nn)),indent=2))

if __name__=='__main__':main()
