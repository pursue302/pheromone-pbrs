# Pheromone potentials for navigation and control

**CS4620J Reinforcement Learning · Final project · Version 2**

We built a state potential from successful trajectories and tested two uses for it. During training, potential differences shape the reward. During planning, the controller uses the potential to rank predicted action outcomes. On AntMaze Medium, with the same SARSA controller and eight paired seeds, planning alone reached the far goal in **48/48** trials, unshaped control in **25/48**, training shaping alone in **7/48**, and both together in **32/48**.

**What carries over?** Planning guidance remained effective after removing the start of the demonstrations and under one change in friction. On unfamiliar AntMaze starts, spatial guidance reached 167/272, unshaped control 199/272, and a separate goal-distance and posture control 271/272. On robotic Push, the corrected comparison found no clear advantage over distance ranking. A practical check before transferring a potential is whether it assigns distinct, supported values to the actions the controller actually considers.

[Read the illustrated essay](paper/revised.pdf) · [LaTeX source](paper/revised.tex) · [Version 2 results and scripts](experiments/placement_v2) · [Original version on main](https://github.com/pursue302/pheromone-pbrs/tree/main)

## What we implemented and tested

| Research step | Work and evidence |
|---|---|
| Establish a reliable baseline | Solved a goal-preservation diagnostic and audited the released MountainCar SARSA implementation. Across 100 paired seeds, resetting eligibility traces raised final success from 13.8% to 99.8%. This isolates an implementation effect. [Source audit](workspace/02_source_audit/) |
| Test the potential constructor | Built static, online and adaptive memories and compared them with raw pheromone, state-only and full-history controls in grids and MountainCar. In U-detour, adaptive memory improved mean original return to −17.10 versus −46.45 for raw static memory. Stronger controls narrowed the gain. [Controlled study](workspace/03_controlled_study/) · [Independent validation](workspace/04_navigation_validation/) |
| Move to continuous control | Compared learning curves and start-specific outcomes in PointMaze. In AntMaze, held the controller and rollout budget fixed while varying where the potential entered. Separate fixed-start evaluations reached 91/96 on both Medium and Large with planning guidance. [PointMaze](workspace/05_pointmaze_medium/) · [AntMaze](workspace/06_antmaze/) |
| Test the limits of the AntMaze result | Rebuilt the field after truncating demonstrations, then tested memory variants under reduced friction. Static guidance alone retained 34/36 successes under the friction change, leaving limited room to measure an adaptive advantage. [Per-seed follow-up records](experiments/placement_v2/antmaze/) |
| Audit transfer to robotic manipulation | Replayed candidate actions from restored simulator states, checked candidate order and zero-weight equivalence, and compared three controllers on 20 matched Push starts. The final evaluation used the same noisy expert across arms. A matched SAC training-versus-planning experiment remains open. [Push evaluators and records](experiments/placement_v2/push/) |

## Workspace layout

| Directory under `workspace/` | Contents |
| --- | --- |
| `01_goal_preservation/` | Exact planning diagnostic and its expected results. |
| `02_source_audit/` | Upstream source, MountainCar replication and eligibility-trace repair experiments. |
| `03_controlled_study/` | Return-Gate development, four-task comparisons and memory controls. |
| `04_navigation_validation/` | Independent navigation validation, analysis and paper production. |
| [`05_pointmaze_medium/`](workspace/05_pointmaze_medium/README.md) | MuJoCo PointMaze Medium experiment, reproduction commands, and results. |
| [`06_antmaze/`](workspace/06_antmaze/README.md) | AntMaze Medium and Large experiments on planning-time and training-only pheromone shaping, with transfer to generated layouts. |
| `environments/` | Course GridWorld, navigation wrappers and historical MountainCar dynamics. |
| `policies/` | Shared SARSA updates, action selection, evaluation and compatible author policies. |

Use `python run.py list` for experiment configurations. The released report is in `paper/report.pdf`. The AntMaze study has its own protocol, results, and reproduction commands in workspace experiment 06. Original provenance records refer to the layout in the offline evidence archive.

## Abstract

We initially used pheromone potentials to shape training rewards. From MountainCar to grid navigation and continuous maze control, the gains were uneven: deterministic navigation improved over raw pheromone controls, but stronger baselines narrowed the advantage and adaptive mixing did not consistently help. We therefore reconsidered where trajectory experience enters the controller. On AntMaze Medium, with the same SARSA controller and eight paired seeds, unshaped control reached the far goal in 25/48 trials, training-only shaping in 7/48, and decision-time guidance in 48/48. In a separate fixed-start study, using a potential to rank simulated actions raised success from 34/96 to 91/96 on Medium and from 27/96 to 91/96 on Large. Gains depended on demonstration coverage, and posture alone was competitive.

## Introduction

A successful route can teach a controller how to approach the next turn. We ask how to encode this experience, where to use it, and how far it transfers. We first establish the behavior of trajectory-return potentials in simpler tasks, then test these questions in eight-actuator AntMaze.
Reward shaping offers additional feedback during reinforcement learning (RL), but its practical purpose is to improve performance on the original task. A high shaped return can instead reflect repeated collection of an auxiliary bonus. Potential-based reward shaping (PBRS) addresses objective preservation through a discounted potential difference (Ng et al., 1999); it does not make an arbitrary heuristic informative or guarantee faster finite-budget learning.

Automatically constructing potentials from experience is therefore an important design problem. Pheromone-inspired methods summarize trajectories through deposition and evaporation. Bromuri's released framework combines such heuristics with approximated SARSA and also examines their use for reward shaping (Bromuri, 2019). A concentration score, however, is not an estimate of remaining task return. Its magnitude can reflect visitation, repeated reinforcement of earlier paths, and the representation used to compare actions.

Our first hypothesis concerned the content of the potential: could quality-weighted remaining return and a locally weighted mixture of frozen and online memory improve on pheromone concentration? The experiments below progressively challenged that hypothesis. Resetting eligibility traces explained much of the MountainCar recovery. In navigation, better representation helped against raw pheromone baselines, but mixing seldom established a distinct advantage.

Continuous control exposed a further limitation. In our earlier U-Maze experiment, four SAC variants including the sparse baseline each finished with zero successes in 48 evaluations at each of the middle and far starts. That floor could reflect difficulty controlling the ant as well as difficulty using the potential. We therefore gave all comparison arms the same waypoint controller and physical lookahead, and asked a different question: could the very signal that was difficult to absorb through reward updates help discriminate between immediately available actions?

This design separates two changes. The shared planner made the task tractable for the baseline. Within that controller we compared training-reward shaping with scoring candidate endpoints at decision time. We then tested whether a waypoint-relative representation could reuse short demonstrations on a longer route and examined where spatial guidance broke down.

## Background and Related Work

### Original return and PBRS

For a capped episode of length $`T`$, define

$$
G_r=\sum_{t=0}^{T-1}\gamma^t r_t,\qquad
 F_t=\gamma\Phi(s_{t+1})-\Phi(s_t).
\qquad \text{(1)}
$$

The learner receives $`r_t+F_t`$; evaluation uses $`r_t`$ alone. For a fixed state potential during the episode,

$$
\sum_{t=0}^{T-1}\gamma^tF_t=-\Phi(s_0)+\gamma^T\Phi(s_T).
\qquad \text{(2)}
$$

Setting the episode’s terminal potential to zero removes the endpoint term. This boundary includes the time limit in our explicitly capped objective. It is different from treating a time limit as a continuation of an infinite-horizon task. Episodic boundary handling is consequential [\[6\]](#ref-grzes2017).

We publish potentials between episodes and freeze them inside an episode. Equation (2) then describes the episode conditional on its published potential. It is not a convergence proof for adaptive potentials, fixed learning rates, or linear function approximation. Dynamic PBRS has its own time-indexed formulation [\[4\]](#ref-devlin2012); dynamic change alone is not a reason that shaping must fail.

### Relationship to existing methods

Fixed state PBRS is closely related to suitable Q-value initialization under the conditions analyzed by Wiewiora [\[2\]](#ref-wiewiora2003). Consequently, a useful effect need not reflect additional task information at every step. The baseline’s initialization, representation, and information access all matter. State–action advice requires additional care in action-value interpretation [\[3\]](#ref-advice2003); an action-dependent score cannot automatically inherit the argument for a state-only offset.

Bromuri [\[7\]](#ref-bromuri2019) reports earlier discovery of the best training trajectory with a static pheromone potential, while its dynamic shaping extension is less beneficial. We examine the released implementation and regenerate the unavailable static prior. We do not reproduce an original pretrained artifact. Our source-style raw controls preserve the deposition formulas on a common repaired learner; they are distinct from the exact-source audit and from all possible principled state–action advice algorithms.

Müller and Kudenko [\[8\]](#ref-muller2025) studies how potential scale and shift interact with rewards and initial Q-values. Its MountainCar experiments use DQN, $`\gamma=0.99`$, a 200-step cap, and exponential velocity potentials. We transfer only simple velocity heuristics into our SARSA setting. In particular, adding one to a linear velocity potential is not that paper’s reward-bias parameter, whose potential shift is $`b/(\gamma-1)`$. Cross-paper raw scores are not a common-protocol ranking.

Prior work already compares advice at reward-update and action-selection time. Knox and Stone compared ways to integrate a learned human-feedback signal, including reward shaping and direct action biasing ([Knox and Stone, 2011](#ref-knox)). Behboudian and colleagues studied explicit policy guidance and the conditions needed for policy invariance ([Behboudian et al., 2022](#ref-explicit)). Bromuri is the closest pheromone precedent: its heuristic can influence action selection directly, and its MountainCar study also tests static and dynamic pheromone reward shaping ([Bromuri, 2019](#ref-bromuri2019)). These precedents motivate a narrower hypothesis: under a fixed lookahead budget, a trajectory potential can rank simulated endpoints usefully even when SARSA fails to exploit it through training rewards alone.

## Trajectory-Return Potentials

### A trajectory-level memory

A successful real trajectory $`k`$ contains rewards $`r_{k,t}`$ and length $`T_k`$. Its remaining discounted return is

$$
G_{k,t}=\sum_{j=t}^{T_k-1}\gamma^{j-t}r_{k,j},
 \qquad q_k=T_k^{-1}.
\qquad \text{(3)}
$$

For state bin $`s`$, let $`t_k(s)`$ be its last visit in that trajectory. At each successful episode, both memory arrays evaporate by $`\rho=0.99`$. For every distinct visited bin, we then add

$$
\begin{aligned}
W(s)&\leftarrow W(s)+q_k,\\
 M(s)&\leftarrow M(s)+q_k G_{k,t_k(s)}.
\end{aligned}
\qquad \text{(4)}
$$

The value hint is $`\widehat V(s)=M(s)/W(s)`$ when $`W(s)\gt 0`$; an unseen bin receives the fixed reference value $`-200`$. Repeated visits in one trajectory do not create multiple evidence counts. Failed trajectories still update SARSA through their real rewards, but do not reinforce this success-conditioned memory. In the unweighted Monte Carlo (MC) control, $`q_k=1`$.

The ratio gives the hint an empirical return scale, rather than making its magnitude grow directly with the number of deposits. It does not remove behavior-policy selection bias. Last visits, success conditioning, quality weighting, and state aggregation also prevent interpreting it as an unbiased $`V^\pi`$ or an already-known $`V^*`$. The reference value is a design choice, not a theoretically derived bound.

### Retained and online experience

All methods first use unshaped rewards for 25% of the interaction budget, rounded up to a complete episode. We retain the learned Q-values. A frozen memory $`A`$ is copied at that boundary, and a separate online memory $`D`$ receives subsequent successful trajectories. Their state potentials are

$$
\Phi_A(s)=c\widehat V_A(s),\qquad
 \Phi_D(s)=c\widehat V_D(s),\qquad c=0.1.
\qquad \text{(5)}
$$

If $`n_D(s)`$ counts distinct new successful trajectories visiting $`s`$, the selected mixture is

$$
\begin{aligned}
b(s)&=b_{\max}\frac{n_D(s)}{n_D(s)+\kappa},\\
 \Phi(s)&=(1-b(s))\Phi_A(s)+b(s)\Phi_D(s),
\end{aligned}
\qquad \text{(6)}
$$

with $`b_{\max}=0.5`$ and $`\kappa=5`$. A state without new evidence retains its anchor. These are heuristic gates, not statistical confidence bounds: trajectories are policy-dependent and their counts need not represent independent, identically distributed samples.

After initialization, a new potential is published every ten completed episodes. The selected version does not clip publication amplitude. The initial study also tests a unit-change limit and a fixed 50/50 mixture. Parameters were fixed before fresh validation; the validation additionally tests $`c\in\{0.03,0.1,0.3\}`$ without selecting a winner afterward.

![Navigation conditions](paper/figures/navigation_maps.png)

**Figure 1.** Navigation conditions. S is the fixed start and G the goal. U-detour requires moving away from the goal before escaping the obstacle. Four rooms requires crossing narrow doorways. Slippery rooms uses the same layout with transition slip probability 0.15. Each condition uses one fixed layout; new seeds test reproducibility, not transfer to unseen maps.

### Interaction and publication

At an episode’s start we reset eligibility traces and obtain its actual initial potential. At each transition, we compute Equation (1), take the on-policy True Online SARSA update [\[5\]](#ref-seijen2014), and retain the potential used at arrival. True termination or the specified horizon uses zero future Q and zero terminal potential. At completion, real rewards update the appropriate memory, and publication may occur for the next episode. Every completed episode is checked against Equation (2).

All episodes, including the warm-up, count against the interaction budget. The memory does not use evaluation trajectories, transition-model planning, or hidden shortest-route information. MountainCar uses $`30\times30`$ bins; navigation uses grid cells. Q approximation retains the released action-specific tile geometry, ten tilings, and its bias feature.

## Experimental Design

### Tasks and budgets

Figure 1 shows the three navigation conditions. Every non-goal transition returns $`-1`$ and entering the goal returns zero; the episode cap is 200 and $`\gamma=0.99`$. A timeout returns $`-200`$. Each navigation run receives 30,000 real interactions.

MountainCar uses the historical Gym dynamics [\[10\]](#ref-gymcode), goal position $`x\geq 0.5`$, reward $`-1`$ on every transition, a 1,000-step cap, and $`\gamma=1`$. Each matched-budget run receives 60,000 interactions. This task tests momentum-dependent behavior with continuous observations; the goal and reward differ from some textual descriptions of the original paper, so we do not claim an exact match to every reported condition.

The common learner has $`\lambda=0.9`$, constant $`\epsilon=0.025`$, and step size $`0.1/10`$ in navigation or $`0.5/10`$ in MountainCar. The exact-source audit instead retains the released exploration schedule, multiplying $`\epsilon`$ by $`0.99`$ at every step, and runs 200 complete episodes. These protocols answer different questions and are not pooled.

### Cohorts and baseline definitions

**Source audit.** We use 100 paired seeds, 20000–20099. The minimal intervention clears traces immediately before calling the released, complete `learn()` method. The static prior is regenerated by an independent teacher with 1,000 episodes and 111,259 interactions; the same fixed prior is reused across students. Its cost is disclosed separately. These are conditional transfer comparisons, not equal-total-budget demonstrations against cold-start SARSA.

**Initial controlled study.** Eight discovery seeds, 30000–30007, select the existing unbounded Return-Gate configuration. Independent confirmation uses 80 MountainCar seeds and 30 seeds per navigation condition, starting at 31000. Further controls retain all early experience and match update amplitudes. These additional controls and comparisons are labeled supplementary; they do not replace the original failed mixing-superiority hypothesis.

**Fresh validation.** Based on the preceding diagnostic findings, we freeze ten methods and a new protocol before running seeds 40000–40019, 20 per navigation condition. This adds 600 runs and 18 million interactions. The method and hyperparameters are not retuned on this cohort. Identical warm-up trajectory hashes are verified across all methods and strengths.

The principal methods are:

-   **SARSA**: no shaping, same learner and total budget.

-   **Raw-S / Raw-D**: released-style action-dependent pheromone scores, frozen after warm-up or updated using the original local/global rules.

-   **Return-S**: the calibrated early state potential, frozen after warm-up.

-   **Return-Gate**: Equation (6), our selected combination.

-   **Return-D (all)**: a calibrated dynamic memory retaining *all* early and later samples. **MC (all)** uses the same full-history construction without quality weights. Both have unrestricted publication amplitude.

The initial online-only dynamic control intentionally starts its potential memory from post-warm-up trajectories; Q is retained. It is weaker than a dynamic estimator retaining all data, and is never presented as the only dynamic baseline.

Fresh representation controls add State-S, the action-average of frozen raw scores, and Matched-S, an affine transformation of that state score. The latter matches the mean and standard deviation of the calibrated anchor on successfully observed warm-up states only. It does not fit each state’s return target. Both freeze after warm-up. They test whether eliminating action dependence or a simple scale/offset adjustment is already sufficient to explain the observed improvement.

### Evaluation and statistical protocol

We freeze Q and use greedy actions with deterministic first-index tie breaking. MountainCar is evaluated at 20 fixed starts uniformly spaced over $`[-0.6,-0.4]`$ with zero initial velocity. Slippery rooms uses 20 evaluation episodes per trained seed; deterministic navigation uses its single fixed start. Success means reaching the goal, including on the final permitted transition. Evaluations do not update any memory.

Tables report mean original undiscounted capped return and between-training-seed standard deviation. We also retain original discounted return and learning-curve area under the curve (AUC), defined as the trapezoidal integral of original evaluation return over interactions divided by the budget. Theory and the exact goal diagnostic refer to $`G_r`$ in Equation (1); undiscounted and discounted metrics are not conflated. Larger values are better for both return metrics.

The unit of analysis is a trained seed, not an evaluation episode. We use 20,000 paired bootstrap resamples for descriptive 95% intervals and 20,000 random sign flips for two-sided paired tests. The fresh primary family contains six comparisons of Return-Gate against Raw-S/Raw-D across three conditions, adjusted jointly by Holm at $`0.05`$. A 15-test secondary family compares state-score, static-return, MC and SARSA controls; a six-test family examines the two alternative strengths. The earlier study’s 20 primary tests, its post-hoc comparisons, and these new families are distinguished throughout.

## Results

### A goal-preservation diagnostic

We first isolate objective alignment from learning. A fully known $`5\times7`$ grid has a sparse $`+1`$ goal reward, a 40-step horizon, and $`\gamma=0.99`$. A deliberately tempting feature is $`h(s)=1`$ at bonus cell B and zero elsewhere. Exact finite-horizon dynamic programming optimizes either a naive arrival bonus $`\beta h(s')`$ or the PBRS difference $`\beta(\gamma h(s')-h(s))`$, using zero potential at the goal and horizon.

![Exact goal-preservation diagnostic](paper/figures/goal_preservation.png)

**Figure 2.** Exact goal-preservation diagnostic, not a sampled learning experiment. (a) A repeatable feature at B creates a tempting reward. Blue shows a shortest goal route. (b) An agent optimizing naive bonus rewards delays the goal at $`\beta=0.01`$–$`0.1`$, reducing original discounted return from 0.914 to 0.676; at $`\beta\geq 0.3`$ it never reaches the goal within the horizon. Correctly bounded PBRS preserves the original optimum at every tested strength.

Without shaping, the optimal goal route takes ten steps and returns $`\gamma^9=0.9135`$. Naive shaping makes prolonged bonus collection optimal, and eventually makes abandoning the goal optimal. PBRS preserves the original optimal return at all nine tested strengths, including zero (Figure 2). The maximum full-value identity error is $`1.22\times10^{-15}`$. This checks the safeguard’s objective accounting. It neither demonstrates our learned potential’s accuracy nor establishes a sample-efficiency advantage.

### Implementation repair

The released TrueOnline branch carries eligibility traces between episodes, while resetting other episode-level variables. Calling the same released learning method after clearing traces raises final MountainCar success from 13.8% to 99.8% and mean original return from $`-885.86`$ to $`-136.91`$. The paired improvement is $`748.95`$, with bootstrap interval $`[700.61,793.28]`$ and six-test adjusted $`p\lt 0.001`$. Ninety-nine of 100 seeds improve.

Our equivalent reset implementation matches the direct-source training outcomes; final weights differ by at most $`1.20\times10^{-12}`$. A standard Dutch-trace update with reset obtains $`-138.46`$, not a further supported gain over reset alone. Thus the large improvement is not credited to a new shaping rule. The combined repaired static learner obtains $`-139.82`$ and 99.9% success, also close to repaired plain SARSA (Figure 3a).

**Table 1.** Comparison with the published static-shaping result. ABS and AIBS are smaller-is-better training-record statistics, not final-policy return.

| Static shaping version                      |    ABS |   AIBS |
|:--------------------------------------------|-------:|-------:|
| Published Table 7 [\[7\]](#ref-bromuri2019) | 101.40 |  75.00 |
| Released-code attempt                       | 103.04 |  90.95 |
| Our repaired implementation                 | 100.33 | 115.30 |

Table 1 separates paper-level context from local evidence. The public metric code records an index $`t=T-1`$, so our static ABS of 100.33 corresponds to 101.33 physical steps. AIBS is the zero-based index of the earliest best record, not time to a shared success threshold. A better record found later can increase AIBS. The nominal ABS difference is not evidence of superiority over the published experiment; AIBS is later, original artifacts are missing, and comparable final frozen-policy returns were not reported there.

![Source audit and matched-budget MountainCar](paper/figures/source_and_mountaincar.png)

**Figure 3.** Two distinct protocols. (a) Minimal source audit: 200 episodes, 100 seeds, mean final original return with approximate 95% mean intervals; only the SARSA trace-reset comparison is a single-change intervention. (b) Matched-budget MountainCar, 80 seeds: original evaluation learning curves, with the initial 25% warm-up shaded and a 95% normal mean band for Return-Gate. Neither repaired-source gains nor a favorable last checkpoint establish a shaping acceleration advantage.

### Initial study and memory controls

Table 2 summarizes the independent initial cohort, retaining full-history supplementary baselines. Its post-hoc comparisons of Return-Gate against raw concentrations support improvements in all three navigation conditions. However, none of the original 20 Holm-adjusted primary comparisons establishes an additional mixing advantage over calibrated components, SARSA, or MC. This distinction remains part of the report after the new validation.

**Table 2.** Initial independent cohort: mean original return ± between-seed SD. Navigation uses 30 seeds; MountainCar uses 80. Return-D (all) and MC (all) are supplementary matched-history, unrestricted-amplitude controls. These data motivated the fresh protocol; they are not pooled with it.

| Method         |           U-detour |         Four rooms |     Slippery rooms |          MountainCar |
|:---------------|-------------------:|-------------------:|-------------------:|---------------------:|
| SARSA          |  -16.93 ± 1.70 |  -15.80 ± 1.71 | -22.86 ± 13.24 | -240.13 ± 216.30 |
| Raw-S          | -55.67 ± 73.44 | -47.23 ± 69.50 | -38.86 ± 46.90 | -272.10 ± 273.13 |
| Raw-D          | -43.73 ± 62.40 | -77.60 ± 88.04 | -42.48 ± 51.47 | -244.58 ± 187.63 |
| Return-S       | -23.23 ± 33.44 |  -15.60 ± 1.19 |  -21.16 ± 5.81 | -247.71 ± 227.42 |
| Return-Gate    |  -17.00 ± 1.89 |  -15.67 ± 1.21 |  -20.32 ± 2.91 | -202.74 ± 166.86 |
| Return-D (all) |  -17.07 ± 1.93 | -22.10 ± 33.63 |  -20.59 ± 2.99 | -209.75 ± 196.36 |
| MC (all)       |  -17.13 ± 1.89 | -21.83 ± 33.67 |  -21.26 ± 4.90 | -195.59 ± 134.86 |

The MountainCar comparison is especially informative. Return-Gate averages $`-202.74`$, versus $`-303.62`$ for an online-only calibrated potential. Retaining all early experience gives $`-208.01`$ with the same unit-change bound, and $`-209.75`$ without it. MC with all data and unrestricted updates gives $`-195.59`$. The apparent gap is therefore sensitive to whether early potential evidence is discarded. No additional benefit over these stronger controls is detected. Figure 3b and the AUC comparisons also provide no supported claim of stable acceleration.

### Fresh navigation validation

Table 3 and Figure 4 show the full fresh cohort. In U-detour, Return-Gate averages $`-17.10`$, versus $`-46.45`$ for Raw-S and $`-63.85`$ for Raw-D. In four rooms, it averages $`-15.80`$, versus $`-71.60`$ and $`-80.75`$. All four primary deterministic-task comparisons survive the prespecified six-test Holm adjustment (Table 4). Return-Gate reaches the goal for every trained policy in these two conditions.

![Fresh navigation validation](paper/figures/fresh_validation.png)

**Figure 4.** Fresh validation on 20 previously unused seeds per condition. Bars show mean final original return; error bars are bootstrap 95% intervals across training seeds. Raw action-dependent scores exhibit large failure variability. State-only and moment-matched static controls already approach SARSA in deterministic navigation and have better stochastic-task means than Return-Gate. This limits attribution to return calibration or adaptive mixing.

**Table 3.** Fresh validation: all ten prespecified methods, original return ± SD, 20 seeds each. Every arm uses 30,000 real interactions. Alternative strengths are reported without selecting a new preferred method.

| Method                |           U-detour |         Four rooms |     Slippery rooms |
|:----------------------|-------------------:|-------------------:|-------------------:|
| SARSA                 |  -17.00 ± 2.05 |  -15.90 ± 1.21 |  -22.49 ± 6.13 |
| Raw-S                 | -46.45 ± 66.22 | -71.60 ± 86.25 | -27.27 ± 13.36 |
| Raw-D                 | -63.85 ± 80.68 | -80.75 ± 89.80 | -44.07 ± 54.50 |
| State-S               |  -16.90 ± 2.10 |  -15.60 ± 0.94 |  -20.58 ± 1.64 |
| Matched-S             |  -16.80 ± 1.94 |  -15.40 ± 0.82 |  -20.68 ± 1.83 |
| Return-S              |  -17.20 ± 2.33 | -25.05 ± 41.20 | -27.13 ± 30.40 |
| Return-Gate           |  -17.10 ± 2.20 |  -15.80 ± 1.20 | -27.45 ± 30.34 |
| MC (all)              |  -17.10 ± 2.20 |  -15.90 ± 1.21 | -27.29 ± 30.33 |
| Return-Gate ($`c=0.03`$) |  -17.20 ± 2.33 |  -16.10 ± 1.65 | -29.36 ± 40.18 |
| Return-Gate ($`c=0.30`$) |  -17.50 ± 2.33 |  -16.30 ± 1.75 |  -21.79 ± 5.06 |

The stochastic result does not replicate the initial advantage. Return-Gate averages $`-27.45`$, compared with Raw-S at $`-27.27`$ and Raw-D at $`-44.07`$; neither adjusted comparison rejects the null. Its success rate is 96.25%, below SARSA’s 100% and Raw-S’s 99.25%, although above Raw-D’s 89.5%. Thus the earlier 100% stochastic evaluation success was a cohort-specific finding, not a robustness guarantee.

**Table 4.** Fresh primary comparisons: Return-Gate minus raw control, paired 95% intervals. $`p_H`$ corrects six tests. U/F/S denote U-detour/four/slippery rooms.

| Task | Control | $`\Delta R`$ |        95% interval | $`p_H`$ |
|:-----|:--------|-----------:|--------------------:|------:|
| F    | Raw-S   |     +55.80 |  \[+19.10, +92.80\] | 0.041 |
| F    | Raw-D   |     +64.95 | \[+28.05, +102.05\] | 0.023 |
| S    | Raw-S   |      -0.17 |  \[-16.70, +11.68\] | 1.000 |
| S    | Raw-D   |     +16.62 |   \[-6.24, +45.67\] | 0.510 |
| U    | Raw-S   |     +29.35 |   \[+2.40, +57.80\] | 0.041 |
| U    | Raw-D   |     +46.75 |  \[+17.80, +83.35\] | 0.041 |

### Representation and sensitivity

Both simple state controls succeed in all fresh navigation evaluations, including the stochastic condition. In U-detour, State-S and Matched-S average $`-16.90`$ and $`-16.80`$; in four rooms, $`-15.60`$ and $`-15.40`$; in slippery rooms, $`-20.58`$ and $`-20.68`$. The selected method does not show an advantage over these controls in the 15-test secondary family. State aggregation and a simple affine adjustment are therefore plausible contributors to the raw-versus-calibrated gap. These controls do not prove that any one representation change is the unique cause, and non-rejection is not an equivalence test.

The return scale check also argues for bounded claims. Changing $`c`$ from $`0.1`$ to $`0.03`$ or $`0.3`$ leaves deterministic means near $`-17`$ and $`-16`$, respectively. In slippery rooms, the three means are $`-29.36`$, $`-27.45`$, and $`-21.79`$, with substantial variance. None of the six adjusted strength comparisons rejects the null. The favorable $`0.3`$ stochastic mean is not used to replace the selected configuration. We have checked a small sensitivity range, not established parameter-insensitive robustness.

## From trajectory rewards to AntMaze control

On both maps all planning arms knew the layout, followed the same shortest-path waypoints, and simulated 12 torque sequences for ten steps per decision before executing five steps. The spatial prior scored candidate endpoints using successful trajectories, projected velocity and a posture factor. A goal paid one unit of original reward. The comparison fixes online planning effort; collecting teacher trajectories adds cost.

On fixed far starts the unshaped planner succeeded in 34/96 Medium and 27/96 Large trials. The adaptive spatial prior succeeded in 91/96 on each map, improving all 12 paired seeds per map. Mean original discounted returns rose from 0.01081 to 0.04744 and from 0.00084 to 0.00680 respectively. These policies consulted the field at deployment. In a separate matched Medium SARSA ablation, unshaped control succeeded in 25/48 trials, training-reward shaping alone in 7/48 and planning guidance alone in 48/48. A different feature-based student with training-only shaping reached 40/48 versus 30/48 (paired $p=0.25$). The benefit therefore depends on how the controller uses the signal.

### Transferring segments

We indexed experience by distance and velocity toward the next waypoint. Reaching a downstream cell credited the completed segment even when the episode eventually failed. Three Medium middle-start demonstrations supplied the frozen memory and posture prior. Dynamic memory started empty; adaptive mixing increased the online fraction with local support. Each arm collected 1,000 real training steps per start tier and used six paired seeds with five evaluations each.
| Far-start successes | Medium | Large |
|---|---:|---:|
| Unshaped | 13/30 | 7/30 |
| Static | 25/30 | 28/30 |
| Dynamic | 24/30 | 24/30 |
| Adaptive | 28/30 | 20/30 |
| Posture alone | 26/30 | 27/30 |
All three pheromone arms improved mean original discounted return on each map. All arms reached 30/30 on middle starts, leaving little room for a success gain. Posture was a strong competing explanation, especially on Large. On previously unused Medium starts the spatial prior reduced successes from 199/272 to 167/272. A post-hoc split found 63/64 versus 47/64 successes on well-covered routes but 104/208 versus 152/208 elsewhere. Longer routes offer room for improvement; relevant demonstration coverage limits transfer.

Our contribution is a paired test of that hypothesis in continuous AntMaze control and a test of its boundary across starts. On Medium, all eight paired seeds improved over unshaped control with planning-only guidance and all eight declined with training-only shaping. A terminal-aware variant using the same shaping coefficient at both placements reproduced the ordering (46/48 planning, 27/48 unshaped, 13/48 training). On previously unused starts, a post-hoc coverage split localized the reversal in success: guidance helped on well-covered routes and hurt elsewhere. These findings concern finite-budget performance with access to a simulator; deployment-time guidance has no general policy-invariance guarantee.

## Discussion

The placement comparison suggests a diagnostic for a new controller. If training-only shaping disappoints, test whether the same potential can distinguish the outcomes of feasible actions before discarding the signal. A state potential at the current state gives every action the same score. For our ranking rule to help, a short rollout must reach distinguishable endpoints, the simulator must predict their relevant differences, and higher potential should favor progress compatible with the original goal (including viable posture). The model and the field must also be available within the deployment budget. These are conditions to check, not thresholds established by our experiments. The coverage split motivates testing teacher-supported and unfamiliar routes separately; it does not yield a universal coverage cutoff. When deployment cannot query the model or the field, evaluate the frozen learner with both removed. Reward shaping then answers a different practical question: how much of the advice can be learned from the available interactions?


The evidence supports a concrete automatic potential constructor and a useful diagnosis of pheromone shaping. It also narrows the initial mechanistic explanation. Across fresh seeds, the complete return-based mechanism improves source-style raw baselines in deterministic navigation, but the simpler state-only alternatives achieve similar or better means. Accordingly, the experiment does not identify return calibration, quality weighting, or the local gate as individually necessary components.

The three levels of evidence should remain separate. First, the trace-reset intervention has strong direct causal support in the released learning loop. Second, the fresh raw-baseline comparisons establish a finite-budget performance difference for the complete method in two conditions. Third, the attribution of that difference to any particular potential or memory component remains incomplete. Repair gains are not shaping gains, and improved final returns are not by themselves faster learning.

The published theory also has a precise role. Equation (2) explains objective accounting under the specified boundaries. It does not ensure that a misleading potential guides useful exploration. Our exact bonus-cell diagnostic makes this distinction visible without relying on one successful training trajectory. The original return, discounted return, success rate, and learning curve each answer different practical questions.

Several limitations remain. Each navigation condition has one layout. A new seed is not a new map or a transfer test. Success-conditioned last-visit memories can be optimistic; the unobserved-state reference, count gate, evaporation and 25% split have not all been swept. A monotone count gate may retain stale confidence. MountainCar discretization can alias states. Fixed step sizes, small exploration, and capped budgets do not establish convergence. The moment-matched control matches only two moments, and no fully matched correction of the released state–action advice learner is tested.

Related work provides interpretation rather than an algorithm leaderboard. Dynamic PBRS can retain policy guarantees with a correct formulation [\[4\]](#ref-devlin2012); potential shifts can affect learning despite encoding similar preferences [\[8\]](#ref-muller2025). Our simple velocity and Manhattan controls are heuristic transfers, not full replications of those papers. The limited published-metric comparison in Table 1 is insufficient to claim that we outperform the original study.

## Testing the limits of planning guidance

| AntMaze Medium far starts | Unshaped | Training only | Planning only | Both |
|---|---:|---:|---:|---:|
| Full demonstrations | 25/48 | 6/48 | 46/48 | 34/48 |
| First 40% of each trajectory removed | 25/48 | 10/48 | 48/48 | 27/48 |

Each condition used eight paired seeds with six evaluations per seed. Later route segments remained represented after truncation. In a separate six-seed transfer test, changing friction from 1.0 to 0.7 gave 8/36 unshaped, 34/36 static, 34/36 dynamic, 36/36 adaptive and 34/36 with a fixed mixture. [Coverage figure](paper/figures/v2_coverage.pdf) · [Friction figure](paper/figures/v2_friction.pdf)

| Push on 20 paired initial seeds | Noisy expert | Distance ranking | Distance + potential |
|---|---:|---:|---:|
| Reached the goal during the episode | 6/20 | 8/20 | 9/20 |
| Successful at the final step | 4/20 | 4/20 | 3/20 |

Adding the potential to distance ranking gained five starts and lost four on within-episode success. In a separate geometry audit, candidate endpoints hit the demonstrated state table on 0% of queries across seven aligned states and 2.3% across 33 repositioning states. With this coverage, the audit cannot determine whether trajectory returns encode useful contact geometry. [Push figure](paper/figures/v2_push.pdf) · [Paired episode records](experiments/placement_v2/push/data/episode_rows.json)

## Conclusion

Uneven gains from pheromone PBRS led us to revisit how a controller uses trajectory experience. Following Bromuri's distinction between heuristic action selection and reward shaping, we tested both routes in continuous control. With the same Medium SARSA controller and eight paired seeds, training-only shaping reduced far-start successes from 25/48 to 7/48, while ranking simulated actions increased them to 48/48. A terminal-aware comparison reproduced the ordering. A different training-only student reached 40/48 versus 30/48, so the first result identifies a limitation of that learner and budget rather than a general failure of PBRS. These experiments measure final task performance, not error in the learned value estimates.

The practical implication is to test where an informative prior can be used. When deployment permits lookahead, compare predicted endpoints on covered routes and score the resulting policy using the original reward. Guidance raised fixed far-start success on both official maps, but on unfamiliar Medium starts overall success fell from 199/272 to 167/272. Posture alone was also competitive. When deployment requires a standalone policy, evaluate with the field removed: useful guidance at decision time need not be learned from shaped rewards within the available interactions.

Before reusing the potential on a new task, check how often feasible candidate endpoints receive distinct, demonstration-supported values. The paired Push test illustrates why this matters.

## References

1. <a id="ref-ng1999"></a>Andrew Y. Ng, Daishi Harada, and Stuart Russell. Policy invariance under reward transformations: Theory and application to reward shaping. In *Proceedings of ICML*, pp. 278–287, 1999. <https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf>.

2. <a id="ref-wiewiora2003"></a>Eric Wiewiora. Potential-based shaping and Q-value initialization are equivalent. *Journal of Artificial Intelligence Research*, 19:205–208, 2003. <https://doi.org/10.1613/jair.1190>.

3. <a id="ref-advice2003"></a>Eric Wiewiora, Garrison Cottrell, and Charles Elkan. Principled methods for advising reinforcement learning agents. In *Proceedings of ICML*, 2003. <https://cdn.aaai.org/ICML/2003/ICML03-103.pdf>.

4. <a id="ref-devlin2012"></a>Sam Devlin and Daniel Kudenko. Dynamic potential-based reward shaping. In *Proceedings of AAMAS*, pp. 433–440, 2012. <https://eprints.whiterose.ac.uk/id/eprint/75121/2/p433_devlin.pdf>.

5. <a id="ref-seijen2014"></a>Harm van Seijen and Richard S. Sutton. True online TD($`\lambda`$). In *Proceedings of ICML*, PMLR 32(1):692–700, 2014. <https://proceedings.mlr.press/v32/seijen14.html>.

6. <a id="ref-grzes2017"></a>Marek Grześ. Reward shaping in episodic reinforcement learning. In *Proceedings of AAMAS*, pp. 565–573, 2017. <https://www.ifaamas.org/Proceedings/aamas2017/pdfs/p565.pdf>.

7. <a id="ref-bromuri2019"></a>Stefano Bromuri. Dynamic heuristic acceleration of linearly approximated SARSA($`\lambda`$): Using ant colony optimization to learn heuristics dynamically. *Journal of Heuristics*, 25:901–932, 2019. <https://doi.org/10.1007/s10732-019-09408-x>.

8. <a id="ref-muller2025"></a>Henrik Müller and Daniel Kudenko. Improving the effectiveness of potential-based reward shaping in reinforcement learning. *arXiv:2502.01307*, 2025. <https://arxiv.org/abs/2502.01307>.

9. <a id="ref-authorcode"></a>SB-BISS / Stefano Bromuri. RLACOSarsaLambda: Released implementation. Fixed commit `95786b39b9ee8c5e004e71ccfa790304cbb3f684`, 2019. [`github.com/SB-BISS/RLACOSarsaLambda`](https://github.com/SB-BISS/RLACOSarsaLambda/tree/95786b39b9ee8c5e004e71ccfa790304cbb3f684).

10. <a id="ref-gymcode"></a>OpenAI. Gym MountainCar environment, version 0.10.5. [`github.com/openai/gym`](https://github.com/openai/gym/blob/v0.10.5/gym/envs/classic_control/mountain_car.py), 2018.

11. <a id="ref-knox"></a>W. Bradley Knox and Peter Stone. Augmenting Reinforcement Learning with Human Feedback. 2011. <https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/ICML_IL11-knox.pdf>.

12. <a id="ref-explicit"></a>Paniz Behboudian, Yash Satsangi, Matthew E. Taylor, Anna Harutyunyan, and Michael Bowling. Policy invariant explicit shaping: an efficient alternative to reward shaping. Neural Computing and Applications, 34, 1673--1686, 2022. <https://doi.org/10.1007/s00521-021-06259-1>.
