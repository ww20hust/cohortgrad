# CohortGrad — design notes

This document is the "why" behind the code: what the reward is trying to teach, which shortcuts each
term closes, and what the system deliberately does not claim. It extends the original survival-only
notes to the four recommendation kinds (`subgroup`, `treat`, `screen`, `enrich`).

## 1. The idea in one paragraph

A language model is good at producing candidate recommendations and bad at knowing which ones are
real. Real patient data — a cohort with follow-up, or a table with a binary outcome — is an *oracle*
for a certain class of recommendations: those that can be written as a rule over named features
("all conditions hold → do X"). If the rule is good, a statistic computed on the data shows it: the
selected patients' survival differs, or the drug works in them and not in the others, or the rule
separates cases from non-cases, or it selects a high-risk group. That statistic — with its interval,
its balance and its decision value — is a **verifiable reward**: computable by anyone, independent
of a judge model, cheap enough to evaluate thousands of times while a policy is being trained.

The reward is *not* a proof of truth. It is a gradient signal. Its main failure mode is that a
policy optimises exactly what is measured, so the reward must measure the right thing — and refuse
to pay for the obvious hacks.

## 2. The reward skeleton (shared by every kind)

```
R = G · 10 · [ w_stat · C·(0.65 + 0.35·B) + w_sep · A + w_spec · D ]
C = 1 − exp(−(S + P)/τ),  τ = 0.55,  w_stat = 0.60, w_sep = 0.20, w_spec = 0.20
```

| slot | role | `subgroup` (survival) | `treat` (policy) | `screen` | `enrich` |
|---|---|---|---|---|---|
| **G** | eligibility gate, 0 or 1 | model estimable, CI excludes 1, hit | testable, hit = `policy` | testable, OR CI excludes 1 | testable, OR CI excludes 1 |
| **S** | statistical strength ∈ [0,1] | ½·min(\|ln HR\|/ln 3,1) + ½·min(−log10 p/4,1) | ½·min(\|ln HR_sub\|/ln 3,1) + ½·min(−log10 p_int/3,1) | ½·min(\|ln OR\|/ln 3,1) + ½·min(−log10 p/4,1) | ½·min(\|ln RR\|/ln 3,1) + ½·min(−log10 p/4,1) |
| **P** | process ∈ [0, 0.24] | 0.08 feature-details tool + 0.10 evaluation tool + 0.06 reasoning trace | same | same | same |
| **B** | support / balance ∈ [0,1] | ½·(4p₁p₀ + 4d₁d₀) patients & deaths | ½·(4p₁p₀ + 4d₁d₀) patients & events selected vs not | flagged share f and captured share: ½·(4f(1−f) + 4c(1−c)) × size penalty | ½·(4p₁p₀ + 4c₁c₀) patients & events |
| **A** | second pillar ∈ [0,1] | KM separation, saturating at 0.25 | policy-value gain over the best uniform policy, saturating at +0.05 | AUC lift over 0.5, saturating at +0.20 | AUC lift over 0.5, saturating at +0.20 |
| **D** | third pillar ∈ [0,1] | interaction effect × evidence, attenuated if the comparison arm mirrors | ½·interaction ratio term + ½·interaction evidence | (LR+ − 1)/(5 − 1) × min(sens/0.5, 1) | min(PPV/0.5, 1) × min(capture/0.5, 1) |

All numbers are fields of `RewardWeights`. The gate is all-or-nothing: no process bonus without a
supported finding.

### Why each gate exists (all kinds)

- **Support thresholds.** A 10-patient subgroup (or 15-patient flagged group) can produce an
  impressive ratio by luck. Gates — minimum patients and events per cell — are the coarse filter; the
  balance term B is the smooth one.
- **Estimability.** Non-finite estimates, non-converged models, perfect separation (screen) or empty
  cells (treat) score 0: the policy cannot earn anything from rules that "sort of" fit.
- **Direction.** Only pre-specified directions are rewarded: HR/OR/RR pointing the right way with an
  interval that excludes 1. "A difference in either direction" would reward noise-flipping.
- **All-or-nothing.** If process reward could be earned without a supported finding, the cheapest
  policy would be to call tools and never find anything.

### Why each continuous term exists (the shortcuts they close)

| without the term … | the policy could … | with the term |
|---|---|---|
| caps on `−log10 p` and on the effect size | chase one tiny p-value or one huge ratio in a tiny cell | both saturate (p = 10⁻⁴, ratio = 3) |
| balance B | always pick the rarest flag / the smallest group | balanced splits score up to 1, tiny ones near 0 |
| saturation C | pile up reward by making the same finding slightly stronger | marginal reward → 0 |
| A for `subgroup` | find a difference that exists only at one landmark time | curves must stay apart over follow-up |
| **A for `treat`** | call any statistically significant interaction a "policy" | the rule must beat "treat everyone" / "treat no one" on 60-month survival value |
| **D for `treat`** | reward a subgroup where the drug works — but works everywhere | effect ratio (unselected vs selected) is part of the score |
| **A for `screen`/`enrich`** | reward a rule that is significant but classifies no better than chance | AUC lift over 0.5 |
| **D for `screen`** | flag half the population to capture more cases | LR+ (rule-in yield) × sensitivity; sensitivity counts only once (not in S) |
| **D for `enrich`** | select a large, mildly higher-risk group | PPV (purity) × capture (share of all events) |

The chosen numbers are a reasonable starting point, not a tuned optimum. Tests assert the
qualitative ordering (planted effect > null; balanced > tiny; interaction > none; specific screen >
broad screen; ER-threshold policy > no-interaction rule).

## 3. The verifiers' statistics

- **Cox model** (`stats.cox_fit`): partial likelihood with Efron tie handling, Newton–Raphson, line
  search, ridge penalty 1e-4. Wald CI. Stratified variant: one baseline hazard per stratum, shared
  coefficients.
- **Adjustment**: numeric covariates standardised; strata as dummies (most frequent level as
  reference) for the survival verifier; within-stratum centring for the interaction model.
- **Treatment interaction**: `h(t) = h₀,arm(t) · exp(β·B + δ·B·1[treated] + γᵀX)`, HR on the
  control arm = exp(β), on the treated arm = exp(β + δ), ratio = exp(δ).
- **Treatment policy** (`verify.policy_verify`):
  - within-subgroup effect: Cox inside the selected patients, stratified by the cohort's first
    stratum when present, adjusted for numeric covariates → `hr_sub`, `p_sub`;
  - interaction: arm-stratified Cox with `[B, B·1(treated)]`, unadjusted → `hr_comp`, `hr_ratio`,
    `p_interaction`;
  - **policy value** (g-formula / standardisation estimator): with τ the horizon (default 60th
    percentile of follow-up), `V(π) = P(B)·KM₁(τ | selected, treated) + (1 − P(B))·KM₀(τ | not
    selected, control)`; because the trials are randomised, arm-specific KM within the selected /
    unselected groups identify the two potential-outcome survival probabilities; the same formula
    with `B` replaced by `¬B` gives the opposite rule (`value_swapped`), and with all / none gives
    the uniform policies. `gain = V(π) − max(V(all), V(none))`. Percentile bootstrap over patients
    (200 draws) gives the interval.
  - RMST difference inside the selected patients with a percentile bootstrap interval.
- **Logistic model** (`stats.logit_fit`): Newton–Raphson with ridge, intercept + flag + covariates;
  used for the adjusted odds ratio of `screen` and `enrich`.
- **Binary verifiers**: one-sided Fisher exact test (flagged / selected vs. label); risk ratio with
  log-scale CI (Haldane–Anscombe 0.5 correction when a cell is 0); sensitivity, specificity, PPV,
  NPV, LR+ = sens/(1 − spec), LR− = (1 − sens)/spec; AUC of the rule treated as a two-level score
  (rule's risk ratio vs 1).
- **Kaplan–Meier**: product-limit estimator; separation = time-average of |S₁ − S₀| over the
  observed follow-up; RMST = area under KM to τ.

## 4. What the demos can and cannot show

**Synthetic demo** (`scripts/run_demo.py`, ~20 s): planted main effects and interactions are
recovered; the reward orders rules sensibly; the harness runs at ~40 ms per verified survival rule.

**Real-data demo** (`scripts/run_real_demo.py`, ~2 s, four public datasets):

1. **Verification works on real data**: the ER ≥ 1 policy on GBSG, the exercise-angina and
   thallium rules on the heart table, and the bilirubin / albumin / ascites rules on PBC are all
   recovered with literature-consistent effect sizes.
2. **The reward is not a p-value**: ER ≥ 10 and ER ≥ 20 are strongly effective subgroups with no
   interaction → 0; PgR ≥ 20 is a significant interaction whose policy value is worse than treating
   everyone → A = 0 and a lower reward; fasting glucose and cholesterol are significant or not but
   fail the screen gates → 0.
3. **The reward is silent when evidence is weak**: on the 137-patient veteran trial no cell-type
   subgroup survives → 0 for every rule.
4. **Held-out scoring exposes overfitting**: the second-best training rule on the heart split drops
   from R = 7.6 to 0 on the held-out 30 %.

What it does **not** show:

- that a small bandit learner finds more hits than uniform sampling (parity on 6 synthetic cohorts
  and on the heart split — the signal is strong and the grammar small);
- that any rule here is a discovery — these are textbook public datasets and the rules are the
  expected clinical findings;
- that the reward is immune to gaming.

## 5. Known avenues of reward gaming, and mitigations

| hack | what it looks like | mitigation in this repo | further work |
|---|---|---|---|
| Tiny-subgroup ratio farming | rare flag AND high lab → n = 12, HR = 5 | min-patients / min-events gates; balance B | pre-registered minimum effect size |
| p-value threshold fishing | many near-duplicate rules until one crosses 0.05 | capped evidence; canonical + partition-level uniqueness | FDR control across attempts; held-out split |
| Label-flip duplication | `X == 0` after `X == 1` | partition-level Jaccard ≥ 0.95 marked duplicate | reward penalty for duplicates |
| Prognosis proxies (subgroup) | age-like or severity-like variables dressed as markers | design choice: covariates are excluded from `subgroup` rules | penalise rules dominated by one covariate |
| "It's significant, therefore it's a policy" (treat) | interaction p < 0.05 on a subgroup with an effect identical to the rest | within-subgroup efficacy gate + effect-ratio term D + policy-value term A | subgroup-specific decision-curve net benefit |
| Flag-everyone screening | a rule that flags most patients to raise sensitivity | LR+ gate, D = LR+ × sensitivity, B penalises flagging nearly everyone | explicit capacity constraint in A |
| Enrichment by base rate | selecting a large, mildly higher-risk group | RR ≥ 2 gate, D = PPV × capture | calibration of the predicted risk |
| Perfect separation | a rule that splits cases from non-cases | rejected (LR not estimable / zero cell) | — |
| Reasoning-only farming | verbose traces to harvest process reward | process reward ≤ 0.24 and zero if the gate fails | none needed |
| Overfitting the search data | strong in-sample reward that vanishes out of sample | demo reports held-out re-scoring | held-out reward as a first-class training mode (docs/research.md §5) |

## 6. Extending

- **New kinds** are new verifiers, not a new framework: implement `verify_x(h, target, th)` returning
  a verdict dataclass with `key`, `hit`, `testable`, `reason`, register it in `verifiers.TARGET`,
  add a reward function in `decision_reward.py`. Candidate kinds (`monitor`, `dose`, `order`,
  `refer`, `allocate`, `audit`) are described in [`docs/research.md`](research.md) §2.
- **Other evidence**: external validation cohorts, target-trial emulation, sensitivity analyses
  (different adjustment sets, horizons τ, missing-data handling) can each become a verifier or a
  gate.
- **Batch RL / RLHF-style integration**: collect N proposals per prompt with `propose`, compute
  rewards, call `group_advantages(rewards)`, update the LLM. The policy interface is two methods.
