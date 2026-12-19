# CohortGrad — design notes

This document is the "why" behind the code: what the reward is trying to teach, which shortcuts each
term closes, and what the system deliberately does not claim.

## 1. The idea in one paragraph

A language model is good at producing candidate hypotheses and bad at knowing which ones are real.
A real-world cohort — patient features, treatment, follow-up time, death indicator — is an *oracle*
for a certain class of hypotheses: those that can be written as a subgroup rule. If the rule is
true enough, the subgroup's survival differs from the rest in a way a Cox model can quantify; if
not, it does not. The quantified result (hazard ratio, confidence interval, p-value, curve
separation, interaction with a comparator drug) is a **verifiable reward**: computable by anyone,
not dependent on a judge model, and cheap enough to compute thousands of times while a policy
is being trained.

The reward is *not* a proof of truth. It is a gradient signal. Its main failure mode is that a
policy optimises exactly what is measured, so the reward must measure the right thing — and
refuse to pay for the obvious hacks.

## 2. Anatomy of the reward

```
R(H) = G(H) · 10 · [ w_stat · C·(0.65 + 0.35·B) + w_sep · A + w_spec · D ]
C    = 1 − exp( −(S + P) / τ )
```

| symbol | meaning | range | what it is for |
|---|---|---|---|
| `G` | eligibility gate | 0 / 1 | rule well formed · groups large enough · model estimable · 95 % CI excludes 1 |
| `S` | statistical strength | 0 … 1 | 50/50 blend of **effect size** `min(|ln HR| / ln 3, 1)` and **evidence** `min(−log10 p / 4, 1)` |
| `P` | process | 0 … 0.24 | 0.08 for calling the feature-details tool, 0.10 for calling the cohort-evaluation tool, 0.06 for submitting a reasoning trace |
| `C` | saturating core | 0 … 1 | diminishing returns: τ = 0.55 |
| `B` | subgroup balance | 0 … 1 | `0.5 · [4p₁p₀ + 4d₁d₀]` — harmonic-mean balance of patients and of deaths |
| `A` | KM separation | 0 … 1 | normalised area between the two Kaplan–Meier curves, saturated at 0.25 |
| `D` | treatment specificity | 0 … 1 | only with a comparison arm: interaction effect × interaction evidence, attenuated if the comparison arm points the same way |
| weights | | | `w_stat = 0.60`, `w_sep = 0.20`, `w_spec = 0.20` |

### Why each gate exists

- **Only permitted features.** Otherwise the policy can propose the outcome itself (`event == 1`).
- **Minimum patients / deaths per group.** A 10-patient subgroup with 3 deaths can produce HR = 6
  with p < 0.01. The gate is the coarse filter; the balance term B is the smooth one.
- **Finite HR / CI excludes 1.** Non-estimable models (separation, empty stratum) score 0, so the
  policy cannot earn anything from hypotheses that "sort of" fit.
- **All-or-nothing.** If process reward could be earned without a supported finding, the easiest
  policy would be to call tools and never find anything.

### Why each continuous term exists (the shortcuts they close)

| without the term … | the policy could … | with the term |
|---|---|---|
| **S's cap on `−log10 p`** | chase one tiny p-value in a huge cohort with a negligible HR | evidence saturates at p = 10⁻⁴ |
| **S's cap on `|ln HR|`** | chase tiny, unstable subgroups with HR = 10 | effect saturates at HR = 3 (or 1/3) |
| **balance B** | always pick the rarest feature flag (a 4 % gene alteration) and get a large HR | a 12-patient group scores B ≈ 0.1, a balanced split B ≈ 1 |
| **saturation C** | pile up reward by making p smaller and smaller on the same, already-strong rule | the marginal reward goes to 0 |
| **KM separation A** | find a difference that exists only at one landmark time | the curve must stay apart over follow-up |
| **treatment specificity D** | ignore whether an effect is drug-specific | only rewarded when an interaction with a comparator drug is present |

The chosen numbers (`hr_span = 3`, `ev_cap = 4`, `τ = 0.55`, `sep_hi = 0.25`, weights 60/20/20)
are a reasonable starting point, not a tuned optimum. They are all fields of `RewardWeights`; if
you change them, re-run the demo and the tests, which assert the qualitative ordering
(planted effect > null rule; balanced > tiny; with-interaction > without).

## 3. The verifier's statistics

- **Cox model**: partial likelihood with Efron tie handling, Newton–Raphson, line search, ridge
  penalty 1e-4 on all coefficients (regularises small subgroups without materially changing point
  estimates). Wald CI. Stratified variant: one baseline hazard per stratum, shared coefficients.
- **Adjustment**: numeric covariates standardised; strata as dummies with the most frequent level
  as reference. In the interaction model, covariates are centred **within** each treatment arm, so
  the stratum-specific baseline hazard absorbs the treatment main effect and the covariate
  coefficient has a within-arm interpretation without assuming no treatment–covariate interaction.
- **Interaction**: `h(t) = h₀,arm(t) · exp(β·B + δ·B·1[treated] + γᵀX)`; HR on the comparison arm =
  `exp(β)`, HR on the cohort's drug = `exp(β + δ)`, ratio = `exp(δ)`.
- **Kaplan–Meier**: product-limit estimator; separation = time-average of `|S₁ − S₀|` over the
  observed follow-up range; RMST = area under KM up to τ.
- **Sanity anchors in the test-suite**: analytic gradient equals finite differences; a single
  binary covariate's Wald χ² agrees with the log-rank score test within 5 % on data with ties;
  KM and RMST match hand-computed values; stratified with one stratum equals unstratified.

The implementation is pure numpy/scipy (~380 lines) so the whole verifier can be read and audited.
It is not a replacement for a validated survival package in a regulatory setting.

## 4. What the loop can and cannot show

What the reference demo shows (all on simulated data):

1. **Verification works**: planted main effects (HR≈1.6–2.2) and planted interactions are recovered
   with the right sign and magnitude; null rules fail the gate.
2. **The reward orders rules sensibly**: strong + balanced + persistent > strong but tiny >
   weak; any rule whose CI includes 1 gets 0; adding an interaction earns the specificity term.
3. **The harness runs end-to-end** and is fast enough for real RL: ~40 ms per verified attempt on a
   laptop CPU (≈ 13 verified attempts per second per core; the budget in the demo is 50 per cohort).

What it does **not** show:

- that a small bandit learner finds more hits than uniform sampling (on the synthetic cohorts it
  is roughly at parity: the signal is strong and the grammar small — see the README);
- anything about real patients, real drugs or real biomarkers;
- that the reward is immune to gaming. It is designed against the obvious hacks, but a strong
  optimiser will find the remaining ones (for example, features that are proxies of prognosis
  rather than actionable biology).

## 5. Known avenues of reward gaming, and mitigations

| hack | what it looks like | mitigation in this repo | further work |
|---|---|---|---|
| Tiny-subgroup HR farming | "rare gene altered AND high lab" → n = 12, HR = 5 | min-patients gate; balance B | larger minimum support; pre-registered minimum effect size |
| p-value threshold fishing | many near-duplicate rules until one crosses p = 0.05 | capped evidence; canonical + partition-level uniqueness | FDR control across attempts; held-out patient split for scoring |
| Label-flip duplication | `X == 0` after `X == 1` (same split, opposite sign) | partition-level Jaccard ≥ 0.95 marked as duplicate and not counted | reward penalty for duplicates |
| Prognosis proxies | age-like or severity-like variables dressed as biomarkers | design choice: keep such variables in the covariate set only | penalise rules dominated by one covariate; report adjusted vs unadjusted HR gap |
| Reasoning-only farming | verbose traces to harvest process reward | process reward is tiny and bounded (≤ 0.24), zero if the gate fails | none needed |
| Overfitting the search cohort | strong in-sample HRs that vanish out of sample | — | held-out cohorts / patients; replication before claims |

## 6. Extending

- **Other outcomes than survival**: the verifier is a function `Hypothesis × Cohort → Verdict`; a
  logistic or linear model for binary/continuous outcomes can be dropped in with the same reward
  interface.
- **Other evidence**: the same pattern works whenever a hypothesis can be checked by a statistical
  test on observational data (progression-free survival, response, lab trajectories). The reward
  does not know what "HR" means; only the gate and S/A/D read the verdict.
- **Batch RL / RLHF-style integration**: collect N proposals per prompt with `propose`, compute
  rewards, call `group_advantages(rewards)`, update the LLM. The policy interface is two methods.
