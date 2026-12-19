# From one verifier to a family: where quantified real-data rewards can be reused

This note explains why the idea in this repository is bigger than "find a biomarker that stratifies
survival", and surveys the directions it opens — including the ones the code already covers and the
ones we think are next. It ends with a short, verified reading list.

## 1. The reusable pattern

Strip away the statistics and the design is four steps:

```
 proposal            executable             quantified against            scalar
 (from a model)  →   recommendation rule →  real patient data         →   reward → policy update
                     (conditions + kind)    (cohort or table)             (same skeleton, every kind)
```

Three properties make it a *verifiable* reward in the sense of the recent RL-with-verifiable-rewards
literature (Section 4):

1. **The proposal is executable.** A rule over named, typed columns with explicit thresholds — not
   prose. Anyone can recompute which patients it selects.
2. **The verdict is a statistic, not an opinion.** A hazard ratio, a sensitivity, a policy value, a
   risk ratio — each with an interval and a gate. Two parties with the same data get the same number.
3. **The reward is a fixed function of the verdict.** Same skeleton for every kind (`gate · strength ·
   support · secondary pillar`), so a single policy-gradient loop can compare proposals across kinds.

What changes from one application to the next is only *the verifier*: which statistic answers the
question, and which shortcut the reward must refuse to pay for. That is the axis along which the
idea expands.

## 2. Four kinds are implemented — and the list is not closed

| kind | the question it scores | target | verdict → reward pillars | real data in this repo |
|---|---|---|---|---|
| `subgroup` | Is survival different in the selected treated patients? (prognostic / predictive marker) | survival cohort | adjusted Cox HR + p; KM separation; drug interaction | veteran (demo, negative control) |
| `treat` | Should the drug go to the selected patients and not to the rest? (treatment policy) | two-arm cohort | within-subgroup HR + interaction p; g-formula policy value at τ; effect ratio | gbsg (ER / PgR, 60-month value) |
| `screen` | Should the selected patients be flagged for confirmatory testing / admission? | binary-outcome table | log OR + Fisher p; AUC lift; LR+ × sensitivity | heart (exercise angina, thallium, vessels) |
| `enrich` | Do the selected patients have a higher event rate? (high-risk stratum, prioritisation) | binary-outcome table | risk ratio + p; AUC lift; PPV × capture | pbc (bilirubin, albumin, ascites) |

Kinds that fit the same pattern with the same infrastructure (not yet implemented — each is a new
verifier, not a new framework):

| candidate kind | recommendation being scored | data required | verifiable statistic (and the shortcut the reward must close) |
|---|---|---|---|
| `monitor` | "re-measure marker X every k weeks for these patients" | longitudinal measurements | time-to-detection or time-in-warning vs. monitoring frequency (shortcut: monitoring everything) |
| `dose` | "start at dose d / escalate if …" | dosing records + toxicity + outcome | probability of toxicity-free response in a target window (shortcut: sub-therapeutic dosing) |
| `order` | "order test T before test U for these patients" | ordered work-ups, yield of each test | diagnostic yield per order, time-to-diagnosis (shortcut: ordering everything) |
| `refer` | "refer to specialty / palliative care / trial screening if …" | referral records, eligibility, outcomes | eligibility yield, time-to-treatment, symptom burden (shortcut: referring everyone) |
| `allocate` | "offer scarce resource (bed, drug, appointment slot) to these patients" | waitlists, capacity, outcomes | incremental outcome per unit of capacity (shortcut: always pick the sickest regardless of benefit) |
| `explain` | "the treatment effect in subgroup S differs from the rest" | trial or emulated-trial data | interaction test + calibration of the explanation (shortcut: post-hoc stories on noise) |
| `audit` | "these patients deviate from the pathway" | care-pathway records | deviation rate and outcome gap attributable to deviation (shortcut: flagging rare events) |
| `ruleout` | "these low-risk patients do not need test T" | outcome + test records | LR− and miss rate (the mirror image of `screen`; already expressible as a `screen` rule with the complement condition) |

The rule language (`cohortgrad.spec`) is deliberately endpoint-agnostic: a recommendation is always
"all conditions hold → do X". The kinds differ only in what X is and what statistic proves it was a
good recommendation.

## 3. Clinical research directions — beyond survival stratification

### 3.1 What this repository already shows on real data

- **Treatment policy (`treat`).** On the 686-patient breast-cancer trial, the rule "hormonal therapy
  if ER ≥ 1 fmol/l" earns the highest reward among simple thresholds (R = 6.41): it passes the
  interaction gate (p = 0.0007, effect ratio 0.31) and the within-subgroup efficacy gate
  (HR 0.63, p = 0.001), and its policy value at 60 months is 0.591 vs. 0.581 for "treat everyone"
  and 0.437 for "treat no one". (Progesterone-receptor thresholds PgR ≥ 20 or ≥ 50 are also policy
  hits, with lower rewards because they do not beat "treat everyone" on value.) A rule can be
  *statistically* a strong interaction and still score zero on the second pillar if the policy value
  is not better than the best uniform policy — pgr ≥ 20 is such a case (interaction p = 0.03,
  gain − 0.022). This is the clearest demonstration that the reward is not a p-value.
- **Screening (`screen`).** On 303 cardiology patients, "flag if exercise-induced angina (exang = 1)",
  "flag if abnormal thallium scan (thal ≥ 6)" or "flag if any vessel affected on fluoroscopy (ca ≥ 1)"
  each earn 8.4–8.7 of 10; fasting blood sugar and total cholesterol fail the gate. A conjunction (thal ≥ 6 AND exang = 1) reaches LR+ = 10.1 with
  96 % specificity: the reward pays for **specific** flags, not for flagging many people.
- **Enrichment (`enrich`).** On 312 patients from the cholangitis trial, bilirubin ≥ 3.4 mg/dl or
  albumin ≤ 3.3 g/dl select a subgroup with a 27 % two-year mortality vs. 5 % in the rest
  (RR 5.5, capturing ~two-thirds of all deaths in ~a quarter of patients). Alkaline phosphatase
  alone barely separates the groups (RR 1.04 at its upper quartile) and fails the gate.
- **Negative control.** On the 137-patient lung-cancer trial, no cell-type subgroup survives the
  adjusted gate. The reward is silent when the evidence is weak — which is the behaviour you want
  from a training signal.

### 3.2 Domains where the same verifiers apply

| area | data already in the public domain | rule kind | what the policy is learning |
|---|---|---|---|
| Oncology | trial data sets (breast, lung, colorectal), TCGA-style clinical tables, SEER-style registries | `subgroup`, `treat`, `enrich` | which molecular / clinical context predicts benefit; who belongs in a trial stratum |
| Cardiology | UCI heart data, registry cohorts of ACS / heart failure | `screen`, `treat`, `allocate` | who needs invasive work-up first; who benefits from device therapy |
| Hepatology / CKD | Mayo PBC data, registry data | `enrich`, `monitor` | risk strata for surveillance; monitoring intervals |
| Critical care | MIMIC-style ICU databases (credentialed access) | `dose`, `monitor`, `allocate` | vasopressor / fluid thresholds, weaning, bed allocation |
| Primary care | routinely collected EHR tables | `screen`, `refer`, `ruleout` | who to test, who to refer, who can safely wait |
| Trial operations | screening logs of trials | `enrich`, `refer` | eligibility rules that yield enough events per screened patient |
| Pharmacovigilance | adverse-event reporting + exposure cohorts | `subgroup` (harm side), `audit` | which patients carry the highest risk of an adverse event |

### 3.3 A different use of the same machinery: rewarding the *question*, not the answer

The policy does not have to be a hypothesis generator. The same reward can train:

- a **data-analyst agent** — the action is a rule (or a short analysis plan); the reward is the
  verdict on a held-out split. The reward teaches the agent which questions a given cohort can
  actually answer.
- a **triage / protocol designer** — actions are decision rules for a pathway; verifiers are
  `screen` / `refer` / `allocate`.
- a **critic or verifier model** — the reward checks whether a proposed explanation of a treatment
  effect ("benefit is concentrated in S") is supported by the interaction statistic and calibrated
  out of sample.

### 3.4 What the verifier can never do (and must say so)

A quantified association in an observational cohort is **not** a causal effect and **not** a
regulatory claim. Three safeguards are part of the design of any serious use:

1. **Held-out evaluation.** Rules are searched on a training split (or a training cohort) and scored
   on patients the search never saw. On the heart demo the top training rule keeps 7.1/10 on the
   held-out 30 %; the second-ranked one drops to 0. Ranking by reward is not a guarantee.
2. **Target-trial framing.** For `treat` rules, the cohort must be read as a (possibly emulated)
   target trial: eligibility, treatment strategies, assignment, follow-up and outcome defined up
   front (Hernán & Robins, 2016). In this repository the trials (GBSG, PBC, veteran) provide
   randomisation; registry applications need careful emulation.
3. **Multiplicity and inflation.** Searching hundreds of rules at p < 0.05 finds hits in pure noise
   (Ioannidis, 2008). The reward is a *training signal*; a discovery claim needs FDR control across
   attempts, external replication, and pre-registered verification.

## 4. Why reinforcement learning, and what the RL literature says

Reinforcement learning with **verifiable rewards (RLVR)** — rule-based checks instead of learned
reward models — became the dominant recipe for training reasoning models after GRPO-style group-
relative policy optimisation (DeepSeekMath, 2024; DAPO, 2025; Tulu 3, 2025). In that literature the
verifier is a string-equality or unit-test checker; the reward is exact, cheap and hard to game.

The clinical setting differs in ways this repository makes explicit:

| RLVR in math / code | quantified real-data reward |
|---|---|
| answer is right or wrong | verdict is a statistic with an interval; "right enough" is graded |
| verifier is deterministic | verifier is deterministic **given** the data, but the data are noisy, delayed, confounded |
| i.i.d. problems | rules share patients: overlap is a form of leakage between attempts (Jaccard duplicate check) |
| reward cannot be partially satisfied | naive statistics can be gamed: tiny subgroups, threshold fishing, label flips |
| no external validity question | in-sample reward is optimistic; held-out scoring is mandatory |

The reward-hacking literature is directly relevant: any proxy reward optimised hard enough is gamed
(Skalse et al., 2022), and over-optimisation against a proxy degrades beyond a point (Gao et al.,
2023). That is why half of `cohortgrad.reward` is a list of things the reward *refuses* to pay for
(Section 2 of `docs/design.md`), why the policy must be a constrained search over typed rules, and
why held-out evaluation is shipped with the demo.

The treatment-policy kind also connects to a separate line of work: **policy learning** from
observational or trial data (Athey & Wager, 2021), heterogeneous treatment effects (Wager & Athey,
2018; Imai & Ratkovic, 2013), and **off-policy evaluation** via the g-formula / standardisation
estimator used here. The reward's `value` term is a simple, transparent instance of that idea:
compare the rule's survival probability at τ with the best uniform policy.

For clinical prediction models, the reporting and appraisal literature (TRIPOD+AI 2024; PROBAST
2018; Steyerberg et al., 2009) names exactly what a quantified verdict should include —
discrimination (AUC), calibration, net benefit, and a transparent description of the target
population — and where the field fails: small samples, optimism, absence of external validation.
The `screen` and `enrich` verdicts carry discrimination and yield measures; calibration and
external validation remain roadmap items because they require patient-level score outputs.

On subgroup analysis specifically, the clinical-trial literature has long warned about exploratory
subgroups without interaction tests (Dmitrienko et al., 2015; Kent et al., 2010), and RL for
clinical decision-making has a history of off-policy evaluation problems in sepsis treatment
(Raghu et al., 2017). Both are the reasons the `treat` verifier requires an interaction test
rather than a subgroup p-value.

## 5. Roadmap

| step | what | why it matters | risk / open question |
|---|---|---|---|
| 1 | **Held-out and cross-cohort scoring** as a first-class reward mode (train on cohort A, score on B) | kills in-sample optimism | small public datasets limit power |
| 2 | **FDR across attempts** (Benjamini–Hochberg on the verdict p-values in memory) | makes "hits" honest | FDR is a property of the whole search, not one rule |
| 3 | **Calibration term** in `screen` / `enrich` rewards (Brier / calibration slope of a score built from the rule's odds ratio) | AUC alone hides miscalibration | requires a score, not only a binary flag |
| 4 | **New kinds**: `monitor`, `dose`, `order`, `refer`, `allocate` | covers the rest of the decision cycle | each needs longitudinal or action data |
| 5 | **LLM policy with tools** (`cohort_card`, `describe_feature`, `evaluate`) and GRPO-style group advantages | tests whether a language model can learn the rule grammar from the reward | compute; reward hacking of the process bonus |
| 6 | **Registry / EHR backends** (credentialed MIMIC-style databases; target-trial emulation) | moves from textbook trials to real-world evidence | confounding, missingness, IRB / DUA |
| 7 | **RL for the verifier's questions** (analysis-plan agent, critic) | same reward, different agent | evaluation of the agent, not only the rules |
| 8 | **Adversarial audit of the reward** (search for rules that maximise reward while being clinically absurd) | turns the mitigation table into a test suite | the audit itself is an optimisation problem |

## 6. Reading list (verified via OpenAlex, Dec 2026)

**RL with verifiable rewards**

- Shao Z. et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. 2024. doi:10.48550/arXiv.2402.03300
- Yu Q. et al. DAPO: An open-source LLM reinforcement learning system at scale. NeurIPS 2025. doi:10.52202/085713-3775
- Lambert N. O. et al. Tulu 3: Pushing frontiers in open language model post-training. 2025. doi:10.52202/087201-0007
- Skalse J. et al. Defining and characterizing reward hacking. NeurIPS 2022. doi:10.52202/068431-0687
- Gao L., Schulman J., Hilton J. Scaling laws for reward model overoptimization. ICML 2023. doi:10.48550/arXiv.2210.10760

**Causal inference, heterogeneity, policy learning**

- Hernán M. A., Robins J. M. Using big data to emulate a target trial when a randomized trial is not available. Am J Epidemiol 2016. doi:10.1093/aje/kwv254
- Wager S., Athey S. Estimation and inference of heterogeneous treatment effects using random forests. JASA 2018. doi:10.1080/01621459.2017.1319839
- Imai K., Ratkovic M. Estimating treatment effect heterogeneity in randomized program evaluation. Ann Appl Stat 2013. doi:10.1214/12-AOAS593
- Athey S., Wager S. Policy learning with observational data. Econometrica 2021. doi:10.3982/ECTA15732

**Subgroup analysis, prediction-model appraisal, evidence inflation**

- Dmitrienko A. et al. General guidance on exploratory and confirmatory subgroup analysis in late-stage clinical trials. J Biopharm Stat 2015. doi:10.1080/10543406.2015.1092033
- Kent D. M., Rothwell P. M., Ioannidis J. P. A. Assessing and reporting heterogeneity in treatment effects in clinical trials: a proposal. Trials 2010. doi:10.1186/1745-6215-11-85
- Ioannidis J. P. A. Why most discovered true associations are inflated. Epidemiology 2008. doi:10.1097/EDE.0b013e31818131e7
- Collins G. S. et al. TRIPOD+AI statement. BMJ 2024. doi:10.1136/bmj-2023-078378
- Wolff R. F. et al. PROBAST: a tool to assess the risk of bias and applicability of prediction model studies. Ann Intern Med 2018. doi:10.7326/M18-1376
- Steyerberg E. W. et al. Assessing the performance of prediction models: a framework for traditional and novel measures. Epidemiology 2009. doi:10.1097/EDE.0b013e3181c30fb2

**RL for clinical decisions**

- Raghu A. et al. Deep reinforcement learning for sepsis treatment. 2017. doi:10.48550/arXiv.1711.09602
