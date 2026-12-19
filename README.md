# CohortGrad

**Quantify a recommendation with real patient data, and let the quantified result be the reinforcement-learning signal that improves the next one.**

A language model can propose a hundred clinical recommendations an hour — a subgroup worth testing, a
patient group that should get a drug, a triage rule for who needs confirmatory work-up, a high-risk
stratum worth enrolling first. What it rarely gets is an *honest score*. A judge model rewards what
sounds familiar; a wet-lab loop is too slow; but a real cohort or patient table is exactly the kind
of evidence that is cheap, plentiful and hard to argue with.

CohortGrad turns that observation into a small, complete system with **four kinds of recommendation
that share one rule language and one reward skeleton**:

```
 proposal (from a model)                           quantified verdict                    reward
 ───────────────────────                           ──────────────────                    ──────
 (subgroup) marker → different survival?      adjusted Cox HR, KM separation       R(H) ∈ [0, 10]
 (treat)    give the drug iff the rule holds? within-subgroup HR, interaction p,
                                              g-formula policy value at τ, RMST gain
 (screen)   flag these patients for work-up?  sensitivity, specificity, PPV, LR+/LR−
 (enrich)   these patients are higher risk?   risk ratio, capture, AUC
                      │                                    │                              │
                      └──────────── rule + kind ──────────┴──── gate · strength ─────────┘
                                                                   │
                                             policy update (GRPO-style group-relative
                                             advantages / REINFORCE) → next proposal
```

The reward is **verifiable**: anyone with the same data can recompute it to the last decimal. Half of
the design is about what the reward *refuses* to pay for, because a policy optimising a naive
statistic will find the cheapest way to satisfy it (a tiny subgroup, a lucky p-value, a rule that
flags everyone).

> `demo_out/` (synthetic data from `simulate_cohort`) and `demo_out/real/` (four public clinical
> datasets bundled in `data/raw/`, see [`data/SOURCES.md`](data/SOURCES.md)) are produced by the
> scripts in `scripts/`. No private patient data is used anywhere.

---

## Four kinds, one interface

| kind | question scored | target | hit requires |
|---|---|---|---|
| `subgroup` | do the selected treated patients have a different adjusted survival? | survival `Cohort` | Cox p < 0.05, HR ≤ 0.67 or ≥ 1.5, CI excludes 1 (plus interaction for *predictive*) |
| `treat` | should the drug be given to the selected patients and withheld from the rest? | two-arm survival `Cohort` | interaction p < 0.05, within-subgroup p < 0.01, HR ≤ 0.67 or ≥ 1.5 |
| `screen` | should the selected patients be flagged for the next step (refer / test / admit)? | binary-outcome `Table` | log-OR CI excludes 1, Fisher p < 0.05, and LR+ ≥ 2 (rule-in) **or** LR− ≥ 2 with ≤ 30 % missed cases (rule-out) |
| `enrich` | do the selected patients have a higher event rate than the rest? | binary-outcome `Table` | OR CI excludes 1, Fisher p < 0.05, risk ratio ≥ 2 |

```python
from cohortgrad import Hypothesis, verify_rule, reward_any, Trace
from cohortgrad.datasets import load_gbsg

cohort, tau = load_gbsg()                       # 686-patient breast-cancer trial (real data)
h = Hypothesis.from_dict({"kind": "treat", "conditions": [{"feature": "er", "op": ">=", "value": 1}]})
v = verify_rule(h, cohort)                      # PolicyVerdict: HR_sub, interaction, value, gain, RMST …
print(v.compact())
# [policy] selected 604/686 (d=254/45) HR_sub=0.63 [0.48,0.83] ratio=0.31 p_int=0.00073 value=0.591 (treat-all 0.581) gain=+0.010
print(reward_any(v, Trace(True, True, True)).total)   # 6.41
```

The same three lines work for a `Table` and a `screen` / `enrich` rule. `verify_rule` dispatches by
`kind`; `reward_any` dispatches by verdict type; `run_loop(target, policy, budget, kind=…)` runs the
policies on either target.

---

## What the real-data demo shows (1.7 s, four public datasets)

`python3 scripts/run_real_demo.py` → `demo_out/real/summary.json`

| dataset (n) | kind | example rules | what the reward says |
|---|---|---|---|
| **gbsg** breast cancer (686) | `treat` | hormonal therapy if ER ≥ 1 | **policy hit**, R = 6.41: within-subgroup HR 0.63, interaction p = 0.0007, 60-month value 0.591 vs. 0.581 treat-all / 0.437 treat-none |
| | | if ER ≥ 10; if ER ≥ 20 | 0: drug effective everywhere (HR 0.65, p = 0.007) but **no interaction** → not a *specific* policy |
| | | if PgR ≥ 20 | hit on statistics (interaction p = 0.03) but policy value is **worse** than treat-all (gain −0.022): second pillar A = 0, R = 5.83 |
| **heart** cardiology (303) | `screen` | flag if exercise angina (exang = 1) | **screen hit**, R = 8.70: sens 0.55, spec 0.86, LR+ 3.9, PPV 0.77 |
| | | flag if thallium ≥ 6 AND exang = 1 | hit, R = 8.73: LR+ 10.1, spec 0.96 — the reward pays for *specific* flags |
| | | flag if fasting glucose = 1 / cholesterol ≥ 240 | 0: OR CI includes 1 (or LR+ 1.24, no discrimination) |
| **pbc** cholangitis (312) | `enrich` | bilirubin ≥ 3.4 mg/dl | **enrich hit**, R = 8.12: 2-year death 27 % vs. 5 %, RR 5.5, captures 67 % of deaths |
| | | albumin ≤ 3.3; ascites = 1 | hits, R = 8.15 / 8.51 |
| | | alkaline phosphatase ≥ 872 (upper quartile) | 0: RR 1.04, OR CI includes 1 |
| **veteran** lung cancer (137) | `subgroup` | any cell-type subgroup | 0 for all: a 137-patient trial is underpowered after adjustment — the reward is silent when evidence is weak |

**Loop on a real table** (heart, 70/30 patient split, 40 attempts): uniform sampling over the depth-2
grammar finds 9 positive-reward rules, the REINFORCE bandit 6 (parity within noise, as on synthetic
data). Top training rules re-scored on the held-out 91 patients: the best rule (R = 8.42) keeps
R = 7.07; the second-ranked (R = 7.61) drops to **0**; the third (R = 7.54) rises to 7.87 (hit,
AUC 0.70) — ranking by reward is not a guarantee, which is why held-out scoring belongs in the
loop, not only in the appendix.

![Learning curve on the heart table](demo_out/real/fig_loop_heart.png)

---

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                         # 59 tests: survival stats, verifiers, rewards, loop, real datasets
python3 scripts/run_demo.py       # ~20 s, synthetic cohorts → demo_out/
python3 scripts/run_real_demo.py  # ~2 s, four real public datasets → demo_out/real/
```

---

## The rule language (`Hypothesis`)

A recommendation is one conjunction of conditions over named columns plus a `kind`:

```json
{"kind": "screen",
 "conditions": [{"feature": "thal", "op": ">=", "value": 6}, {"feature": "exang", "op": "=="}]}
```

- binary features: `==` (positive) or `!=` (negative); continuous features: `<=`, `>=`, `between`;
- a missing value never satisfies a condition; conditions are sorted and de-duplicated, so two
  phrasings of the same rule share one key (`key()`); `kind` is part of the identity;
- features are *learned from the data*: a 0/1 column is binary, anything else is continuous with
  empirical quantiles; a continuous feature with > 97 % one value is near-constant and rejected;
  thresholds must lie inside the observed range;
- design columns (`treated`, `alt_treated`, `label`, `time`, `event`) can never be conditions.
  For `subgroup` rules the adjustment covariates (age, performance status, stage …) are also
  excluded — they predict survival trivially and are not actionable markers. For `treat` rules they
  *are* allowed: "treat older patients" is a legitimate policy to test.

---

## Verifiers → verdicts

### `subgroup` — survival marker hypothesis (`verify`)

Adjusted Cox model (Efron ties, Newton–Raphson, ridge 1e-4): `Surv(time, event) ~ subgroup + covariates`;
Kaplan–Meier separation `A(H) = (1/T)∫|S₁ − S₀|`; RMST; optional treatment-by-subgroup interaction in
a treatment-stratified Cox model. **Hit**: p < 0.05, HR ≤ 0.67 or ≥ 1.5, CI excludes 1
(*predictive* if the interaction is also significant).

### `treat` — treatment policy (`policy_verify`)

For a two-arm cohort and a rule that selects the patients to treat:

1. **Support**: each of the four cells (selected / not × treated / control) needs ≥ 20 patients and
   ≥ 10 events.
2. **Within-subgroup effect**: Cox model inside the selected patients (stratified by the cohort's
   strata, adjusted for covariates): `hr_sub`, `p_sub`.
3. **Interaction** (unadjusted, arm-stratified): `h(t) = h₀,arm(t)·exp(β·B + δ·B·1[treated])`;
   `hr_comp = exp(β)`, `hr_ratio = hr_comp / hr_sub = exp(δ)`, `p_interaction`.
4. **Policy value**: the g-formula value at τ (default: 60th percentile of follow-up) if the drug is
   given *iff* the rule selects: `V(π) = P(B)·S(τ | selected, treated) + (1 − P(B))·S(τ | not, control)`,
   compared with `V(treat all)` and `V(treat none)`; `gain = V(π) − max(V(all), V(none))`; percentile
   bootstrap interval over patients; also the opposite rule (`value_swapped`) and the RMST difference
   inside the selected patients with its bootstrap interval.
5. **Hit (`policy`)**: interaction p < 0.05, within-subgroup p < 0.01, HR_sub ≤ 0.67 or ≥ 1.5.

### `screen` — triage / rule-out test (`screen_verdict`)

2×2 table of the flagged vs. unflagged patients against the label: `sensitivity`, `specificity`,
`ppv`, `npv`, `lr_pos = sens / (1 − spec)`, `lr_neg = (1 − sens) / spec`, `rule_out_rate = 1 − sens`,
risk ratio of being flagged with CI, one-sided Fisher exact p, logistic log-OR with covariates and
CI, and the AUC of the rule as a classifier. **Hit (`screen`)**: OR CI excludes 1, Fisher p < 0.05,
and it is a usable *rule-in* test (LR+ ≥ 2) or *rule-out* test (LR− ≥ 2 and misses ≤ 30 % of cases).

### `enrich` — high-risk subgroup (`enrich_verdict`)

Outcome rate in the selected vs. the rest: `rate_sub`, `rate_comp`, risk ratio (log CI), odds ratio
(logistic, CI), one-sided Fisher p, `capture = P(selected | label = 1)` (share of all events in the
subgroup), `ppv = rate_sub`, AUC. **Hit (`enrich`)**: OR CI excludes 1, Fisher p < 0.05, RR ≥ 2.

Every verdict keeps its inputs, counts, estimates, intervals and a plain-language `reason` when a
rule cannot be scored; `verdict.compact()` is a one-line summary; `verdict.to_dict()` is JSON-able.

---

## The reward → `RewardBreakdown`

One skeleton for all four kinds:

```
R = G · 10 · [ w_stat · C·(0.65 + 0.35·B)  +  w_sep · A  +  w_spec · D ],     C = 1 − exp(−(S + P)/τ)
```

| slot | `subgroup` | `treat` | `screen` | `enrich` |
|---|---|---|---|---|
| **G** gate | model estimable, CI excludes 1, hit | testable, hit = policy | testable, OR CI excludes 1 | testable, OR CI excludes 1 |
| **S** strength | ½·min(\|ln HR\|/ln 3, 1) + ½·min(−log10 p/4, 1) | \|ln HR_sub\|, −log10 p_int | \|ln OR\|, −log10 p | \|ln RR\|, −log10 p |
| **P** process | 0.08 feature tool + 0.10 cohort tool + 0.06 reasoning (same for every kind) | | | |
| **B** balance | harmonic balance of patients & deaths | of selected / not | flagged share & case capture | patients & events sub / comp |
| **A** second pillar | KM separation | **policy-value gain** over best uniform policy, saturating at +0.05 | AUC lift over 0.5 | AUC lift over 0.5 |
| **D** third pillar | treatment interaction | interaction ratio & evidence | LR+ (rule-in yield) × sensitivity | PPV × capture (enrichment yield) |

Weights: `w_stat = 0.60`, `w_sep = 0.20`, `w_spec = 0.20`, τ = 0.55; all in `RewardWeights`.
The gate is all-or-nothing: a rule that fails it earns **zero**, including no process bonus.

**What the reward wants the model to learn:** findings that are *strong* (S), *well-supported* (B),
*decision-relevant* beyond a uniform default (A) and *specific* (D) — and to use its tools along the
way (P). What it refuses to pay for: anything that fails the gate, tiny subgroups, p-value fishing,
or rules that look statistically impressive but do not improve on the obvious policy.

---

## The loop

`run_loop(target, policy, budget=50, kind=…)` runs sequential attempts on a `Cohort` or a `Table`.
Each attempt sees the full `Memory` (every earlier rule, verdict, reward); the reward itself only
ever looks at the current rule and the data.

| policy | what it does |
|---|---|
| `ExhaustivePolicy(kind=…, both_sides=…)` | walks the depth ≤ 2 grammar in a fixed order (brute-force baseline) |
| `BanditPolicy(kind=…, both_sides=…)` | samples a template bucket (single binary / two binaries / binary × continuous) from softmax logits; REINFORCE with z-scored sliding-window advantages every 5 attempts |

**Uniqueness.** Same canonical rule, the label-flipped partition (`X == 0` vs `X == 1`), or a
selection overlapping an earlier gated rule with Jaccard ≥ 0.95 → `duplicate`, not counted as a hit
(reward is still computed, because the statistics are real).

**Honest expectations.** On small public datasets the 3-parameter bandit is at parity with uniform
sampling (9 vs. 6 positive-reward rules on the heart split — noise). The learner this harness is
built for is a language model whose action space is combinatorial; the harness is what generalises.

### Plugging in a language model

```python
class LLMPolicy:
    kind = "screen"                                   # or "subgroup" / "treat" / "enrich"

    def propose(self, target, memory, rng) -> tuple[Hypothesis, Trace]:
        # 1. prompt with cohort_card(target) and a summary of memory (rules, verdicts, rewards)
        # 2. tools: describe_feature(target, name)  → quantiles, label rate / HR, univariate note
        #           evaluate(target, rule_dict)      → compact verdict JSON for a draft
        # 3. parse the final JSON rule → Hypothesis.from_dict(...)  (include "kind")
        # 4. return Trace(used_feature_detail=…, used_cohort_tool=…, has_reasoning=…)
    def update(self, target, memory, items): ...
```

For batch RL: `propose` N times per prompt, collect rewards, call `group_advantages(rewards)` — the
z-scored group advantages a GRPO-style update multiplies against log-probabilities. After an update
step, score the proposals on a **held-out split** before believing the improvement.

---

## Repository layout

```
cohortgrad/
├── src/cohortgrad/
│   ├── spec.py             Hypothesis / Condition / Comparison, kinds, canonical keys, validation
│   ├── cohort.py           survival Cohort + learned feature metadata
│   ├── table.py            binary-outcome Table (same feature metadata)
│   ├── stats.py            cox_fit (Efron, stratified), logit_fit, kaplan_meier, rmst, km_separation,
│   │                       bootstrap_rmst_diff, auc_score, fisher_exact_greater, logrank
│   ├── verify.py           subgroup verify() → Verdict; policy_verify() → PolicyVerdict
│   ├── decision.py         screen_verdict() → ScreenVerdict; enrich_verdict() → EnrichVerdict
│   ├── verifiers.py        verify_rule(): the kind → verifier registry
│   ├── reward.py           survival reward + RewardWeights + Trace + group_advantages
│   ├── decision_reward.py  screen / enrich / policy rewards; reward_any() dispatch
│   ├── loop.py             run_loop, Memory, ExhaustivePolicy, BanditPolicy, grammar
│   ├── tools.py            describe_feature / evaluate / cohort_card for LLM policies
│   ├── datasets.py         load_veteran / load_gbsg / load_pbc / load_heart
│   ├── simdata.py          simulate_cohort — synthetic cohorts with planted effects
│   └── plot.py             minimal matplotlib figures
├── data/raw/               four public datasets (provenance + checksums in data/SOURCES.md)
├── scripts/run_demo.py     synthetic demo: reward preferences, loop, predictive rule
├── scripts/run_real_demo.py real-data demo: four kinds on four datasets + held-out loop
├── docs/design.md          reward design, failure modes, what is NOT claimed
├── docs/research.md        the broader idea, reuse map, RLVR context, reading list
├── tests/                  59 tests
└── demo_out/               figures + summary.json (synthetic) and demo_out/real/ (real data)
```

---

## Limitations (short list; long version in [`docs/design.md`](docs/design.md))

- **Association, not causation.** `treat` rules on randomised trials (GBSG, PBC, veteran) are close
  to causal; on observational data they are a target-trial *emulation* and inherit its assumptions
  (Hernán & Robins, 2016). `screen` and `enrich` rules are diagnostic/prognostic associations.
- **Optimism when search and scoring share patients.** Score on a held-out split or a second cohort.
- **Multiplicity.** Hundreds of attempts at p < 0.05 find hits in noise; the reward is a training
  signal, not a discovery claim.
- **Reward gaming.** Gates and capped terms close the obvious shortcuts; a strong optimiser will
  look for the rest.
- **Small public datasets.** The demos show that the machinery works on real data; they are not
  evidence about any drug or biomarker.
- **Ordinal codes.** Multi-level categorical codes in the public tables (e.g. thallium scan) are
  treated as ordinal by the numeric rule language.

## References

See [`docs/research.md`](docs/research.md) §6 for the verified reading list (RL with verifiable
rewards, reward hacking, heterogeneous treatment effects, policy learning, subgroup analysis,
prediction-model appraisal) and [`data/SOURCES.md`](data/SOURCES.md) for dataset provenance.

## License

MIT — see [`LICENSE`](LICENSE). The bundled datasets keep their original licences (see `data/SOURCES.md`).
