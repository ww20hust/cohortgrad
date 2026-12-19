"""Reward model: turn a survival ``Verdict`` into a scalar in [0, 10] (or 0 when the gate fails).

Other recommendation kinds (``treat``, ``screen``, ``enrich``) use the same skeleton and weights
through ``cohortgrad.decision_reward``; ``reward_any`` dispatches by verdict type.

Design goals (and what each term is there to prevent)
-----------------------------------------------------
G1  eligibility gate (all-or-nothing)  — a rule that is malformed, too small, or whose 95 % CI
    includes 1 receives exactly 0 for every term, so effort cannot be farmed by "almost" rules.
S   statistical strength               — effect size (|ln HR|) and evidence (−log10 p), both capped
    and weighted 50/50 so that neither a tiny p-value on a huge effect nor a large effect on a
    lucky p dominates.
P   process reward                     — small bonuses for inspecting a feature before using it and
    for evaluating a draft rule with the cohort tool; this is what teaches tool use early, when
    statistical rewards are sparse.
B   balance                            — harmonic-mean balance of patients and deaths across the two
    groups.  Without it, the easiest way to get a large HR is a tiny subgroup.
A   separation                         — normalised area between the two Kaplan–Meier curves; a
    clinical effect should persist over follow-up, not just at one landmark.
D   treatment specificity              — only when a comparison arm exists: a strong interaction
    (subgroup HR differs between the two drugs) earns the predictive bonus.

R(H) = G · 10 · [ w1 · C·(0.65 + 0.35·B) + w2 · A + w3 · D ]
with C = 1 − exp(−(S + P)/τ) the saturating core.  Range 0 … 10.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field

from .verify import Verdict


@dataclass
class RewardWeights:
    # statistical core
    alpha: float = 0.5            # weight of effect size vs evidence inside S
    hr_span: float = 3.0          # |ln HR| = ln(hr_span) → effect-size term saturates at 1
    ev_cap: float = 4.0           # −log10 p ≥ ev_cap → evidence term saturates at 1
    # process bonuses (before saturation)
    rho_feature: float = 0.08     # called feature_detail at least once
    rho_cohort: float = 0.10      # called evaluate (cohort tool) at least once
    rho_reasoning: float = 0.06   # submitted a non-empty reasoning trace
    tau: float = 0.55             # saturation constant of C
    # final mixture
    w_stat: float = 0.60
    w_sep: float = 0.20
    w_spec: float = 0.20
    # separation / specificity shapes
    sep_hi: float = 0.25          # KM separation of 0.25 (area) counts as a full "A" term
    ratio_span: float = 2.0       # HR ratio (treated / control) = ratio_span → full effect part of D
    int_cap: float = 3.0          # −log10 p_interaction ≥ int_cap → full evidence part of D
    # decision rewards (screen / enrich / treat)
    screen_lr_cap: float = 5.0    # LR+ of 5 counts as a full rule-in yield in the screen reward
    max_reward: float = 10.0


@dataclass
class Trace:
    """What the policy did during one attempt (for the process terms)."""
    used_feature_detail: bool = False
    used_cohort_tool: bool = False
    has_reasoning: bool = False
    n_conditions: int = 0
    extra: dict = field(default_factory=dict)


@dataclass
class RewardBreakdown:
    total: float
    gate: int
    S: float = 0.0
    P: float = 0.0
    C: float = 0.0
    B: float = 0.0
    A: float = 0.0
    D: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _clip01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def reward(v: Verdict, trace: Trace | None = None, w: RewardWeights | None = None) -> RewardBreakdown:
    trace = trace or Trace()
    w = w or RewardWeights()

    # a hypothesis of another kind (treat / screen / enrich) is not scored by the survival reward
    kind = (v.hypothesis or {}).get("kind", "subgroup")
    if kind != "subgroup":
        return RewardBreakdown(0.0, 0, reason=f"rule kind {kind!r} is scored by its own verifier, not by the survival reward")

    # ---- G1: gate ----
    if v.hr is None or v.p is None or not v.converged:
        return RewardBreakdown(0.0, 0, reason=v.reason or "not estimable")
    if not v.ci_excludes_one:
        return RewardBreakdown(0.0, 0, reason="95% CI of HR includes 1")
    if not (math.isfinite(v.p) and v.p > 0 and math.isfinite(v.hr) and v.hr > 0):
        return RewardBreakdown(0.0, 0, reason="non-finite statistic")

    # ---- S: statistical strength ----
    eff = _clip01(abs(math.log(v.hr)) / math.log(w.hr_span))
    ev = _clip01(-math.log10(v.p) / w.ev_cap)
    S = w.alpha * eff + (1 - w.alpha) * ev

    # ---- P: process ----
    n_sub, n_comp = v.n_sub, v.n_comp
    n_tot = max(1, n_sub + n_comp)
    n1, n0 = n_sub / n_tot, n_comp / n_tot
    d_tot = max(1, v.deaths_sub + v.deaths_comp)
    d1, d0 = v.deaths_sub / d_tot, v.deaths_comp / d_tot
    b_pat = 4 * n1 * n0
    b_evt = 4 * d1 * d0
    B = 0.5 * (b_pat + b_evt)                       # ∈ (0, 1], 1 = perfectly balanced
    P = 0.0
    if trace.used_feature_detail:
        P += w.rho_feature
    if trace.used_cohort_tool:
        P += w.rho_cohort
    if trace.has_reasoning:
        P += w.rho_reasoning

    C = 1.0 - math.exp(-(S + P) / w.tau)
    core = C * (0.65 + 0.35 * B)

    # ---- A: KM separation ----
    A = _clip01((v.km_sep or 0.0) / w.sep_hi)

    # ---- D: treatment specificity ----
    D = 0.0
    if v.p_interaction is not None and v.hr_ratio is not None and v.hr_ratio > 0:
        ratio_part = _clip01(abs(math.log(v.hr_ratio)) / math.log(w.ratio_span))
        ev_part = _clip01(-math.log10(max(v.p_interaction, 1e-300)) / w.int_cap)
        # the subgroup HR on the comparison arm must not simply mirror the primary arm
        hr_alt = v.hr_joint_alt if v.hr_joint_alt is not None else 1.0
        same_sign = (v.hr > 1 and hr_alt > 1) or (v.hr < 1 and hr_alt < 1)
        attenuate = 1.0 if not same_sign else max(0.0, 1.0 - abs(math.log(hr_alt)) / max(abs(math.log(v.hr)), 1e-9))
        D = ratio_part * ev_part * attenuate

    total = w.max_reward * (w.w_stat * core + w.w_sep * A + w.w_spec * D)
    return RewardBreakdown(total=round(total, 6), gate=1, S=round(S, 4), P=round(P, 4),
                           C=round(C, 4), B=round(B, 4), A=round(A, 4), D=round(D, 4))


def group_advantages(rewards: list[float]) -> list[float]:
    """GRPO-style group-relative advantages: z-scored rewards inside one prompt group."""
    n = len(rewards)
    if n <= 1:
        return [0.0] * n
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    sd = math.sqrt(var)
    if sd < 1e-12:
        return [0.0] * n
    return [(r - mean) / sd for r in rewards]
