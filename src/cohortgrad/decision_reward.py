"""Rewards for the binary-outcome and treatment-policy verifiers.

The same skeleton as the survival reward, so a policy sees one flat signal whatever the kind:

    R = G · 10 · [ w_stat · C·(0.65 + 0.35·B) + w_sep · A + w_spec · D ]
    C = 1 − exp(−(S + P) / τ)

where the meaning of each slot adapts to the decision (documented per function below):

=====================  ====================  =====================  =============================
kind                   S (statistical)       A (second pillar)      D (third pillar)
=====================  ====================  =====================  =============================
subgroup (survival)    |ln HR|, p             KM separation          treatment interaction
treat (policy)         |ln HR_sub|, p_int     policy-value gain      interaction ratio, p_int
screen (flag patients) |ln OR|, p             AUC lift over ½        LR+ (rule-in yield) × sens
enrich (high-risk sub) |ln RR|, p             AUC lift over ½        PPV × capture
=====================  ====================  =====================  =============================

All gates are all-or-nothing: a rule that cannot be scored, or whose association is not
statistically supported in the pre-specified direction, gets exactly zero — process bonuses are
only paid on top of a supported finding.
"""
from __future__ import annotations

import math

from .decision import EnrichVerdict, ScreenVerdict
from .reward import RewardBreakdown, RewardWeights, Trace, _clip01
from .verify import PolicyVerdict


def _process(trace: Trace, w: RewardWeights) -> float:
    p = 0.0
    if trace.used_feature_detail:
        p += w.rho_feature
    if trace.used_cohort_tool:
        p += w.rho_cohort
    if trace.has_reasoning:
        p += w.rho_reasoning
    return p


def _finish(S: float, P: float, B: float, A: float, D: float, w: RewardWeights) -> RewardBreakdown:
    C = 1.0 - math.exp(-(S + P) / w.tau)
    core = C * (0.65 + 0.35 * B)
    total = w.max_reward * (w.w_stat * core + w.w_sep * A + w.w_spec * D)
    return RewardBreakdown(total=round(total, 6), gate=1, S=round(S, 4), P=round(P, 4),
                           C=round(C, 4), B=round(B, 4), A=round(A, 4), D=round(D, 4))


def _balance(x1: int, n1: int, x2: int, n2: int) -> float:
    """Harmonic-mean balance of two proportions: 0.5·(4p₁p₀ + 4q₁q₀)."""
    p1 = x1 / max(1, n1); p0 = x2 / max(1, n2)
    return float(0.5 * (4 * p1 * p0 + 4 * p1 * p0))


# ---------------------------------------------------------------------------
# screen: flag patients for the next step
# ---------------------------------------------------------------------------
def screen_reward(v: ScreenVerdict, trace: Trace | None = None, w: RewardWeights | None = None) -> RewardBreakdown:
    trace = trace or Trace()
    w = w or RewardWeights()
    if not v.testable or v.p is None or v.or_ is None or v.log_or_lo is None:
        return RewardBreakdown(0.0, 0, reason=v.reason or "not estimable")
    if not v.ci_excludes_one or v.log_or_lo <= 0:
        return RewardBreakdown(0.0, 0, reason="odds ratio CI includes 1 (or points the wrong way)")
    if not (math.isfinite(v.p) and v.p > 0 and math.isfinite(v.log_or)):
        return RewardBreakdown(0.0, 0, reason="non-finite statistic")

    # S — evidence: association size (OR) and strength
    eff = _clip01(abs(v.log_or) / math.log(w.hr_span))
    ev = _clip01(-math.log10(v.p) / w.ev_cap)
    S = w.alpha * eff + (1 - w.alpha) * ev

    # B — how much of the population the decision touches (flagged share) and of the cases
    n = max(1, v.n)
    f = v.n_sel / n
    cap = v.tp / max(1, v.n_pos)
    big_enough = _clip01(f / 0.15)                # flagging < 15 % of patients is a niche test
    not_everything = _clip01((1.0 - f) / 0.30)    # flagging almost everyone is not a decision
    B = 0.5 * (4 * f * (1 - f) + 4 * cap * (1 - cap)) * (0.5 + 0.5 * min(big_enough, not_everything))

    # A — discrimination of the rule as a classifier: AUC lift over chance
    auc = v.auc if v.auc is not None else 0.5
    A = _clip01((auc - 0.5) / 0.20)

    # D — rule-in yield: likelihood ratio of a positive flag × sensitivity
    lr_pos = v.lr_pos or 1.0
    D = _clip01((lr_pos - 1.0) / (w.screen_lr_cap - 1.0)) * _clip01((v.sensitivity or 0.0) / 0.5)

    P = _process(trace, w)
    return _finish(S, P, B, A, D, w)


# ---------------------------------------------------------------------------
# enrich: select a high-risk subgroup
# ---------------------------------------------------------------------------
def enrich_reward(v: EnrichVerdict, trace: Trace | None = None, w: RewardWeights | None = None) -> RewardBreakdown:
    trace = trace or Trace()
    w = w or RewardWeights()
    if not v.testable or v.p is None or v.rr is None or v.or_lo is None:
        return RewardBreakdown(0.0, 0, reason=v.reason or "not estimable")
    if not v.ci_excludes_one or v.or_lo <= 1.0:
        return RewardBreakdown(0.0, 0, reason="odds ratio CI includes 1 (or points the wrong way)")
    if not (math.isfinite(v.p) and v.p > 0 and math.isfinite(v.rr) and v.rr > 0):
        return RewardBreakdown(0.0, 0, reason="non-finite statistic")

    # S — excess risk (RR) and evidence
    eff = _clip01(abs(math.log(v.rr)) / math.log(w.hr_span))
    ev = _clip01(-math.log10(v.p) / w.ev_cap)
    S = w.alpha * eff + (1 - w.alpha) * ev

    # B — balance of patients and of events between the enriched subgroup and the rest
    n = max(1, v.n); n_pos = max(1, v.n_pos)
    p1, p0 = v.n_sub / n, v.n_comp / n
    c1, c0 = v.pos_sub / n_pos, v.pos_comp / n_pos
    B = float(0.5 * (4 * p1 * p0 + 4 * c1 * c0))

    # A — discrimination: AUC lift over chance
    auc = v.auc if v.auc is not None else 0.5
    A = _clip01((auc - 0.5) / 0.20)

    # D — enrichment yield: PPV (how pure the selected group is) × capture (how many events it holds)
    D = _clip01((v.ppv or 0.0) / 0.5) * _clip01((v.capture or 0.0) / 0.5)

    P = _process(trace, w)
    return _finish(S, P, B, A, D, w)


# ---------------------------------------------------------------------------
# treat: give the drug to the selected patients only
# ---------------------------------------------------------------------------
def policy_reward(v: PolicyVerdict, trace: Trace | None = None, w: RewardWeights | None = None) -> RewardBreakdown:
    trace = trace or Trace()
    w = w or RewardWeights()
    if not v.testable or v.p_interaction is None or v.hr_sub is None or v.hr_ratio is None:
        return RewardBreakdown(0.0, 0, reason=v.reason or "not estimable")
    if not (math.isfinite(v.p_interaction) and math.isfinite(v.hr_sub) and v.hr_sub > 0):
        return RewardBreakdown(0.0, 0, reason="non-finite statistic")
    if v.hit != "policy":
        return RewardBreakdown(0.0, 0, reason="no significant treatment × subgroup interaction")

    # S — size of the treatment effect in the selected patients and evidence that it is specific
    eff = _clip01(abs(math.log(v.hr_sub)) / math.log(w.hr_span))
    ev = _clip01(-math.log10(max(v.p_interaction, 1e-300)) / w.int_cap)
    S = w.alpha * eff + (1 - w.alpha) * ev

    # B — balance of patients and events across selected / not selected
    B = v.balance if v.balance is not None else 0.5

    # A — decision value: does the rule beat the best uniform policy (treat all / treat none)?
    uniform = max(v.surv_all_treated or 0.0, v.surv_none_treated or 0.0)
    gain = (v.value or 0.0) - uniform
    A = _clip01(gain / 0.05)

    # D — drug specificity: how different the effect is from the unselected patients
    ratio_part = _clip01(abs(math.log(v.hr_ratio)) / math.log(w.ratio_span))
    D = 0.5 * ratio_part + 0.5 * ev

    P = _process(trace, w)
    return _finish(S, P, B, A, D, w)


def reward_any(v, trace: Trace | None = None, w: RewardWeights | None = None) -> RewardBreakdown:
    """Dispatch a verdict of any kind to its reward."""
    if isinstance(v, ScreenVerdict):
        return screen_reward(v, trace, w)
    if isinstance(v, EnrichVerdict):
        return enrich_reward(v, trace, w)
    if isinstance(v, PolicyVerdict):
        return policy_reward(v, trace, w)
    from .reward import reward as survival_reward
    return survival_reward(v, trace, w)
