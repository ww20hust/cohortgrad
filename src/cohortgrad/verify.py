"""The cohort verifier: turn a hypothesis + a real cohort into a quantified verdict.

``verify`` is the only place where survival statistics are computed for scoring.  It never looks
at the hypothesis text — only at the subgroup it defines.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from .cohort import Cohort
from .spec import Hypothesis, validate
from .stats import (CoxResult, FitError, KMResult, bootstrap_rmst_diff, cox_fit, kaplan_meier, km_eval, km_separation, rmst)


@dataclass
class GateThresholds:
    """Minimum support and the evidential thresholds that define a 'hit'.

    The defaults follow common practice for exploratory subgroup analysis; they are *not* tuned
    to inflate hit counts.  Reward shaping parameters live in ``cohortgrad.reward``.
    """
    min_patients: int = 10          # per group (subgroup and complement)
    min_events: int = 3             # observed deaths per group
    p_max: float = 0.05             # adjusted p below which the subgroup differs
    hr_low: float = 0.67            # HR <= hr_low  or  HR >= hr_high  → clinically meaningful size
    hr_high: float = 1.5
    min_quantile: float = 0.01      # binary features altered in < 1 % of patients cannot be a group
    max_quantile: float = 0.99      # …nor can the absence of a feature altered in > 99 %
    ridge: float = 1e-4             # small L2 penalty for numerical stability
    rmst_tau_months: float | None = 24.0


@dataclass
class Verdict:
    hypothesis: dict
    key: str
    n_patients: int                 # rows in the treated arm of this cohort
    n_sub: int = 0                  # subgroup size (treated arm)
    n_comp: int = 0                 # complement size
    deaths_sub: int = 0
    deaths_comp: int = 0
    hr: float | None = None         # adjusted hazard ratio of the subgroup (treated arm)
    hr_lo: float | None = None
    hr_hi: float | None = None
    p: float | None = None
    loglik_null: float | None = None
    loglik_alt: float | None = None
    km_sep: float | None = None     # normalised |area between KM curves| ∈ [0, 1]
    rmst_sub: float | None = None   # restricted mean survival time up to τ (months)
    rmst_comp: float | None = None
    median_sub: float | None = None
    median_comp: float | None = None
    # comparison arm (alternative treatment) — only when the hypothesis requests one
    n_alt: int = 0
    n_sub_alt: int = 0
    deaths_sub_alt: int = 0
    hr_joint_treated: float | None = None
    hr_joint_alt: float | None = None
    hr_ratio: float | None = None   # HR(treated) / HR(alt) = exp(δ)
    p_interaction: float | None = None
    converged: bool = False
    testable: bool = False          # passed counts & finite model
    ci_excludes_one: bool = False
    hit: str = "none"               # "none" | "prognostic" | "predictive"
    reason: str = ""                # why it failed (empty when the model was estimable)

    def to_dict(self) -> dict:
        return asdict(self)

    def compact(self) -> str:
        if self.hr is None:
            return f"[{self.hit}] n={self.n_sub}/{self.n_comp} {self.reason}"
        s = (f"[{self.hit}] n={self.n_sub}/{self.n_comp} d={self.deaths_sub}/{self.deaths_comp} "
             f"HR={self.hr:.2f} [{self.hr_lo:.2f},{self.hr_hi:.2f}] p={self.p:.2g} sep={self.km_sep:.3f}")
        if self.p_interaction is not None:
            s += f" | int p={self.p_interaction:.2g} ratio={self.hr_ratio:.2f}"
        return s


def _median(km: KMResult) -> float | None:
    below = np.where(km.survival <= 0.5)[0]
    return float(km.times[below[0]]) if len(below) else None


def _counts(mask: np.ndarray, event: np.ndarray) -> tuple[int, int]:
    return int(mask.sum()), int(event[mask].sum())


def verify(h: Hypothesis, cohort: Cohort, th: GateThresholds | None = None) -> Verdict:
    th = th or GateThresholds()
    v = Verdict(hypothesis=h.to_dict(), key=h.key(), n_patients=0)

    problems = validate(h, cohort)
    if problems:
        v.reason = "; ".join(problems[:3])
        return v

    df = cohort.df
    time_all = df[cohort.time_col].to_numpy(dtype=float)
    event_all = df[cohort.event_col].to_numpy(dtype=int)
    elig = cohort.eligible_mask(h)
    sub_all = cohort.subgroup_mask(h)
    trt = elig & ~sub_all
    # numerator: treated-arm rows only
    if h.comparison is None:
        treated_rows = elig
        alt_rows = np.zeros(len(df), dtype=bool)
    else:
        treated_rows = elig & (df[h.treated].fillna(0).to_numpy() == 1)
        alt_rows = elig & (df[h.alt_treated].fillna(0).to_numpy() == 1)
    v.n_patients = int(treated_rows.sum())

    sub = treated_rows & sub_all
    comp = treated_rows & ~sub_all
    v.n_sub, v.deaths_sub = _counts(sub, event_all)
    v.n_comp, v.deaths_comp = _counts(comp, event_all)
    v.n_alt = int(alt_rows.sum()) if h.comparison is not None else 0
    if h.comparison is not None:
        v.n_sub_alt, v.deaths_sub_alt = _counts(alt_rows & sub_all, event_all)

    if v.n_sub < th.min_patients or v.n_comp < th.min_patients:
        v.reason = f"group too small ({v.n_sub} / {v.n_comp} patients; need ≥ {th.min_patients} each)"
        return v
    if v.deaths_sub < th.min_events or v.deaths_comp < th.min_events:
        v.reason = f"too few deaths ({v.deaths_sub} / {v.deaths_comp}; need ≥ {th.min_events} each)"
        return v

    rows = sub | comp
    t = time_all[rows]
    e = event_all[rows]
    b = sub[rows].astype(float)
    Z = cohort.covar_frame(rows)                 # covariates (without intercept)
    X_alt = np.column_stack([b, Z])
    X_null = Z
    try:
        fit = cox_fit(t, e, X_alt, ridge=th.ridge)
        null = cox_fit(t, e, X_null if X_null.shape[1] else None, ridge=th.ridge)
    except FitError as exc:
        v.reason = f"model failed: {exc}"
        return v
    if not fit.converged or not np.all(np.isfinite(fit.se[:1])) or fit.se[0] <= 0:
        v.reason = "model did not converge / non-finite standard error"
        return v
    hr, lo, hi = fit.hr(0)
    if not np.all(np.isfinite([hr, lo, hi])):
        v.reason = "non-finite hazard ratio"
        return v
    v.hr, v.hr_lo, v.hr_hi = hr, lo, hi
    v.p = float(fit.pvalue(0))          # may underflow to 0.0 for overwhelming evidence; read as p < 1e-300

    v.loglik_alt, v.loglik_null = fit.loglik, null.loglik
    v.converged = True
    v.testable = True
    v.ci_excludes_one = bool(lo > 1.0 or hi < 1.0)

    km1 = kaplan_meier(t[b == 1], e[b == 1])
    km0 = kaplan_meier(t[b == 0], e[b == 0])
    horizon = float(max(t.max(), 1e-9))
    v.km_sep = km_separation(km1, km0, horizon=horizon)
    tau = min(th.rmst_tau_months, horizon) if th.rmst_tau_months else horizon
    v.rmst_sub, v.rmst_comp = rmst(km1, tau), rmst(km0, tau)
    v.median_sub, v.median_comp = _median(km1), _median(km0)

    # ---- hit classification (statistical support only; support thresholds are in reward.py) ----
    if v.ci_excludes_one and v.p < th.p_max and (hr <= th.hr_low or hr >= th.hr_high):
        v.hit = "prognostic"

    # ---- optional treatment-specificity (interaction) test ----
    if h.comparison is not None and v.testable:
        _interaction(h, cohort, v, time_all, event_all, sub_all, treated_rows, alt_rows, th)
        if v.hit == "prognostic" and v.p_interaction is not None and v.p_interaction < th.p_max:
            v.hit = "predictive"
    return v


def _interaction(h: Hypothesis, cohort: Cohort, v: Verdict, time_all, event_all, sub_all,
                 treated_rows, alt_rows, th: GateThresholds) -> None:
    """Treatment-by-subgroup interaction in a treatment-stratified Cox model (shared covariates)."""
    rows = treated_rows | alt_rows
    t = time_all[rows]
    e = event_all[rows]
    b = sub_all[rows].astype(float)
    a = alt_rows[rows].astype(float)             # 1 = alternative treatment, 0 = this cohort's treatment
    # Centring each covariate within its treatment stratum makes the stratum-specific baseline
    # hazard absorb the treatment main effect, so the covariate coefficient has a within-stratum
    # (conditional) interpretation without a no-interaction assumption.
    Z = cohort.covar_frame(rows, strata_mask=rows)
    # parameterisation: β = subgroup log-HR on the alternative arm, δ = difference on the cohort's arm
    X = np.column_stack([b, b * (1.0 - a), Z])
    try:
        fit = cox_fit(t, e, X, strata=a, ridge=th.ridge)
    except FitError as exc:
        v.reason = f"interaction model failed: {exc}"
        return
    if not fit.converged or not np.all(np.isfinite(fit.se[:2])) or np.any(fit.se[:2] <= 0):
        return
    v.hr_joint_alt = float(np.exp(fit.beta[0]))            # subgroup HR on alternative treatment
    v.hr_joint_treated = float(np.exp(fit.beta[0] + fit.beta[1]))  # subgroup HR on cohort treatment
    v.hr_ratio = float(np.exp(fit.beta[1]))                # treated / alt = exp(δ)
    v.p_interaction = fit.pvalue(1)


# ---------------------------------------------------------------------------
# Treatment-policy verifier: "give the drug to the patients the rule selects, not to the rest"
# ---------------------------------------------------------------------------
@dataclass
class PolicyGate:
    """Thresholds for the treatment-policy verifier."""
    min_patients: int = 20          # per subgroup arm (selected/treated, selected/control, …)
    min_events: int = 10            # events per subgroup arm
    p_max: float = 0.05             # interaction p threshold for a 'policy' hit
    p_sub_max: float = 0.01         # the drug must also be clearly effective (or harmful) in the selected group
    hr_low: float = 0.67            # benefit on the treated drug (HR ≤ hr_low) or harm (HR ≥ hr_high)
    hr_high: float = 1.5
    tau: float | None = None        # horizon of the value (cohort units); default = 80 % of follow-up
    ridge: float = 1e-4
    n_boot: int = 200               # bootstrap draws for the RMST-difference interval
    seed: int = 0


@dataclass
class PolicyVerdict:
    hypothesis: dict
    key: str
    kind: str = "treat"
    tau: float | None = None
    n_total: int = 0
    n_total_events: int = 0
    n_sub: int = 0                  # patients selected by the rule
    n_comp: int = 0                 # patients not selected
    events_sub: int = 0
    events_comp: int = 0
    deaths_sub: int = 0
    deaths_comp: int = 0
    n_sub_treated: int = 0
    n_sub_control: int = 0
    events_sub_treated: int = 0
    events_sub_control: int = 0
    # subgroup effect: adjusted HR of the drug within the selected patients (treated vs control)
    hr_sub: float | None = None
    hr_sub_lo: float | None = None
    hr_sub_hi: float | None = None
    p_sub: float | None = None
    # subgroup × treatment interaction (unadjusted, arm-stratified): HR(selected)/HR(not selected)
    hr_comp: float | None = None
    hr_ratio: float | None = None
    p_interaction: float | None = None
    # policy value: survival probability at tau if the drug is given iff the rule selects
    surv_all_treated: float | None = None   # value of "treat everyone"
    surv_none_treated: float | None = None  # value of "treat no one"
    value: float | None = None              # value of the rule
    value_swapped: float | None = None      # value of the opposite rule (treat the complement)
    gain: float | None = None               # value − surv_all_treated
    gain_swapped: float | None = None       # value_swapped − surv_all_treated
    gain_lo: float | None = None            # bootstrap interval of gain
    gain_hi: float | None = None
    harm_protected: float | None = None     # gain of the rule vs treating everyone
    rmst_diff_sub: float | None = None      # RMST(τ) treated − RMST(τ) control within the selected
    rmst_diff_lo: float | None = None
    rmst_diff_hi: float | None = None
    balance: float | None = None            # harmonic-mean balance of patients & events
    converged: bool = False
    testable: bool = False
    hit: str = "none"                       # "none" | "policy"
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def compact(self) -> str:
        if not self.testable:
            return f"[{self.hit}] n={self.n_sub}/{self.n_comp} {self.reason}"
        return (f"[{self.hit}] selected {self.n_sub}/{self.n_total} (d={self.deaths_sub}/{self.deaths_comp}) "
                f"HR_sub={self.hr_sub:.2f} [{self.hr_sub_lo:.2f},{self.hr_sub_hi:.2f}] "
                f"ratio={self.hr_ratio:.2f} p_int={self.p_interaction:.2g} "
                f"value={self.value:.3f} (treat-all {self.surv_all_treated:.3f}) gain={self.gain:+.3f}")


def _km_at(t: np.ndarray, e: np.ndarray, tau: float) -> float:
    """Kaplan–Meier survival probability at tau (0 if no events / empty)."""
    if len(t) == 0:
        return float("nan")
    km = kaplan_meier(t, e)
    return float(km_eval(km, tau))


def _policy_value(t: np.ndarray, e: np.ndarray, a: np.ndarray, select: np.ndarray, tau: float) -> float:
    """G-formula value of the rule 'treat iff select': S(tau | selected, treated) mixed with S(tau | not selected, control)."""
    s1 = _km_at(t[select & (a == 1)], e[select & (a == 1)], tau)
    s0 = _km_at(t[~select & (a == 0)], e[~select & (a == 0)], tau)
    if not np.isfinite(s1) or not np.isfinite(s0):
        return float("nan")
    return float(select.mean() * s1 + (~select).mean() * s0)


def policy_verify(h: Hypothesis, cohort: Cohort, th: PolicyGate | None = None) -> PolicyVerdict:
    th = th or PolicyGate()
    v = PolicyVerdict(hypothesis=h.to_dict(), key=h.key(), kind=h.kind)
    problems = validate(h, cohort)
    if problems:
        v.reason = "; ".join(problems[:3])
        return v
    df = cohort.df
    t_all = df[cohort.time_col].to_numpy(dtype=float)
    e_all = df[cohort.event_col].to_numpy(dtype=int)
    a_all = pd.to_numeric(df[h.treated], errors="coerce").fillna(0).to_numpy()
    if not set(np.unique(a_all)).issubset({0.0, 1.0}):
        v.reason = f"design column {h.treated!r} must be 0/1"
        return v
    a_all = a_all.astype(int)
    sub_all = cohort.subgroup_mask(h)
    n = len(df)
    v.n_total, v.n_total_events = int(n), int(e_all.sum())
    if len(np.unique(a_all)) < 2:
        v.reason = "cohort has only one treatment arm"
        return v

    v.n_sub, v.n_comp = int(sub_all.sum()), int((~sub_all).sum())
    v.events_sub, v.events_comp = int(e_all[sub_all].sum()), int(e_all[~sub_all].sum())
    v.deaths_sub, v.deaths_comp = v.events_sub, v.events_comp
    st, sc = sub_all & (a_all == 1), sub_all & (a_all == 0)
    ct, cc = ~sub_all & (a_all == 1), ~sub_all & (a_all == 0)
    v.n_sub_treated, v.n_sub_control = int(st.sum()), int(sc.sum())
    v.events_sub_treated, v.events_sub_control = int(e_all[st].sum()), int(e_all[sc].sum())
    counts = {"selected/treated": (v.n_sub_treated, v.events_sub_treated), "selected/control": (v.n_sub_control, v.events_sub_control),
              "not selected/treated": (int(ct.sum()), int(e_all[ct].sum())), "not selected/control": (int(cc.sum()), int(e_all[cc].sum()))}
    for nm, (cnt, ev) in counts.items():
        if cnt < th.min_patients:
            v.reason = f"cell too small: {nm} has {cnt} patients (need ≥ {th.min_patients})"
            return v
        if ev < th.min_events:
            v.reason = f"too few events: {nm} has {ev} (need ≥ {th.min_events})"
            return v

    # default horizon: the 60th percentile of observed follow-up (still inside every cell's support)
    tau = float(th.tau) if th.tau is not None else float(np.quantile(t_all, 0.6))
    v.tau = tau
    v.surv_all_treated = _km_at(t_all[a_all == 1], e_all[a_all == 1], tau)
    v.surv_none_treated = _km_at(t_all[a_all == 0], e_all[a_all == 0], tau)
    v.value = _policy_value(t_all, e_all, a_all, sub_all, tau)
    v.value_swapped = _policy_value(t_all, e_all, a_all, ~sub_all, tau)
    if np.isfinite(v.value) and np.isfinite(v.surv_all_treated):
        v.gain = float(v.value - v.surv_all_treated)
        v.gain_swapped = float(v.value_swapped - v.surv_all_treated)
        v.harm_protected = v.gain
        # bootstrap interval of the gain over patients
        rng = np.random.default_rng(th.seed)
        draws = []
        for _ in range(th.n_boot):
            idx = rng.integers(0, n, n)
            val = _policy_value(t_all[idx], e_all[idx], a_all[idx], sub_all[idx], tau)
            base = _km_at(t_all[idx][a_all[idx] == 1], e_all[idx][a_all[idx] == 1], tau)
            if np.isfinite(val) and np.isfinite(base):
                draws.append(val - base)
        if len(draws) >= 10:
            v.gain_lo, v.gain_hi = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))

    # ---- subgroup effect: adjusted Cox within the selected patients ----
    # within-subgroup Cox is stratified by the cohort's strata when they are given (each stratum
    # keeps its own baseline hazard) and adjusted for numeric covariates
    rows = sub_all
    Z = cohort.covar_frame(rows)
    if cohort.strata:
        strata_sub = cohort.df.loc[rows, cohort.strata[0]].astype(str).to_numpy()
    else:
        strata_sub = None
    X = np.column_stack([a_all[rows].astype(float), Z])
    try:
        fit = cox_fit(t_all[rows], e_all[rows], X, ridge=th.ridge, strata=strata_sub)
    except FitError as exc:
        v.reason = f"model failed: {exc}"
        return v
    if not fit.converged or not np.all(np.isfinite(fit.se[:1])) or fit.se[0] <= 0:
        v.reason = "model did not converge"
        return v
    v.hr_sub, v.hr_sub_lo, v.hr_sub_hi = fit.hr(0)
    v.p_sub = float(fit.pvalue(0))

    # ---- subgroup × treatment interaction (arm-stratified, no covariate adjustment) ----
    b = sub_all.astype(float)
    X_int = np.column_stack([b, b * a_all.astype(float)])
    try:
        inter = cox_fit(t_all, e_all, X_int, strata=a_all, ridge=th.ridge)
        if inter.converged and np.all(np.isfinite(inter.se[:2])) and np.all(inter.se[:2] > 0):
            v.hr_comp = float(np.exp(inter.beta[0]))
            v.hr_ratio = float(np.exp(inter.beta[1]))
            v.p_interaction = float(inter.pvalue(1))
    except FitError:
        pass

    # ---- RMST difference within the selected patients ----
    try:
        km1 = kaplan_meier(t_all[st], e_all[st])
        km0 = kaplan_meier(t_all[sc], e_all[sc])
        v.rmst_diff_sub = float(rmst(km1, tau) - rmst(km0, tau))
        v.rmst_diff_lo, v.rmst_diff_hi = bootstrap_rmst_diff(t_all[rows], e_all[rows], a_all[rows], tau=tau,
                                                             n_boot=th.n_boot, seed=th.seed)
    except FitError:
        pass

    ev_s, ev_c = v.events_sub, v.events_comp
    ev = max(1, ev_s + ev_c)
    v.balance = float(0.5 * (4 * (v.n_sub / n) * (v.n_comp / n) + 4 * (ev_s / ev) * (ev_c / ev)))
    v.converged = True
    v.testable = True
    if (v.p_interaction is not None and v.p_interaction < th.p_max and v.p_sub is not None and v.p_sub < th.p_sub_max
            and (v.hr_sub <= th.hr_low or v.hr_sub >= th.hr_high)):
        # the drug's effect in the selected patients is significant and different from the rest
        v.hit = "policy"
    return v


