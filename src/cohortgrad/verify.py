"""The cohort verifier: turn a hypothesis + a real cohort into a quantified verdict.

``verify`` is the only place where survival statistics are computed for scoring.  It never looks
at the hypothesis text — only at the subgroup it defines.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

from .cohort import Cohort
from .spec import Hypothesis, validate
from .stats import CoxResult, FitError, KMResult, cox_fit, kaplan_meier, km_separation, rmst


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
