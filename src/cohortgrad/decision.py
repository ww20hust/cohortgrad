"""Decision verifiers on a binary outcome: screening / triage tests and enrichment rules.

Both verifiers take a ``Table`` (one row per patient, a 0/1 ``label``) and a rule that selects
patients.  They never look at the hypothesis text — only at the patients its conditions pick out.

``screen``  — the selected patients are those the rule flags (e.g. "refer for confirmatory
              testing", "admit", "rule out").  The verifier reports the 2×2 table, sensitivity,
              specificity, PPV, NPV, likelihood ratios, the rule-out rate and a likelihood-ratio /
              odds-ratio test with CI.

``enrich``  — the selected patients are a high-risk subgroup (trial enrichment, outreach
              prioritisation).  The verifier reports the outcome rate in the subgroup vs the rest,
              risk ratio with CI, odds ratio with CI, the captured fraction of all events (PPV /
              sensitivity) and the AUC of the rule as a classifier.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .stats import FitError, auc_score, fisher_exact_greater, logit_fit
from .table import Table
from .spec import Hypothesis


@dataclass
class DecisionGate:
    """Support and evidence thresholds for the binary-outcome verifiers."""
    min_selected: int = 15          # patients the rule selects
    min_events_selected: int = 5    # positive labels among the selected patients
    min_unselected: int = 15        # patients the rule leaves out
    min_events_unselected: int = 5  # positive labels among the unselected patients
    alpha: float = 0.05             # Fisher exact p below which the rule is a hit
    lr_cap: float = 5.0             # likelihood ratio saturates at lr_cap
    min_lr_pos: float = 2.0         # rule-in test: LR+ = sens/(1−spec) ≥ 2
    min_lr_neg: float = 2.0         # rule-out test: LR− = (1−sens)/spec ≥ 2
    max_rule_out_rate: float = 0.30 # …and a rule-out test must not miss more than 30 % of true cases
    min_rr: float = 2.0             # enrichment: risk ratio of the selected subgroup vs the rest
    ridge: float = 1e-4


@dataclass
class ScreenVerdict:
    hypothesis: dict
    key: str
    n: int = 0
    n_pos: int = 0
    prevalence: float | None = None
    n_sel: int = 0
    tp: int = 0
    fp: int = 0
    n_unsel: int = 0
    fn: int = 0
    tn: int = 0
    sensitivity: float | None = None        # P(flag | label = 1) — fraction of cases captured
    specificity: float | None = None        # P(no flag | label = 0)
    ppv: float | None = None                # P(label = 1 | flagged)
    npv: float | None = None                # P(label = 0 | not flagged)
    lr_pos: float | None = None             # sensitivity / (1 − specificity)
    lr_neg: float | None = None             # (1 − sensitivity) / specificity
    rule_out_rate: float | None = None      # P(no flag | label = 1) = 1 − sensitivity
    rr: float | None = None                 # P(flag | label = 1) / P(flag | label = 0)
    rr_lo: float | None = None
    rr_hi: float | None = None
    p: float | None = None                  # one-sided Fisher exact test (flagged → higher risk)
    log_or: float | None = None             # log odds ratio, label ~ flag (+ covariates)
    log_or_lo: float | None = None
    log_or_hi: float | None = None
    or_: float | None = None                # exp(log_or)
    auc: float | None = None                # AUC of the rule as a classifier of the label
    converged: bool = False
    testable: bool = False
    ci_excludes_one: bool = False
    hit: str = "none"                       # "none" | "screen"
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def compact(self) -> str:
        if not self.testable:
            return f"[{self.hit}] n={self.n_sel}/{self.n_unsel} {self.reason}"
        return (f"[{self.hit}] flagged {self.n_sel}/{self.n} tp={self.tp} fp={self.fp} "
                f"sens={self.sensitivity:.2f} spec={self.specificity:.2f} ppv={self.ppv:.2f} "
                f"LR+={self.lr_pos:.2f} LR−={self.lr_neg:.2f} RR={self.rr:.2f} p={self.p:.2g}")


@dataclass
class EnrichVerdict:
    hypothesis: dict
    key: str
    n: int = 0
    n_pos: int = 0
    prevalence: float | None = None
    n_sub: int = 0
    n_comp: int = 0
    pos_sub: int = 0
    pos_comp: int = 0
    rate_sub: float | None = None           # P(label = 1 | selected)
    rate_comp: float | None = None          # P(label = 1 | not selected)
    rr: float | None = None                 # rate_sub / rate_comp
    rr_lo: float | None = None
    rr_hi: float | None = None
    or_: float | None = None
    or_lo: float | None = None
    or_hi: float | None = None
    p: float | None = None                  # one-sided Fisher exact test
    capture: float | None = None            # P(selected | label = 1): share of all events captured
    ppv: float | None = None                # = rate_sub
    auc: float | None = None                # AUC of the rule as a classifier of the label
    converged: bool = False
    testable: bool = False
    ci_excludes_one: bool = False
    hit: str = "none"                       # "none" | "enrich"
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def compact(self) -> str:
        if not self.testable:
            return f"[{self.hit}] n={self.n_sub}/{self.n_comp} {self.reason}"
        return (f"[{self.hit}] enriched {self.n_sub}/{self.n} events {self.pos_sub}/{self.pos_comp} "
                f"rate={self.rate_sub:.2f} vs {self.rate_comp:.2f} RR={self.rr:.2f} [{self.rr_lo:.2f},{self.rr_hi:.2f}] "
                f"p={self.p:.2g} capture={self.capture:.2f}")


def _rr_ci(a: int, n1: int, c: int, n0: int) -> tuple[float, float, float]:
    """Risk ratio (a/n1)/(c/n0) with a 95 % CI on the log scale (Haldane–Anscombe 0.5 correction when a cell is 0)."""
    if a == 0 or c == 0:
        a_, n1_, c_, n0_ = a + 0.5, n1 + 0.5, c + 0.5, n0 + 0.5
    else:
        a_, n1_, c_, n0_ = float(a), float(n1), float(c), float(n0)
    rr = (a_ / n1_) / (c_ / n0_)
    se = float(np.sqrt(1.0 / a_ - 1.0 / n1_ + 1.0 / c_ - 1.0 / n0_))
    return float(rr), float(np.exp(np.log(rr) - 1.96 * se)), float(np.exp(np.log(rr) + 1.96 * se))


def _log_or(y: np.ndarray, flag: np.ndarray, Z: np.ndarray, ridge: float):
    """Log odds ratio of the binary flag with an intercept and covariates Z (Z may have zero columns)."""
    ones = np.ones(len(y))
    X = np.column_stack([ones, flag.astype(float), Z]) if Z.shape[1] else np.column_stack([ones, flag.astype(float)])
    fit = logit_fit(y, X, ridge=ridge)
    if not fit.converged or not np.isfinite(fit.se[1]) or fit.se[1] <= 0:
        raise FitError("logistic model did not converge")
    return float(fit.beta[1]), float(fit.se[1])


# ---------------------------------------------------------------------------
# screen
# ---------------------------------------------------------------------------
def screen_verdict(h: Hypothesis, table: Table, th: DecisionGate | None = None,
                   covariates: tuple[str, ...] | list[str] = ()) -> ScreenVerdict:
    th = th or DecisionGate()
    v = ScreenVerdict(hypothesis=h.to_dict(), key=h.key())
    if h.kind != "screen":
        v.reason = f"rule kind is {h.kind!r}, expected 'screen'"
        return v
    problems = table.problems(h)
    if problems:
        v.reason = "; ".join(problems[:3])
        return v
    y = table.labels()
    sel = table.rule_mask(h)
    v.n, v.n_pos = int(len(y)), int(y.sum())
    v.prevalence = float(y.mean())
    tp = int((sel & (y == 1)).sum()); fp = int((sel & (y == 0)).sum())
    fn = int((~sel & (y == 1)).sum()); tn = int((~sel & (y == 0)).sum())
    v.tp, v.fp, v.fn, v.tn = tp, fp, fn, tn
    v.n_sel, v.n_unsel = tp + fp, fn + tn
    if v.n_sel < th.min_selected or v.n_unsel < th.min_unselected:
        v.reason = f"flagged / unflagged group too small ({v.n_sel} / {v.n_unsel}; need ≥ {th.min_selected} / {th.min_unselected})"
        return v
    if tp + fn < th.min_events_selected or tn + fp < th.min_events_unselected:
        v.reason = "too few positive (or negative) labels in the table"
        return v
    if tp < th.min_events_selected or fp < th.min_events_selected:
        v.reason = f"too few cases captured ({tp}) or false positives ({fp}); need ≥ {th.min_events_selected} each"
        return v
    if fn == 0 or tn == 0:
        v.reason = "perfect separation: sensitivity or specificity is 1, likelihood ratios not estimable"
        return v
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    ppv = tp / (tp + fp)
    npv = tn / (tn + fn)
    v.sensitivity, v.specificity, v.ppv, v.npv = float(sens), float(spec), float(ppv), float(npv)
    v.lr_pos = float(sens / max(1.0 - spec, 1e-9))
    v.lr_neg = float((1.0 - sens) / max(spec, 1e-9))
    v.rule_out_rate = float(1.0 - sens)
    # risk ratio of being flagged: P(flag | label=1) / P(flag | label=0) = sens / (1 − spec)
    v.rr, v.rr_lo, v.rr_hi = _rr_ci(tp, tp + fn, fp, fp + tn)
    v.p = fisher_exact_greater(tp, fp, fn, tn)
    v.auc = auc_score(y, np.where(sel, v.rr, 1.0))
    try:
        Z = table.covar_frame(np.ones(len(y), dtype=bool), covariates)
        lo, se = _log_or(y, sel, Z, th.ridge)
    except FitError as exc:
        v.reason = f"logistic model failed: {exc}"
        return v
    v.log_or, v.log_or_lo, v.log_or_hi = lo, lo - 1.96 * se, lo + 1.96 * se
    v.or_ = float(np.exp(lo))
    v.converged = True
    v.testable = True
    v.ci_excludes_one = bool(v.log_or_lo > 0.0)
    rule_in = v.lr_pos >= th.min_lr_pos
    rule_out = v.lr_neg >= th.min_lr_neg and v.rule_out_rate <= th.max_rule_out_rate
    if v.ci_excludes_one and v.p < th.alpha and (rule_in or rule_out):
        v.hit = "screen"
    return v


# ---------------------------------------------------------------------------
# enrich
# ---------------------------------------------------------------------------
def enrich_verdict(h: Hypothesis, table: Table, th: DecisionGate | None = None,
                   covariates: tuple[str, ...] | list[str] = ()) -> EnrichVerdict:
    th = th or DecisionGate()
    v = EnrichVerdict(hypothesis=h.to_dict(), key=h.key())
    if h.kind != "enrich":
        v.reason = f"rule kind is {h.kind!r}, expected 'enrich'"
        return v
    problems = table.problems(h)
    if problems:
        v.reason = "; ".join(problems[:3])
        return v
    y = table.labels()
    sub = table.rule_mask(h)
    v.n, v.n_pos = int(len(y)), int(y.sum())
    v.prevalence = float(y.mean())
    v.n_sub, v.n_comp = int(sub.sum()), int((~sub).sum())
    v.pos_sub = int((sub & (y == 1)).sum()); v.pos_comp = int((~sub & (y == 1)).sum())
    if v.n_sub < th.min_selected or v.n_comp < th.min_unselected:
        v.reason = f"subgroup / complement too small ({v.n_sub} / {v.n_comp}; need ≥ {th.min_selected} / {th.min_unselected})"
        return v
    if v.pos_sub < th.min_events_selected or v.pos_comp < th.min_events_unselected:
        v.reason = f"too few events ({v.pos_sub} / {v.pos_comp}; need ≥ {th.min_events_selected} / {th.min_events_unselected})"
        return v
    v.rate_sub = float(v.pos_sub / v.n_sub)
    v.rate_comp = float(v.pos_comp / v.n_comp)
    v.ppv = v.rate_sub
    v.capture = float(v.pos_sub / max(v.n_pos, 1))
    v.rr, v.rr_lo, v.rr_hi = _rr_ci(v.pos_sub, v.n_sub, v.pos_comp, v.n_comp)
    v.p = fisher_exact_greater(v.pos_sub, v.n_sub - v.pos_sub, v.pos_comp, v.n_comp - v.pos_comp)
    v.auc = auc_score(y, np.where(sub, v.rr, 1.0))
    try:
        Z = table.covar_frame(np.ones(len(y), dtype=bool), covariates)
        lo, se = _log_or(y, sub, Z, th.ridge)
    except FitError as exc:
        v.reason = f"logistic model failed: {exc}"
        return v
    v.or_, v.or_lo, v.or_hi = float(np.exp(lo)), float(np.exp(lo - 1.96 * se)), float(np.exp(lo + 1.96 * se))
    v.converged = True
    v.testable = True
    v.ci_excludes_one = bool(v.or_lo > 1.0)
    if v.ci_excludes_one and v.p < th.alpha and v.rr >= th.min_rr:
        v.hit = "enrich"
    return v
