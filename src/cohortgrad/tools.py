"""Tool functions a language-model policy can call.  Each returns plain text / dicts.

The process reward in ``reward.py`` gives small bonuses when these tools are used.  Nothing in
this module touches the reward: it only exposes the cohort and the verifier.
"""
from __future__ import annotations

import json

from .cohort import Cohort
from .spec import Hypothesis, SpecError
from .stats import FitError, cox_fit
from .verify import GateThresholds, verify


def describe_feature(cohort: Cohort, name: str) -> str:
    """Definition, scale and single-feature survival association of one feature (the 'feature-detail' tool)."""
    if name not in cohort.columns:
        return f"Feature {name!r} does not exist in cohort {cohort.name!r}. Available features: {', '.join(cohort.features[:40])}…"
    if name in (cohort.treated_col, cohort.alt_treated_col, cohort.time_col, cohort.event_col):
        return f"{name!r} is a design/outcome column and cannot be used in a hypothesis."
    if name in cohort.strata or name in cohort.covariates:
        return f"{name!r} is an adjustment variable (covariate/stratum), not a hypothesis feature."
    m = cohort.meta(name)
    x = cohort.values(name)
    if m.kind == "binary":
        lines = [f"{name}: binary (1 = altered/positive). Positive in {m.pos_rate:.1%} of patients."]
        lines.append(_single_feature_note(cohort, x == 1.0, "== 1"))
    else:
        qs = ", ".join(f"{q:.3g}" for q in m.quantiles)
        lines = [f"{name}: continuous. Quantiles (min, 5%, 25%, 50%, 75%, 95%, max): {qs}."]
        if m.near_constant:
            lines.append("Near-constant (> 97 % one value): cannot be used as a hypothesis feature.")
        else:
            med = m.quantiles[3]
            lines.append(_single_feature_note(cohort, x >= med, f">= {med:.3g} (median)"))
    return " ".join(lines)


def _single_feature_note(cohort: Cohort, flag, label: str) -> str:
    df = cohort.df
    t = df[cohort.time_col].to_numpy(dtype=float)
    e = df[cohort.event_col].to_numpy(dtype=int)
    trt = df[cohort.treated_col].fillna(0).to_numpy() == 1
    n1, n0 = int((flag & trt).sum()), int((~flag & trt).sum())
    if min(n1, n0) < 5:
        return f"Univariate note for [{label}]: subgroup has only {n1} treated patients; not estimable."
    try:
        r = cox_fit(t[trt], e[trt], flag[trt].astype(float)[:, None], ridge=1e-3)
        hr, lo, hi = r.hr(0)
        return (f"Univariate note for [{label}] (unadjusted Cox, treated arm): n={n1} vs {n0}, "
                f"HR={hr:.2f} [{lo:.2f}, {hi:.2f}], p={r.pvalue(0):.2g}. Adjusting for covariates happens in evaluate().")
    except FitError as exc:
        return f"Univariate note for [{label}]: model failed ({exc})."


def evaluate(cohort: Cohort, rule: dict | Hypothesis, thresholds: GateThresholds | None = None) -> str:
    """Evaluate a draft rule on the cohort (the 'cohort' tool).  Returns a compact verdict as JSON text."""
    try:
        h = rule if isinstance(rule, Hypothesis) else Hypothesis.from_dict(rule)
    except SpecError as exc:
        return json.dumps({"ok": False, "error": str(exc)})
    v = verify(h, cohort, thresholds)
    if v.hr is None:
        return json.dumps({"ok": False, "rule": h.text(), "reason": v.reason})
    out = {"ok": True, "rule": h.text(), "hit": v.hit, "n_sub": v.n_sub, "n_comp": v.n_comp,
           "deaths_sub": v.deaths_sub, "deaths_comp": v.deaths_comp,
           "hr": round(v.hr, 3), "hr_ci": [round(v.hr_lo, 3), round(v.hr_hi, 3)], "p": v.p,
           "km_separation": round(v.km_sep, 3), "rmst_sub": round(v.rmst_sub, 2), "rmst_comp": round(v.rmst_comp, 2),
           "median_sub": v.median_sub, "median_comp": v.median_comp}
    if v.p_interaction is not None:
        out.update({"hr_ratio": round(v.hr_ratio, 3), "p_interaction": v.p_interaction})
    return json.dumps(out)


def cohort_card(cohort: Cohort, max_features: int = 60) -> str:
    """A compact text description of the cohort to put in a prompt."""
    feats = []
    for f in cohort.features[:max_features]:
        m = cohort.meta(f)
        if m.kind == "binary":
            feats.append(f"{f} [binary; {m.pos_rate:.0%} positive]")
        else:
            feats.append(f"{f} [continuous; median {m.quantiles[3]:.3g}, range {m.quantiles[0]:.3g}–{m.quantiles[-1]:.3g}]")
    return (f"Cohort {cohort.name}: {len(cohort)} patients, adjusted for {cohort.covariates + cohort.strata}. "
            f"Features ({len(cohort.features)}): " + "; ".join(feats))
