"""Tool functions a language-model policy can call.  Each returns plain text / dicts.

The process reward in ``reward.py`` gives small bonuses when these tools are used.  Nothing in
this module touches the reward: it only exposes the cohort and the verifier.
"""
from __future__ import annotations

import json

import numpy as np

from .cohort import Cohort
from .spec import Hypothesis, SpecError
from .stats import FitError, auc_score, cox_fit
from .table import Table
from .verifiers import verify_rule
from .verify import GateThresholds, PolicyVerdict, verify


def describe_feature(cohort, name: str) -> str:
    """Definition, scale and single-feature note for one feature (the 'feature-detail' tool).

    Works on a survival ``Cohort`` (univariate Cox note) and on a binary-outcome ``Table``
    (label rate in the feature-positive vs feature-negative patients).
    """
    is_table = isinstance(cohort, Table)
    if name not in cohort.columns:
        return f"Feature {name!r} does not exist in target {cohort.name!r}. Available features: {', '.join(cohort.features[:40])}…"
    if not is_table and name in (cohort.treated_col, cohort.alt_treated_col, cohort.time_col, cohort.event_col):
        return f"{name!r} is a design/outcome column and cannot be used in a hypothesis."
    if is_table and name == cohort.label_col:
        return f"{name!r} is the outcome label and cannot be used in a hypothesis."
    if not is_table and (name in cohort.strata or name in cohort.covariates):
        return f"{name!r} is an adjustment variable (covariate/stratum), not a hypothesis feature."
    if name not in cohort.features:
        return f"{name!r} is not an available feature of target {cohort.name!r}."
    m = cohort.meta(name)
    x = cohort.values(name)
    if m.kind == "binary":
        lines = [f"{name}: binary (1 = positive). Positive in {m.pos_rate:.1%} of patients."]
        if is_table:
            lines.append(_table_note(cohort, x == 1.0, "== 1"))
        else:
            lines.append(_single_feature_note(cohort, x == 1.0, "== 1"))
    else:
        qs = ", ".join(f"{q:.3g}" for q in m.quantiles)
        lines = [f"{name}: continuous. Quantiles (min, 5%, 25%, 50%, 75%, 95%, max): {qs}."]
        if m.near_constant:
            lines.append("Near-constant (> 97 % one value): cannot be used as a hypothesis feature.")
        else:
            med = m.quantiles[3]
            if is_table:
                lines.append(_table_note(cohort, x >= med, f">= {med:.3g} (median)"))
            else:
                lines.append(_single_feature_note(cohort, x >= med, f">= {med:.3g} (median)"))
    return " ".join(lines)


def _table_note(table: Table, flag, label: str) -> str:
    y = table.labels()
    m = flag
    n1, n0 = int(m.sum()), int((~m).sum())
    if min(n1, n0) < 5:
        return f"Univariate note for [{label}]: selects only {n1} patients; not estimable."
    r1 = float(y[m].mean()); r0 = float(y[~m].mean())
    rr = r1 / r0 if r0 > 0 else float("inf")
    auc = auc_score(y, np.where(m, rr, 1.0))
    return (f"Univariate note for [{label}]: n={n1} vs {n0}, label rate {r1:.1%} vs {r0:.1%}, "
            f"RR={rr:.2f}, AUC={auc:.3f}. Adjustment happens in evaluate().")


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


def evaluate(cohort, rule: dict | Hypothesis, thresholds=None) -> str:
    """Evaluate a draft rule on the cohort or table (the 'cohort' tool).  Returns a compact verdict as JSON text."""
    try:
        h = rule if isinstance(rule, Hypothesis) else Hypothesis.from_dict(rule)
    except SpecError as exc:
        return json.dumps({"ok": False, "error": str(exc)})
    v = verify_rule(h, cohort, thresholds)
    if isinstance(cohort, Table):
        if not v.testable:
            return json.dumps({"ok": False, "rule": h.text(), "reason": v.reason})
        d = v.to_dict()
        out = {"ok": True, "rule": h.text(), "kind": h.kind, "hit": v.hit}
        for k in ("n_sel", "tp", "fp", "n_sub", "pos_sub", "pos_comp", "sensitivity", "specificity", "ppv", "npv",
                  "lr_pos", "lr_neg", "rule_out_rate", "rr", "rr_lo", "rr_hi", "or_", "or_lo", "or_hi", "p", "capture", "auc"):
            if k in d and d[k] is not None:
                out[k] = round(d[k], 4) if isinstance(d[k], float) else d[k]
        return json.dumps(out)
    if isinstance(v, PolicyVerdict):
        if not v.testable:
            return json.dumps({"ok": False, "rule": h.text(), "reason": v.reason})
        out = {"ok": True, "rule": h.text(), "kind": h.kind, "hit": v.hit, "n_sel": v.n_sub, "n_unsel": v.n_comp}
        for k in ("hr_sub", "hr_sub_lo", "hr_sub_hi", "p_sub", "hr_comp", "hr_ratio", "p_interaction", "tau",
                  "surv_all_treated", "surv_none_treated", "value", "value_swapped", "gain", "gain_lo", "gain_hi",
                  "rmst_diff_sub", "rmst_diff_lo", "rmst_diff_hi", "balance"):
            val = getattr(v, k)
            if val is not None:
                out[k] = round(val, 4) if isinstance(val, float) else val
        return json.dumps(out)
    if v.hr is None:
        return json.dumps({"ok": False, "rule": h.text(), "reason": v.reason})
    out = {"ok": True, "rule": h.text(), "kind": h.kind, "hit": v.hit, "n_sub": v.n_sub, "n_comp": v.n_comp,
           "deaths_sub": v.deaths_sub, "deaths_comp": v.deaths_comp,
           "hr": round(v.hr, 3), "hr_ci": [round(v.hr_lo, 3), round(v.hr_hi, 3)], "p": v.p,
           "km_separation": round(v.km_sep, 3), "rmst_sub": round(v.rmst_sub, 2), "rmst_comp": round(v.rmst_comp, 2),
           "median_sub": v.median_sub, "median_comp": v.median_comp}
    if v.p_interaction is not None:
        out.update({"hr_ratio": round(v.hr_ratio, 3), "p_interaction": v.p_interaction})
    return json.dumps(out)


def cohort_card(cohort, max_features: int = 60) -> str:
    """A compact text description of the cohort or table to put in a prompt."""
    feats = []
    for f in cohort.features[:max_features]:
        m = cohort.meta(f)
        if m.kind == "binary":
            feats.append(f"{f} [binary; {m.pos_rate:.0%} positive]")
        else:
            feats.append(f"{f} [continuous; median {m.quantiles[3]:.3g}, range {m.quantiles[0]:.3g}–{m.quantiles[-1]:.3g}]")
    if isinstance(cohort, Table):
        head = f"Table {cohort.name}: {len(cohort)} patients, label {cohort.label_col!r} positive in {cohort.prevalence:.1%}."
    else:
        head = f"Cohort {cohort.name}: {len(cohort)} patients, adjusted for {cohort.covariates + cohort.strata}."
    return head + f" Features ({len(cohort.features)}): " + "; ".join(feats)
