"""Tests for the decision verifiers (treat / screen / enrich), their rewards, and the real datasets."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from cohortgrad import (Cohort, Hypothesis, Table, Trace, reward_any, run_loop, verify_rule, BanditPolicy,
                        ExhaustivePolicy, grammar, reward, policy_verify, screen_verdict, enrich_verdict)
from cohortgrad.datasets import load_gbsg, load_heart, load_pbc, load_veteran
from cohortgrad.decision import DecisionGate
from cohortgrad.decision_reward import enrich_reward, policy_reward, screen_reward
from cohortgrad.loop import primitive_conditions
from cohortgrad.spec import Condition, SpecError
from cohortgrad.stats import auc_score, fisher_exact_greater, logit_fit, bootstrap_rmst_diff, kaplan_meier, rmst
from cohortgrad.verify import PolicyGate


def _h(kind, *conds, **kw):
    return Hypothesis(tuple(conds), kind=kind, **kw)


# ---------------------------------------------------------------------------
# spec: kinds
# ---------------------------------------------------------------------------
def test_kind_validation_and_identity():
    h = _h("screen", Condition("exang", "=="))
    assert h.kind == "screen" and h.key() != h.with_kind("enrich").key()
    assert h.with_kind("treat").kind == "treat" and h.with_kind("treat").conditions == h.conditions
    with pytest.raises(SpecError):
        Hypothesis.from_dict({"kind": "diagnose", "conditions": [{"feature": "x", "op": "=="}]})
    assert Hypothesis.from_dict({"conditions": [{"feature": "x", "op": "=="}]}).kind == "subgroup"


def test_kind_target_mismatch_is_unverifiable_and_scores_zero():
    tb = load_heart()
    v = verify_rule(_h("subgroup", Condition("exang", "==")), tb)
    assert not v.testable and "needs a cohort target" in v.reason
    assert reward_any(v, Trace(True, True, True)).total == 0.0
    co, _ = load_gbsg()
    v2 = verify_rule(_h("screen", Condition("er", ">=", 1)), co)
    assert not v2.testable and reward_any(v2, Trace(True, True, True)).total == 0.0


# ---------------------------------------------------------------------------
# stats helpers
# ---------------------------------------------------------------------------
def test_logit_fit_recovers_coefficient_and_se():
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.binomial(1, 0.4, n).astype(float)
    z = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-1.0 + 0.8 * x + 0.5 * z)))
    y = rng.binomial(1, p, n)
    fit = logit_fit(y, np.column_stack([np.ones(n), x, z]))
    assert fit.converged
    assert abs(fit.beta[1] - 0.8) < 0.2 and abs(fit.beta[2] - 0.5) < 0.15
    assert 0.03 < fit.se[1] < 0.3 and fit.pvalue(1) < 1e-3


def test_fisher_and_auc_basics():
    assert fisher_exact_greater(20, 5, 5, 20) < 1e-4
    assert fisher_exact_greater(5, 20, 20, 5) > 0.9
    y = np.array([0, 0, 1, 1])
    assert auc_score(y, np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.75)
    assert auc_score(y, np.ones(4)) == pytest.approx(0.5)


def test_bootstrap_rmst_diff_is_centred_on_point_estimate():
    rng = np.random.default_rng(1)
    n = 400
    g = rng.binomial(1, 0.5, n).astype(bool)
    t = rng.exponential(1.0 / np.where(g, 0.8, 1.2)) * 24
    e = rng.binomial(1, 0.8, n)
    point = rmst(kaplan_meier(t[g], e[g]), 24) - rmst(kaplan_meier(t[~g], e[~g]), 24)
    lo, hi = bootstrap_rmst_diff(t, e, g, tau=24, n_boot=200, seed=0)
    assert lo < point < hi and point > 0


# ---------------------------------------------------------------------------
# screen
# ---------------------------------------------------------------------------
def test_screen_verdict_on_real_heart_data():
    tb = load_heart()
    assert len(tb) == 303 and 0.4 < tb.prevalence < 0.5
    v = screen_verdict(_h("screen", Condition("exang", "==")), tb)
    assert v.testable and v.hit == "screen"
    assert v.tp + v.fn == v.n_pos and v.tp + v.fp == v.n_sel
    assert v.sensitivity == pytest.approx(v.tp / (v.tp + v.fn))
    assert v.specificity == pytest.approx(v.tn / (v.tn + v.fp))
    assert v.lr_pos == pytest.approx(v.sensitivity / (1 - v.specificity))
    assert v.lr_neg == pytest.approx((1 - v.sensitivity) / v.specificity)
    assert v.rule_out_rate == pytest.approx(1 - v.sensitivity)
    assert v.or_ > 3 and v.ci_excludes_one and v.p < 1e-10
    # a weak, non-specific rule (fasting blood sugar) does not earn a hit
    w = screen_verdict(_h("screen", Condition("fbs", "==")), tb)
    assert w.testable and w.hit == "none" and not w.ci_excludes_one
    r = screen_reward(v, Trace(True, True, True))
    assert r.gate == 1 and 7.0 < r.total <= 10.0
    assert screen_reward(w, Trace(True, True, True)).total == 0.0


def test_screen_reward_gate_and_malformed():
    tb = load_heart()
    v = screen_verdict(_h("screen", Condition("not_a_column", "==")), tb)
    assert not v.testable and "unknown feature" in v.reason
    assert screen_reward(v, Trace(True, True, True)).total == 0.0
    # the label column can never be used as a feature
    v2 = screen_verdict(_h("screen", Condition("label", "==")), tb)
    assert not v2.testable and "design column" in v2.reason
    # wrong kind on the verifier
    v3 = screen_verdict(_h("enrich", Condition("exang", "==")), tb)
    assert not v3.testable and "expected 'screen'" in v3.reason


def test_screen_reward_prefers_specific_test_ceteris_paribus():
    tb = load_heart()
    good = screen_verdict(_h("screen", Condition("thal", ">=", 6), Condition("exang", "==")), tb)
    broad = screen_verdict(_h("screen", Condition("chol", ">=", 210)), tb)
    rg, rb = screen_reward(good, Trace(True, True, True)), screen_reward(broad, Trace(True, True, True))
    assert good.lr_pos > 5 and rg.total > 8.0
    assert rb.total == 0.0 or rb.total < rg.total


# ---------------------------------------------------------------------------
# enrich
# ---------------------------------------------------------------------------
def test_enrich_verdict_on_real_pbc_data():
    tb = load_pbc()
    assert len(tb) == 312 and 30 <= tb.labels().sum() <= 36
    v = enrich_verdict(_h("enrich", Condition("bili", ">=", 3.4)), tb)
    assert v.testable and v.hit == "enrich"
    assert v.pos_sub + v.pos_comp == v.n_pos
    assert v.rate_sub == pytest.approx(v.pos_sub / v.n_sub)
    assert v.capture == pytest.approx(v.pos_sub / v.n_pos)
    assert v.rr == pytest.approx(v.rate_sub / v.rate_comp)
    assert v.rr_lo < v.rr < v.rr_hi and v.or_ > 3
    r = enrich_reward(v, Trace(True, True, True))
    assert r.gate == 1 and 7.0 < r.total <= 10.0
    # cholesterol is not a risk marker: no gate, no reward
    w = enrich_verdict(_h("enrich", Condition("chol", ">=", 310)), tb)
    assert w.testable and w.hit == "none" and enrich_reward(w, Trace(True, True, True)).total == 0.0
    # a perfect-separation rule is rejected by the support gate
    tiny = enrich_verdict(_h("enrich", Condition("prot", ">=", 11)), tb)
    assert not tiny.testable and ("too few events" in tiny.reason or "too small" in tiny.reason)


# ---------------------------------------------------------------------------
# treat (policy)
# ---------------------------------------------------------------------------
def test_policy_verdict_on_real_gbsg_data():
    co, tau = load_gbsg()
    assert len(co) == 686 and co.treated_col in co.columns
    pg = PolicyGate(tau=tau, n_boot=60)
    v = policy_verify(_h("treat", Condition("er", ">=", 1)), co, pg)
    assert v.testable and v.converged
    assert v.n_sub + v.n_comp == len(co)
    assert v.n_sub_treated + v.n_sub_control == v.n_sub
    assert v.hr_sub < 0.75 and v.p_sub < 0.01
    assert v.p_interaction is not None and v.p_interaction < 0.01
    # ratio = HR(unselected) / HR(selected): the drug works in ER-positive patients, not outside
    assert v.hr_ratio < 0.5 and v.hr_comp > 0.8 and v.hr_sub < v.hr_comp
    assert v.value is not None and v.surv_all_treated is not None
    assert v.tau == pytest.approx(tau)
    r = policy_reward(v, Trace(True, True, True))
    assert r.gate == 1 and r.total > 4.0 and r.S > 0.3
    # treat-none is the lower reference
    assert v.surv_none_treated is not None and v.surv_none_treated < v.surv_all_treated


def test_policy_verdict_gate_for_rules_without_interaction():
    co, tau = load_gbsg()
    pg = PolicyGate(tau=tau, n_boot=40)
    v = policy_verify(_h("treat", Condition("er", ">=", 10)), co, pg)
    assert v.testable and v.hit == "none"
    r = policy_reward(v, Trace(True, True, True))
    assert r.total == 0.0 and "interaction" in r.reason
    # a stratum-selection rule (menopause) has no treatment effect difference either
    v2 = policy_verify(_h("treat", Condition("meno", "==")), co, pg)
    assert v2.testable and v2.hit == "none" and policy_reward(v2, Trace(True, True, True)).total == 0.0


def test_policy_value_monotone_in_horizon():
    co, _ = load_gbsg()
    v60 = policy_verify(_h("treat", Condition("er", ">=", 1)), co, PolicyGate(tau=60.0, n_boot=20))
    v100 = policy_verify(_h("treat", Condition("er", ">=", 1)), co, PolicyGate(tau=100.0, n_boot=20))
    assert v60.surv_all_treated > v100.surv_all_treated > 0
    assert v60.value > v100.value


# ---------------------------------------------------------------------------
# reward dispatch
# ---------------------------------------------------------------------------
def test_reward_dispatch_and_zero_for_process_only():
    tb = load_heart()
    v = verify_rule(_h("screen", Condition("exang", "==")), tb)
    r = reward_any(v, Trace(True, True, True))
    assert r.total > 0 and r.P == pytest.approx(0.08 + 0.10 + 0.06)
    r0 = reward_any(v, Trace())
    assert r0.total < r.total and r0.P == 0.0
    # survival reward refuses a non-subgroup verdict
    co, _ = load_gbsg()
    vp = verify_rule(_h("treat", Condition("er", ">=", 1)), co, PolicyGate(tau=60.0, n_boot=10))
    assert reward(vp, Trace(True, True, True)).total == 0.0
    assert reward_any(vp, Trace(True, True, True)).total > 0.0


# ---------------------------------------------------------------------------
# loop over a Table and over kinds
# ---------------------------------------------------------------------------
def test_loop_on_table_screen_kind():
    tb = load_heart()
    m1 = run_loop(tb, ExhaustivePolicy(kind="screen", both_sides=True), budget=30, seed=0, kind="screen")
    m2 = run_loop(tb, ExhaustivePolicy(kind="screen", both_sides=True), budget=30, seed=0, kind="screen")
    assert [a.hypothesis.key() for a in m1.attempts] == [a.hypothesis.key() for a in m2.attempts]
    assert all(a.hypothesis.kind == "screen" for a in m1.attempts)
    assert m1.summary()["hits"] >= 1 and m1.best is not None
    s = m1.summary()
    assert s["hits"] == s["gated"] or s["hits"] <= s["gated"]
    d = json.loads(json.dumps(m1.attempts[0].verdict.to_dict(), default=str))
    assert "hypothesis" in d


def test_bandit_on_table_is_deterministic():
    tb = load_heart()
    p1, p2 = BanditPolicy(lr=0.15, kind="screen", both_sides=True), BanditPolicy(lr=0.15, kind="screen", both_sides=True)
    m1 = run_loop(tb, p1, budget=25, seed=3, kind="screen")
    m2 = run_loop(tb, p2, budget=25, seed=3, kind="screen")
    assert [a.hypothesis.key() for a in m1.attempts] == [a.hypothesis.key() for a in m2.attempts]
    assert np.allclose(p1.logits, p2.logits)
    assert all(a.reward.total >= 0 for a in m1.attempts)


def test_grammar_on_table_contains_both_directions_and_floor_cut():
    tb = load_pbc()
    prims = primitive_conditions(tb, both_sides=True)
    kinds = {(c.feature, c.op) for c in prims}
    assert ("bili", ">=") in kinds and ("albumin", "<=") in kinds and ("ascites", "==") in kinds
    hs = grammar(tb)
    assert len(hs) > len(prims)
    assert all(len(h.conditions) <= 2 for h in hs)


def test_loop_treat_kind_on_gbsg():
    co, tau = load_gbsg()
    # a tiny policy that proposes three named treatment rules
    class P:
        kind = "treat"

        def __init__(self):
            self.hs = [_h("treat", Condition("er", ">=", 1)), _h("treat", Condition("er", ">=", 10)), _h("treat", Condition("meno", "=="))]
            self.i = 0

        def propose(self, target, memory, rng):
            h = self.hs[min(self.i, len(self.hs) - 1)]
            self.i += 1
            return h, Trace(True, True, True)

    m = run_loop(co, P(), budget=3, seed=0, th=PolicyGate(tau=tau, n_boot=20))
    assert m.summary()["hits"] == 1
    assert m.best is not None and m.best.hypothesis.text().startswith("(treat)")
    assert m.attempts[0].reward.total > 4.0 and m.attempts[1].reward.total == 0.0


# ---------------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------------
def test_datasets_load_with_documented_shapes():
    co = load_veteran()
    assert len(co) == 137 and int(co.df[co.event_col].sum()) == 128
    co2, tau = load_gbsg()
    assert len(co2) == 686 and tau == 60.0 and set(np.unique(co2.df["treated"])) == {0.0, 1.0}
    assert {"er", "pgr", "meno"} <= set(co2.features)
    tb = load_pbc()
    assert len(tb) == 312 and tb.label_col == "label"
    assert "edema" not in tb.features and "stage" not in tb.features
    tb2 = load_heart()
    assert len(tb2) == 303 and tb2.meta("exang").kind == "binary" and tb2.meta("chol").kind == "continuous"
