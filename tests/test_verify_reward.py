"""Tests for spec validation, the verifier, and the reward model."""
import math

import numpy as np
import pytest

from cohortgrad import Cohort, Condition, GateThresholds, Hypothesis, RewardWeights, Trace, reward, simulate_cohort, verify
from cohortgrad.spec import Comparison, SpecError


def co_with(seed=1, n=500, **kw):
    co, truth = simulate_cohort(n, seed=seed, effects=kw.pop("effects", {}), name=f"t{seed}", **kw)
    return co, truth


# ---------------------------------------------------------------------------
# spec
# ---------------------------------------------------------------------------
def test_spec_is_canonical_and_deduplicates():
    a = Hypothesis.from_dict({"conditions": [{"feature": "tmb", "op": "<=", "value": 5}, {"feature": "CDKN2A", "op": "=="}]})
    b = Hypothesis.from_dict({"conditions": [{"feature": "CDKN2A", "op": "=="}, {"feature": "tmb", "op": "<=", "value": 5}, {"feature": "CDKN2A", "op": "=="}]})
    assert a.key() == b.key()
    assert a.text() == "CDKN2A == 1 AND tmb <= 5"
    assert "==" in a.text() and "<=" in a.text()


def test_spec_comparison_changes_identity():
    h1 = Hypothesis((Condition("CDKN2A", "=="),))
    h2 = Hypothesis((Condition("CDKN2A", "=="),), comparison=Comparison("A", "B"))
    assert h1.key() != h2.key()
    assert "[A vs B]" in h2.text()


@pytest.mark.parametrize("bad", [
    {}, {"conditions": []}, {"conditions": "x"}, {"conditions": [{"feature": "g"}]},
    {"conditions": [{"feature": "g", "op": "~="}]},
    {"conditions": [{"feature": "tmb", "op": ">="}]},
    {"conditions": [{"feature": "tmb", "op": ">=", "value": "high"}]},
    {"conditions": [{"feature": "tmb", "op": ">=", "value": float("nan")}]},
    {"conditions": [{"feature": "tmb", "op": "between", "value": 5, "upper": 5}]},
    {"conditions": [{"feature": "g", "op": "=="}] * 13},
])
def test_spec_rejects_malformed(bad):
    with pytest.raises(SpecError):
        Hypothesis.from_dict(bad)


# ---------------------------------------------------------------------------
# cohort metadata + validation
# ---------------------------------------------------------------------------
def test_feature_metadata_from_data():
    co, _ = co_with(1)
    assert co.meta("CDKN2A").kind == "binary" and 0 < co.meta("CDKN2A").pos_rate < 1
    assert co.meta("tmb").kind == "continuous" and len(co.meta("tmb").quantiles) == 7
    assert co.meta("lab_almost_empty").near_constant is True
    assert co.meta("rare_event").near_constant is False
    assert "age" not in co.features and "sex" not in co.features      # covariates/strata are not hypothesis features


def test_validate_reports_problems():
    co, _ = co_with(1)
    assert len(Hypothesis((Condition("CDKN2A", "=="),)).conditions) == 1
    v = verify(Hypothesis((Condition("nope", "=="),)), co)
    assert v.hr is None and "unknown feature" in v.reason
    v = verify(Hypothesis((Condition("CDKN2A", "<=", 1.0),)), co)
    assert "binary" in v.reason
    v = verify(Hypothesis((Condition("tmb", "=="),)), co)
    assert "continuous" in v.reason
    v = verify(Hypothesis((Condition("rare_event", "=="),)), co)
    assert v.hr is None and ("too rare" in v.reason or "too small" in v.reason)
    v = verify(Hypothesis((Condition("lab_almost_empty", ">=", 10),)), co)
    assert "near-constant" in v.reason
    v = verify(Hypothesis((Condition("tmb", ">=", 1e6),)), co)
    assert "outside the observed range" in v.reason
    v = verify(Hypothesis((Condition("treated", "=="),)), co)
    assert "design column" in v.reason


# ---------------------------------------------------------------------------
# verifier
# ---------------------------------------------------------------------------
def test_verify_recovers_planted_main_effect():
    co, _ = co_with(2, n=700, effects={"CDKN2A": 0.9, "RB1": -0.8})
    vp = verify(Hypothesis((Condition("CDKN2A", "=="),)), co)
    vn = verify(Hypothesis((Condition("RB1", "=="),)), co)
    assert vp.hit == "prognostic" and vp.hr > 1.5 and vp.p < 0.001
    assert vn.hit == "prognostic" and vn.hr < 0.67 and vn.p < 0.001
    for v in (vp, vn):
        assert v.converged and v.ci_excludes_one and v.testable
        assert v.n_sub + v.n_comp == len(co)
        assert 0 < v.km_sep < 1 and v.rmst_sub > 0 and v.rmst_comp > 0


def test_verify_null_rule_is_not_a_hit():
    co, _ = co_with(3, n=600, effects={})
    hits = 0
    for g in ("APC", "BRAF", "MET", "VHL", "RET"):
        v = verify(Hypothesis((Condition(g, "=="),)), co)
        hits += v.hit != "none"
    assert hits == 0


def test_verify_minimum_group_size_and_deaths():
    co, _ = co_with(4, n=300)
    # tmb above its 99th percentile → tiny subgroup
    hi = float(np.quantile(co.values("tmb"), 0.99)) - 1e-6
    v = verify(Hypothesis((Condition("tmb", ">=", hi),)), co)
    assert v.hr is None and "too small" in v.reason
    th = GateThresholds(min_patients=100)
    v = verify(Hypothesis((Condition("CDKN2A", "=="),)), co, th)
    assert v.hr is None and "too small" in v.reason


def test_verify_rewards_are_bounded_and_gate_is_zero():
    co, _ = co_with(5, n=600, effects={"CDKN2A": 1.0})
    tr = Trace(True, True, True)
    for f in ("CDKN2A", "KRAS", "TP53", "APC"):
        for op in ("==", "!="):
            v = verify(Hypothesis((Condition(f, op),)), co)
            r = reward(v, tr)
            assert 0.0 <= r.total <= 10.0
            if not v.ci_excludes_one:
                assert r.total == 0.0 and r.gate == 0
            else:
                assert r.gate == 1 and r.total > 0


def test_verify_predictive_rule():
    co, _ = co_with(6, n=1800, alternative=True, effects={"CDKN2A": -0.8})
    h = Hypothesis((Condition("CDKN2A", "=="),), comparison=Comparison("drugA", "drugB"))
    v = verify(h, co)
    assert v.converged and v.hr is not None and v.p_interaction is not None
    assert v.hr_ratio == pytest.approx(v.hr_joint_treated / v.hr_joint_alt, rel=1e-6)
    assert v.hit in ("prognostic", "predictive")
    # comparison requested but cohort has no alternative arm → rejected
    co2, _ = co_with(6, n=300)
    v2 = verify(h, co2)
    assert v2.hr is None and "alternative-treatment column" in v2.reason


# ---------------------------------------------------------------------------
# reward
# ---------------------------------------------------------------------------
def test_reward_is_monotone_in_evidence():
    co, _ = co_with(7, n=600, effects={"CDKN2A": 1.0})
    tr = Trace(True, True, True)
    w = RewardWeights()
    r_strong = reward(verify(Hypothesis((Condition("CDKN2A", "=="),)), co), tr, w)
    r_weak_effect = reward(verify(Hypothesis((Condition("FGFR1", "=="),)), co), tr, w)
    r_no_tool = reward(verify(Hypothesis((Condition("CDKN2A", "=="),)), co), Trace(), w)
    assert r_strong.total > r_weak_effect.total
    assert r_strong.total > r_no_tool.total                           # process reward matters


def test_reward_breakdown_fields_consistent():
    co, _ = co_with(8, n=700, effects={"CDKN2A": 1.1})
    v = verify(Hypothesis((Condition("CDKN2A", "=="),)), co)
    r = reward(v, Trace(True, False, True))
    w = RewardWeights()
    core = r.C * (0.65 + 0.35 * r.B)
    expected = w.max_reward * (w.w_stat * core + w.w_sep * r.A + w.w_spec * r.D)
    assert r.total == pytest.approx(expected, abs=1e-3)
    assert r.P == pytest.approx(w.rho_feature + w.rho_reasoning)
    assert 0.0 < r.B <= 1.0 and 0.0 <= r.S <= 1.0 and 0.0 <= r.A <= 1.0 and 0.0 <= r.D <= 1.0


def test_reward_prefers_balanced_subgroups_ceteris_paribus():
    """Take a real verdict, then shrink its subgroup counts to a tiny one with the same HR: the balance-weighted reward drops."""
    from cohortgrad.verify import Verdict
    base = dict(hypothesis={}, key="k", n_patients=500, n_sub=200, n_comp=300, deaths_sub=150, deaths_comp=200,
                hr=2.0, hr_lo=1.6, hr_hi=2.5, p=1e-6, km_sep=0.15, converged=True, testable=True, ci_excludes_one=True)
    big = reward(Verdict(**base), Trace(True, True, True))
    tiny = reward(Verdict(**{**base, "n_sub": 12, "n_comp": 488, "deaths_sub": 10, "deaths_comp": 340}), Trace(True, True, True))
    assert big.total > tiny.total and tiny.B < 0.2 and big.B > 0.8


def test_reward_specificity_term_only_with_interaction():
    # planted: protective on the cohort drug (alt = 0), harmful on the alternative drug (alt = 1)
    co, _ = co_with(9, n=1800, alternative=True, effects={"CDKN2A": -0.8}, alt_effects={"CDKN2A": 1.1})
    h = Hypothesis((Condition("CDKN2A", "=="),), comparison=Comparison("drugA", "drugB"))
    v = verify(h, co)
    assert v.p_interaction is not None and v.p_interaction < 1e-4
    assert v.hr_joint_treated < 1 < v.hr_joint_alt
    r = reward(v, Trace(True, True, True))
    assert r.D > 0.5
    h_nocmp = Hypothesis((Condition("CDKN2A", "=="),))
    r_nocmp = reward(verify(h_nocmp, co), Trace(True, True, True))
    assert r_nocmp.D == 0.0 and r.total > r_nocmp.total


def test_reward_specificity_is_small_when_effect_is_the_same_on_both_drugs():
    co, _ = co_with(10, n=1500, alternative=True, effects={"CDKN2A": -0.8})
    h = Hypothesis((Condition("CDKN2A", "=="),), comparison=Comparison("drugA", "drugB"))
    v = verify(h, co)
    r = reward(v, Trace(True, True, True))
    assert r.D < 0.1                                  # no interaction → no specificity bonus


def test_group_advantages():
    from cohortgrad.reward import group_advantages
    adv = group_advantages([1.0, 2.0, 3.0, 4.0])
    assert abs(sum(adv)) < 1e-9
    assert adv[0] < adv[-1]
    assert group_advantages([2.0, 2.0, 2.0]) == [0.0, 0.0, 0.0]
