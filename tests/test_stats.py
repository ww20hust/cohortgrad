"""Tests for the survival primitives: Cox model, Kaplan–Meier, RMST, log-rank."""
import math

import numpy as np
import pytest

from cohortgrad.stats import FitError, cox_fit, kaplan_meier, km_eval, km_separation, logrank, rmst


def sim_ph(n=800, seed=0, beta=(0.7, -0.5)):
    rng = np.random.default_rng(seed)
    x1 = rng.binomial(1, 0.3, n)
    x2 = rng.normal(0, 1, n)
    lp = beta[0] * x1 + beta[1] * x2
    T = rng.exponential(1 / np.exp(lp))
    C = rng.exponential(4, n)
    t = np.minimum(T, C)
    e = (T <= C).astype(int)
    return t, e, np.column_stack([x1, x2]), x1, x2


def test_cox_gradient_matches_finite_differences():
    t, e, X, _, _ = sim_ph(n=300, seed=1)
    t = np.round(t, 1)                                   # force ties
    from cohortgrad.stats import _efron_terms
    rng = np.random.default_rng(3)
    for _ in range(3):
        b = rng.normal(0, 0.5, X.shape[1])
        ll, g, I = _efron_terms(t, e, X @ b, X)
        eps = 1e-6
        for j in range(X.shape[1]):
            bp = b.copy(); bp[j] += eps
            bm = b.copy(); bm[j] -= eps
            fd = (_efron_terms(t, e, X @ bp, X)[0] - _efron_terms(t, e, X @ bm, X)[0]) / (2 * eps)
            assert abs(fd - g[j]) < 1e-4 * max(1.0, abs(fd))


def test_cox_recovers_planted_effects():
    t, e, X, _, _ = sim_ph(n=1500, seed=2)
    r = cox_fit(t, e, X, ridge=0.0)
    assert r.converged
    assert abs(r.beta[0] - 0.7) < 0.2 and abs(r.beta[1] + 0.5) < 0.12
    assert r.pvalue(0) < 1e-4 and r.pvalue(1) < 1e-6
    hr, lo, hi = r.hr(0)
    assert lo < hr < hi and lo > 1.0
    assert hi - lo < 0.6                             # 95 % CI is tight with 1500 rows


def test_cox_single_binary_matches_logrank():
    t, e, X, x1, _ = sim_ph(n=900, seed=4)
    t = np.round(t, 1)
    r = cox_fit(t, e, x1[:, None], ridge=0.0)
    z = r.beta[0] / r.se[0]
    chi2, p = logrank(t, e, x1)
    # Score test (log-rank) and Wald test agree closely in large samples; with heavy ties (10 rows per
    # 0.1-unit bin) Efron and the hypergeometric variance differ by a fraction of a percent.
    assert abs(z * z - chi2) / chi2 < 0.05
    assert abs(math.log10(r.pvalue(0)) - math.log10(p)) < 0.2        # same evidence on the log scale


def test_cox_stratified_runs_and_agrees_in_direction():
    t, e, X, x1, _ = sim_ph(n=900, seed=5)
    strata = np.random.default_rng(0).integers(0, 3, len(t))
    r_strat = cox_fit(t, e, X, strata=strata, ridge=1e-4)
    r_plain = cox_fit(t, e, X, ridge=1e-4)
    assert r_strat.converged and r_plain.converged
    assert np.all(np.sign(r_strat.beta) == np.sign(r_plain.beta))
    assert np.all(np.isfinite(r_strat.se))


def test_cox_common_stratum_is_same_as_unstratified_for_one_group():
    t, e, X, _, _ = sim_ph(n=400, seed=6)
    r1 = cox_fit(t, e, X, ridge=0.0)
    r2 = cox_fit(t, e, X, strata=np.zeros(len(t)), ridge=0.0)
    assert np.allclose(r1.beta, r2.beta, atol=1e-6)


def test_cox_rejects_empty_or_eventless_data():
    with pytest.raises(FitError):
        cox_fit([1.0, 2.0], [0, 0], np.ones((2, 1)))
    with pytest.raises(FitError):
        cox_fit([], [], np.zeros((0, 1)))


def test_kaplan_meier_matches_closed_form():
    t = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 5.0])
    e = np.array([1, 1, 1, 0, 1, 0])
    km = kaplan_meier(t, e)
    # n at risk: t=1 → 6 (d=1); t=2 → 5 (d=2); t=4 → 2 (d=1)
    assert np.allclose(km.survival, [1.0, 5 / 6, (5 / 6) * (3 / 5), (5 / 6) * (3 / 5) * (1 / 2)], atol=1e-12)
    assert np.allclose(km.times, [0.0, 1.0, 2.0, 4.0])
    assert list(km.at_risk) == [6, 6, 5, 2]
    assert np.allclose(km_eval(km, [0.5, 1.0, 1.5, 4.0, 10.0]), [1.0, 5 / 6, 5 / 6, 0.25, 0.25])


def test_rmst_and_separation():
    t = np.array([1.0, 2.0, 3.0, 4.0])
    e = np.ones(4, dtype=int)
    km = kaplan_meier(t, e)
    # S: 1 on [0,1), 0.75 on [1,2), 0.5 on [2,3), 0.25 on [3,4), 0 after
    assert rmst(km, 2.5) == pytest.approx(1.0 + 0.75 + 0.25, abs=1e-12)
    assert rmst(km, 10.0) == pytest.approx(1.0 + 0.75 + 0.5 + 0.25)
    km0 = kaplan_meier(np.array([5.0]), np.array([0]))
    # against a curve that stays at 1, |S − 1| = 1 − S → mean separation = 1 − RMST/T
    assert km_separation(km, km0, horizon=4.0) == pytest.approx(1.0 - rmst(km, 4.0) / 4.0, rel=1e-9)
    assert 0.0 <= km_separation(km, km) < 1e-12


def test_rmst_equal_curves_zero_separation():
    km = kaplan_meier([1.0, 2.0, 3.0], [1, 0, 1])
    assert km_separation(km, km) == 0.0
