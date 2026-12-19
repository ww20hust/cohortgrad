"""Survival analysis primitives used by the verifier — implemented from first principles with numpy.

* ``cox_fit``      — Cox proportional-hazards model (Efron tie handling, Newton–Raphson with a small
                     ridge penalty), optionally *stratified* (separate baseline hazard per stratum).
* ``kaplan_meier`` — product-limit estimator.
* ``rmst``         — restricted mean survival time (area under the Kaplan–Meier curve up to τ).
* ``logrank``      — two-group log-rank test (used in the test-suite to cross-check ``cox_fit``).

Everything returns plain dataclasses; nothing here knows about rewards or hypotheses.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as sps


class FitError(RuntimeError):
    """Raised when a model cannot be fitted (empty stratum, non-convergence, non-finite estimate…)."""


@dataclass
class CoxResult:
    beta: np.ndarray
    se: np.ndarray
    loglik: float
    converged: bool
    n: int
    n_events: int
    iterations: int

    @property
    def z(self) -> np.ndarray:
        return self.beta / np.where(self.se > 0, self.se, np.nan)

    def pvalue(self, j: int) -> float:
        return float(2.0 * sps.norm.sf(abs(self.z[j])))

    def hr(self, j: int) -> tuple[float, float, float]:
        se = float(self.se[j])
        return float(np.exp(self.beta[j])), float(np.exp(self.beta[j] - 1.96 * se)), float(np.exp(self.beta[j] + 1.96 * se))


def _efron_terms(time: np.ndarray, event: np.ndarray, eta: np.ndarray, X: np.ndarray):
    """Log partial likelihood, gradient and information matrix for one stratum (Efron ties).

    X has no intercept.  Returns (ll, grad, info).
    """
    n, p = X.shape
    order = np.argsort(-time, kind="mergesort")
    ts, es, xs = time[order], event[order], X[order]
    e = np.exp(eta[order] - eta.max())

    ut = np.unique(ts[es == 1])[::-1]                 # unique event times, descending
    K = len(ut)
    ll = 0.0
    grad = np.zeros(p)
    info = np.zeros((p, p))
    if K == 0:
        return ll, grad, info

    S0 = np.zeros(K)
    S1 = np.zeros((K, p))
    S2 = np.zeros((K, p, p))
    D0 = np.zeros(K)            # Σ_D exp(η)   (shifted)
    D1 = np.zeros((K, p))       # Σ_D x exp(η) (shifted)
    D2 = np.zeros((K, p, p))    # Σ_D x xᵀ exp(η) (shifted)
    M = np.zeros(K)             # number of tied deaths
    sum_eta_D = np.zeros(K)     # Σ_D η       (shifted)
    sum_x_D = np.zeros((K, p))  # Σ_D x       (unweighted)

    r0, r1, r2 = 0.0, np.zeros(p), np.zeros((p, p))
    ptr = 0
    eta_sorted = eta[order] - eta.max()
    for k, u in enumerate(ut):
        old_ptr = ptr
        j = ptr
        while j < n and ts[j] >= u:
            j += 1
        if j > old_ptr:
            Xc, ec = xs[old_ptr:j], e[old_ptr:j]
            r0 += float(ec.sum())
            r1 += ec @ Xc
            r2 += (Xc * ec[:, None]).T @ Xc
        S0[k], S1[k], S2[k] = r0, r1, r2
        # rows with ts == u are the tail of [old_ptr, j): find where that tail starts
        b0 = j
        while b0 > old_ptr and ts[b0 - 1] == u:
            b0 -= 1
        sel = es[b0:j] == 1
        if sel.any():
            Xd, ed = xs[b0:j][sel], e[b0:j][sel]
            D0[k] = float(ed.sum())
            D1[k] = ed @ Xd
            D2[k] = (Xd * ed[:, None]).T @ Xd
            M[k] = float(sel.sum())
            sum_eta_D[k] = float(eta_sorted[b0:j][sel].sum())
            sum_x_D[k] = Xd.sum(axis=0)
        ptr = j

    # ---- vectorised Efron terms over all (event time × tie index) pairs ----
    M_int = M.astype(int)
    tot = int(M_int.sum())
    if tot == 0:
        return 0.0, grad, info
    idx = np.repeat(np.arange(K), M_int)
    offsets = np.concatenate([[0], np.cumsum(M_int)[:-1]])
    j = np.arange(tot) - np.repeat(offsets, M_int)
    w = j / np.repeat(M, M_int)
    den = S0[idx] - w * D0[idx]
    if np.any(den <= 0):
        raise FitError("non-positive risk-set weight (numerical separation)")
    num = S1[idx] - w[:, None] * D1[idx]
    ratio = num / den[:, None]
    ll = float(sum_eta_D.sum() - np.log(den).sum())
    grad = sum_x_D.sum(axis=0) - ratio.sum(axis=0)
    info = ((S2[idx] - w[:, None, None] * D2[idx]) / den[:, None, None]).sum(axis=0) - ratio.T @ ratio
    return ll, grad, info


def cox_fit(time, event, X: np.ndarray | None = None, *, strata: np.ndarray | None = None,
            ridge: float = 1e-4, penalize: np.ndarray | None = None, max_iter: int = 60,
            tol: float = 1e-8) -> CoxResult:
    """Fit a Cox model by Newton–Raphson.

    Parameters
    ----------
    time, event : 1-D arrays
    X           : (n, p) design matrix **without intercept** (None → intercept-only model, p = 0;
                  only useful together with ``strata``)
    strata      : optional 1-D array of stratum labels; each stratum gets its own baseline hazard
                  and shares the coefficients.
    ridge       : L2 penalty on coefficients (stabilises small subgroups / weak separation)
    penalize    : boolean mask of coefficients to penalise (default: all)
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    n = len(time)
    if X is None:
        X = np.zeros((n, 0))
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    if strata is None:
        strata = np.zeros(n, dtype=int)
    strata = np.asarray(strata)
    if penalize is None:
        penalize = np.ones(p, dtype=bool)
    else:
        penalize = np.asarray(penalize, dtype=bool)

    groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    if any(len(g) == 0 for g in groups):
        raise FitError("empty stratum")
    n_events = int(event.sum())
    if n_events == 0:
        raise FitError("no events")

    beta = np.zeros(p)

    def evaluate(b):
        eta = X @ b
        ll, g, I = 0.0, np.zeros(p), np.zeros((p, p))
        for gidx in groups:
            l_, g_, I_ = _efron_terms(time[gidx], event[gidx], eta[gidx], X[gidx])
            ll += l_; g += g_; I += I_
        if p:
            ll -= 0.5 * ridge * float(np.sum(b[penalize] ** 2))
            g[penalize] -= ridge * b[penalize]
            I[np.ix_(penalize, penalize)] += ridge * np.eye(int(penalize.sum()))
        return ll, g, I

    ll, g, I = evaluate(beta)
    converged = p == 0
    it = 0
    for it in range(1, max_iter + 1):
        if p == 0:
            break
        try:
            step = np.linalg.solve(I, g)
        except np.linalg.LinAlgError:
            raise FitError("singular information matrix")
        if not np.all(np.isfinite(step)):
            raise FitError("non-finite Newton step")
        # damped Newton: halve the step until the penalised log-likelihood does not decrease
        t = 1.0
        for _ in range(30):
            cand = beta + t * step
            ll_new, g_new, I_new = evaluate(cand)
            if np.isfinite(ll_new) and ll_new >= ll - 1e-12:
                break
            t *= 0.5
        else:
            raise FitError("line search failed")
        delta = float(np.max(np.abs(cand - beta)))
        beta, ll, g, I = cand, ll_new, g_new, I_new
        if delta < tol:
            converged = True
            break
    if not np.all(np.isfinite(beta)):
        raise FitError("non-finite coefficients")
    try:
        cov = np.linalg.inv(I)
    except np.linalg.LinAlgError:
        raise FitError("singular information matrix at the optimum")
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return CoxResult(beta=beta, se=se, loglik=float(ll), converged=converged, n=n, n_events=n_events, iterations=it)


# ---------------------------------------------------------------------------
# Kaplan–Meier
# ---------------------------------------------------------------------------
@dataclass
class KMResult:
    times: np.ndarray       # step times (unique event times, ascending, starting at 0)
    survival: np.ndarray    # S(t) at each step time (right-continuous)
    at_risk: np.ndarray
    n: int
    n_events: int


def kaplan_meier(time, event) -> KMResult:
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    n = len(time)
    if n == 0:
        raise FitError("empty group")
    ut = np.unique(time[event == 1])
    at_risk0 = int((time >= 0).sum())
    # at risk at t: number with time >= t
    s = np.sort(time)
    surv = [1.0]
    ts = [0.0]
    ar = [at_risk0]
    cur = 1.0
    for t in ut:
        n_risk = int(n - np.searchsorted(s, t, side="left"))
        d = int(((time == t) & (event == 1)).sum())
        cur *= (1.0 - d / n_risk) if n_risk > 0 else 1.0
        ts.append(float(t)); surv.append(cur); ar.append(n_risk)
    return KMResult(np.array(ts), np.array(surv), np.array(ar), n=n, n_events=int(event.sum()))


def km_eval(km: KMResult, t):
    """Right-continuous step function value S(t)."""
    t = np.asarray(t, dtype=float)
    idx = np.searchsorted(km.times, t, side="right") - 1
    idx = np.clip(idx, 0, len(km.survival) - 1)
    return km.survival[idx]


def rmst(km: KMResult, tau: float) -> float:
    """Restricted mean survival time = ∫₀^τ S(t) dt."""
    if tau <= 0:
        return 0.0
    ts = km.times
    ss = km.survival
    area = 0.0
    for i in range(len(ts)):
        start = ts[i]
        if start >= tau:
            break
        end = ts[i + 1] if i + 1 < len(ts) else tau
        end = min(end, tau)
        area += ss[i] * (end - start)
    return float(area)


def km_separation(km1: KMResult, km0: KMResult, horizon: float | None = None) -> float:
    """A(H) = (1/T) ∫₀^T |S₁(t) − S₀(t)| dt ∈ [0, 1];  T = horizon or the larger of the two last follow-up times."""
    T = horizon if horizon is not None else float(max(km1.times[-1], km0.times[-1]))
    if T <= 0:
        return 0.0
    grid = np.unique(np.concatenate([km1.times, km0.times, [T]]))
    grid = grid[grid <= T]
    if grid[-1] < T:
        grid = np.append(grid, T)
    # step value on [grid[i], grid[i+1]) is S(grid[i])
    left = grid[:-1]
    widths = np.diff(grid)
    diff = np.abs(km_eval(km1, left) - km_eval(km0, left))
    return float(np.sum(diff * widths) / T)


def rmst_difference(km1: KMResult, km0: KMResult, tau: float) -> float:
    """RMST(τ) of group 1 minus RMST(τ) of group 0 (positive = group 1 lives longer up to τ)."""
    return rmst(km1, tau) - rmst(km0, tau)


def bootstrap_rmst_diff(time, event, group, *, tau: float, n_boot: int = 200, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for the difference in RMST(τ) between group 1 and group 0."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    g = np.asarray(group).astype(bool)
    n = len(time)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        t, e, b = time[idx], event[idx], g[idx]
        if not b.any() or b.all():
            continue
        try:
            draws.append(rmst_difference(kaplan_meier(t[b], e[b]), kaplan_meier(t[~b], e[~b]), tau))
        except FitError:
            continue
    if len(draws) < 10:
        return float("nan"), float("nan")
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


# ---------------------------------------------------------------------------
# Binary-outcome models (screening / enrichment verifiers)
# ---------------------------------------------------------------------------
@dataclass
class LogitResult:
    beta: np.ndarray
    se: np.ndarray
    loglik: float
    converged: bool
    n: int
    n_events: int

    def pvalue(self, j: int) -> float:
        z = self.beta[j] / self.se[j]
        return float(2.0 * sps.norm.sf(abs(z)))

    def odds_ratio(self, j: int) -> tuple[float, float, float]:
        se = float(self.se[j])
        return float(np.exp(self.beta[j])), float(np.exp(self.beta[j] - 1.96 * se)), float(np.exp(self.beta[j] + 1.96 * se))


def logit_fit(y, X: np.ndarray | None = None, *, ridge: float = 1e-4, max_iter: int = 60, tol: float = 1e-9) -> LogitResult:
    """Logistic regression by Newton–Raphson with a small L2 penalty.  X has no intercept column."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if X is None:
        X = np.zeros((n, 0))
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    if y.sum() == 0 or y.sum() == n:
        raise FitError("outcome has no variation")
    beta = np.zeros(p)

    def evaluate(b):
        eta = np.clip(X @ b if p else np.zeros(n), -30, 30)
        pr = 1.0 / (1.0 + np.exp(-eta))
        ll = float(np.sum(y * np.log(pr + 1e-300) + (1 - y) * np.log(1 - pr + 1e-300)) - 0.5 * ridge * float(np.sum(b ** 2)))
        g = X.T @ (y - pr) - ridge * b if p else np.zeros(0)
        w = pr * (1 - pr)
        I = (X * w[:, None]).T @ X + ridge * np.eye(p) if p else np.zeros((0, 0))
        return ll, g, I

    ll, g, I = evaluate(beta)
    converged = p == 0
    for _ in range(max_iter):
        if p == 0:
            break
        try:
            step = np.linalg.solve(I, g)
        except np.linalg.LinAlgError as exc:
            raise FitError("singular information matrix") from exc
        if not np.all(np.isfinite(step)):
            raise FitError("non-finite Newton step")
        t = 1.0
        for _ in range(30):
            cand = beta + t * step
            ll_new, g_new, I_new = evaluate(cand)
            if np.isfinite(ll_new) and ll_new >= ll - 1e-12:
                break
            t *= 0.5
        else:
            raise FitError("line search failed")
        delta = float(np.max(np.abs(cand - beta)))
        beta, ll, g, I = cand, ll_new, g_new, I_new
        if delta < tol:
            converged = True
            break
    try:
        cov = np.linalg.inv(I) if p else np.zeros((0, 0))
    except np.linalg.LinAlgError as exc:
        raise FitError("singular information matrix at the optimum") from exc
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return LogitResult(beta=beta, se=se, loglik=float(ll), converged=converged, n=n, n_events=int(y.sum()))


def fisher_exact_greater(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact test for [[a, b], [c, d]] (row 1 has the higher rate)."""
    table = np.array([[a, b], [c, d]], dtype=int)
    if (table < 0).any():
        return 1.0
    return float(sps.fisher_exact(table, alternative="greater")[1])


def auc_score(y, score) -> float:
    """Mann–Whitney AUC of a score for a binary outcome (ties count ½)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


# ---------------------------------------------------------------------------
# log-rank (test-suite cross-check)
# ---------------------------------------------------------------------------
def logrank(time, event, group) -> tuple[float, float]:
    """Two-group log-rank test → (chi2, p)."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    g = np.asarray(group).astype(bool)
    ut = np.unique(time[event == 1])
    O1 = E1 = V = 0.0
    for t in ut:
        at_risk = time >= t
        deaths = (time == t) & (event == 1)
        n = at_risk.sum()
        n1 = (at_risk & g).sum()
        d = deaths.sum()
        d1 = (deaths & g).sum()
        O1 += d1
        E1 += d * n1 / n
        if n > 1:
            V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    if V <= 0:
        return 0.0, 1.0
    chi2 = (O1 - E1) ** 2 / V
    return float(chi2), float(sps.chi2.sf(chi2, 1))
