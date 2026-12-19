"""Demo on four real public datasets: the same reward skeleton, four kinds of recommendation.

    PYTHONPATH=src python3 scripts/run_real_demo.py

  A. veteran (survival, randomised lung-cancer trial)  → subgroup
  B. gbsg    (survival, breast-cancer trial)            → treat   (who should get hormonal therapy)
  C. heart   (cross-sectional cardiology cohort)        → screen  (who should be flagged for testing)
  D. pbc     (randomised hepatology trial, 2-y outcome) → enrich  (who belongs in a high-risk stratum)
  E. the loop on a real dataset: uniform sampling vs. a REINFORCE bandit on the 303-patient table

Every number is computed from the data files in data/raw; nothing is simulated.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from cohortgrad import BanditPolicy, Cohort, Hypothesis, Table, Trace, grammar, reward, run_loop, verify
from cohortgrad.datasets import load_gbsg, load_heart, load_pbc, load_veteran
from cohortgrad.decision_reward import reward_any
from cohortgrad.plot import plot_curve
from cohortgrad.spec import Condition
from cohortgrad.verifiers import verify_rule

OUT = ROOT / "demo_out" / "real"
OUT.mkdir(parents=True, exist_ok=True)
TR = Trace(used_feature_detail=True, used_cohort_tool=True, has_reasoning=True)
results: dict = {}


def _rule(kind: str, *conds: Condition) -> Hypothesis:
    return Hypothesis(tuple(conds), kind=kind)


def _split_tv(target, frac_test: float = 0.3, seed: int = 0):
    """Patient-level train/test split (returns row-index masks)."""
    rng = np.random.default_rng(seed)
    n = len(target)
    perm = rng.permutation(n)
    k = int(round((1 - frac_test) * n))
    tr = np.zeros(n, dtype=bool); te = np.zeros(n, dtype=bool)
    tr[perm[:k]] = True; te[perm[k:]] = True
    return tr, te


def _subset(target, mask, name: str | None = None):
    df = target.df.loc[mask].reset_index(drop=True)
    if isinstance(target, Table):
        return Table(df, name=name or target.name, label=target.label_col, exclude=target.exclude)
    return Cohort(df, name=name or target.name, covariates=target.covariates, strata=target.strata,
                  features=target.features, require_alt=target.require_alt)


def _fmt(v, nd=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return round(float(v), nd)


def _row(label, h, v, r):
    d = v.to_dict()
    keep = {k: (_fmt(val, 4) if isinstance(val, float) else val) for k, val in d.items() if k not in ("hypothesis",)}
    return {"label": label, "rule": h.text(), "kind": h.kind, "verdict": keep, "reward": r.to_dict()}


# ---------------------------------------------------------------------------
# A. veteran — a real randomised trial, survival subgroup
# ---------------------------------------------------------------------------
def part_a():
    print("A. veteran — survival verifier on a randomised lung-cancer trial (n=137)")
    co = load_veteran()
    print(f"   cohort: {len(co)} patients, {int(co.df[co.event_col].sum())} deaths, features {co.features}")
    rules = {
        "celltype_smallcell == 1": _rule("subgroup", Condition("celltype_smallcell", "==")),
        "celltype_squamous == 1": _rule("subgroup", Condition("celltype_squamous", "==")),
        "celltype_adeno == 1": _rule("subgroup", Condition("celltype_adeno", "==")),
        "celltype_large == 1": _rule("subgroup", Condition("celltype_large", "==")),
        "prior_therapy == 1": _rule("subgroup", Condition("prior_therapy", "==")),
    }
    for nm, h in rules.items():
        v = verify(h, co); r = reward(v, TR)
        print(f"   {nm:<26} {v.compact()}  R={r.total:.2f}")
    print("   (a 137-patient trial is underpowered for cell-type subgroups once adjusted: every rule correctly scores 0)")
    results["A_veteran"] = {"n": len(co), "events": int(co.df[co.event_col].sum()),
                             "rules": [_row(nm, h, verify(h, co), reward(verify(h, co), TR)) for nm, h in rules.items()]}


# ---------------------------------------------------------------------------
# B. gbsg — who should get hormonal therapy?  (treat)
# ---------------------------------------------------------------------------
def part_b():
    print("B. gbsg — treatment-policy verifier on a breast-cancer trial (n=686)")
    co, tau = load_gbsg()
    from cohortgrad.verify import PolicyGate
    pg = PolicyGate(tau=tau, n_boot=200)
    cands = [
        ("treat if er >= 1", ("er >= 1",), (Condition("er", ">=", 1),)),
        ("treat if er >= 10", ("er >= 10",), (Condition("er", ">=", 10),)),
        ("treat if er >= 20", ("er >= 20",), (Condition("er", ">=", 20),)),
        ("treat if pgr >= 20", ("pgr >= 20",), (Condition("pgr", ">=", 20),)),
        ("treat if pgr >= 50", ("pgr >= 50",), (Condition("pgr", ">=", 50),)),
        ("treat if meno == 1", ("meno == 1",), (Condition("meno", "=="),)),
        ("treat if nodes >= 10", ("nodes >= 10",), (Condition("nodes", ">=", 10),)),
        ("treat if er >= 1 & pgr >= 20", ("er >= 1", "pgr >= 20"), (Condition("er", ">=", 1), Condition("pgr", ">=", 20))),
        ("treat if er >= 10 & pgr >= 20", ("er >= 10", "pgr >= 20"), (Condition("er", ">=", 10), Condition("pgr", ">=", 20))),
    ]
    rows = []
    for nm, _, cs in cands:
        h = _rule("treat", *cs)
        v = verify_rule(h, co, pg); r = reward_any(v, TR)
        ptxt = "" if v.p_sub is None else f"{v.p_sub:.1e}"
        itxt = "" if v.p_interaction is None else f"{v.p_interaction:.4f}"
        print(f"   {nm:<32} {v.hit:<7} HR_sub={_fmt(v.hr_sub)} p_sub={ptxt:<6} ratio={_fmt(v.hr_ratio)} p_int={itxt:<7} "
              f"value={_fmt(v.value, 3)} gain={_fmt(v.gain, 3)}  R={r.total:.2f}")
        rows.append(_row(nm, h, v, r))
    base = verify_rule(_rule("treat", Condition("er", ">=", 1)), co, pg)
    print(f"   reference at tau={tau:.0f} months: treat-all {base.surv_all_treated:.3f}, treat-none {base.surv_none_treated:.3f}")
    results["B_gbsg"] = {"n": len(co), "events": int(co.df[co.event_col].sum()), "tau_months": tau,
                         "surv_all_treated": _fmt(base.surv_all_treated, 4), "surv_none_treated": _fmt(base.surv_none_treated, 4),
                         "rules": rows}
    return co, pg, rows


# ---------------------------------------------------------------------------
# C. heart — who should be flagged for confirmatory testing?  (screen)
# ---------------------------------------------------------------------------
def part_c():
    print("C. heart — screening verifier on 303 cardiology patients")
    tb = load_heart()
    print(f"   table: {tb.describe()}")
    cands = [
        ("flag if exang == 1", (Condition("exang", "=="),)),
        ("flag if thal >= 6", (Condition("thal", ">=", 6),)),
        ("flag if cp >= 4", (Condition("cp", ">=", 4),)),
        ("flag if ca >= 1", (Condition("ca", ">=", 1),)),
        ("flag if thalach <= 140", (Condition("thalach", "<=", 140),)),
        ("flag if chol >= 240", (Condition("chol", ">=", 240),)),
        ("flag if fbs == 1", (Condition("fbs", "=="),)),
        ("flag if age >= 60", (Condition("age", ">=", 60),)),
        ("flag if thal >= 6 AND exang == 1", (Condition("thal", ">=", 6), Condition("exang", "=="))),
    ]
    rows = []
    for nm, cs in cands:
        h = _rule("screen", *cs)
        v = verify_rule(h, tb); r = reward_any(v, TR)
        print(f"   {nm:<34} {v.hit:<7} {v.compact()}  R={r.total:.2f}")
        rows.append(_row(nm, h, v, r))
    results["C_heart"] = {"table": tb.describe().__dict__, "rules": rows}
    return tb, rows


# ---------------------------------------------------------------------------
# D. pbc — who belongs in a high-risk stratum?  (enrich)
# ---------------------------------------------------------------------------
def part_d():
    print("D. pbc — enrichment verifier on 312 randomised PBC patients (death within 2 years)")
    tb = load_pbc()
    print(f"   table: {tb.describe()}")
    cands = [
        ("enrich if bili >= 3.4", (Condition("bili", ">=", 3.4),)),
        ("enrich if albumin <= 3.3", (Condition("albumin", "<=", 3.3),)),
        ("enrich if prot >= 11", (Condition("prot", ">=", 11),)),
        ("enrich if ascites == 1", (Condition("ascites", "=="),)),
        ("enrich if chol >= 310", (Condition("chol", ">=", 310),)),
        ("enrich if bili >= 1.4 AND albumin <= 3.4", (Condition("bili", ">=", 1.4), Condition("albumin", "<=", 3.4))),
        ("enrich if bili >= 3.4 AND prot >= 11", (Condition("bili", ">=", 3.4), Condition("prot", ">=", 11))),
    ]
    rows = []
    for nm, cs in cands:
        h = _rule("enrich", *cs)
        v = verify_rule(h, tb); r = reward_any(v, TR)
        ptxt = "" if v.p is None else f"{v.p:.1e}"
        print(f"   {nm:<42} {v.hit:<7} RR={_fmt(v.rr)} [{_fmt(v.rr_lo)},{_fmt(v.rr_hi)}] p={ptxt:<8} R={r.total:.2f}  {'' if v.hit != 'none' else v.reason[:44]}")
        rows.append(_row(nm, h, v, r))
    results["D_pbc"] = {"table": tb.describe().__dict__, "rules": rows}
    return tb


# ---------------------------------------------------------------------------
# E. the loop on a real table: uniform vs bandit, with a held-out split check
# ---------------------------------------------------------------------------
class Uniform:
    kind = "screen"

    def __init__(self):
        self._g = {}

    def propose(self, target, memory, rng):
        if target.name not in self._g:
            self._g[target.name] = grammar(target, both_sides=True)
        hs = self._g[target.name]
        for _ in range(10):
            h = hs[int(rng.integers(len(hs)))]
            if h.key() not in memory.seen:
                break
        return h.with_kind(self.kind), Trace(True, True, True, len(h.conditions))


def part_e(tb: Table):
    print("E. loop on the heart table — uniform vs bandit (screen kind)")
    tr, te = _split_tv(tb, 0.3, seed=0)
    train = _subset(tb, tr, "heart-train"); test = _subset(tb, te, "heart-test")
    print(f"   train n={len(train)} (prev {train.prevalence:.2f}), test n={len(test)} (prev {test.prevalence:.2f})")
    budget = 40
    mu = run_loop(train, Uniform(), budget=budget, seed=0, kind="screen")
    pol = BanditPolicy(lr=0.15, kind="screen", both_sides=True)
    mb = run_loop(train, pol, budget=budget, seed=0, kind="screen")
    for nm, m in (("uniform", mu), ("bandit", mb)):
        print(f"   {nm:<8} {m.summary()}  mean R {np.mean([a.reward.total for a in m.attempts]):.2f}")
    # top rules found on train, re-checked on the held-out patients
    top = sorted([a for a in mu.attempts if a.reward.gate == 1], key=lambda a: -a.reward.total)[:5]
    hold = []
    for a in top:
        vt = verify_rule(a.hypothesis, test); rt = reward_any(vt, TR)
        hold.append({"rule": a.hypothesis.text(), "train_R": a.reward.total, "test_R": rt.total, "test_hit": vt.hit,
                     "test_auc": _fmt(vt.auc, 3)})
        print(f"   top: {a.hypothesis.text():<36} train R={a.reward.total:.2f} → test R={rt.total:.2f} ({vt.hit}, AUC {_fmt(vt.auc, 3)})")
    plot_curve(list(range(1, budget + 1)),
               [np.cumsum([1 if (a.reward.gate == 1 and not a.duplicate) else 0 for a in m.attempts]).tolist() for m in (mu, mb)],
               ["uniform sampling", "bandit (REINFORCE)"], ["#9CA3AE", "#1B4BE0"], OUT / "fig_loop_heart.png", "Attempt",
               "Cumulative positive-reward rules", "Heart table (train split): positive-reward rules by attempt")
    results["E_loop_heart"] = {"train": {**mu.summary(), "mean_reward": _fmt(np.mean([a.reward.total for a in mu.attempts]), 3)},
                               "bandit": {**mb.summary(), "mean_reward": _fmt(np.mean([a.reward.total for a in mb.attempts]), 3),
                                          "final_probs": [round(float(x), 3) for x in pol.probs()]},
                               "holdout": hold}


def main():
    t0 = time.time()
    print("== CohortGrad real-data demo ==")
    part_a()
    part_b()
    tb, _ = part_c()
    part_d()
    part_e(tb)
    results["elapsed_total_s"] = round(time.time() - t0, 1)
    (OUT / "summary.json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str), encoding="utf8")
    print(f"done in {results['elapsed_total_s']} s — wrote {OUT}/summary.json")


if __name__ == "__main__":
    main()
