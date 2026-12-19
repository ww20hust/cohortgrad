"""End-to-end demo on synthetic cohorts — runs in under a minute on a laptop CPU.

    PYTHONPATH=src python3 scripts/run_demo.py

It shows four things:
  A. one rule, verified: the subgroup HR, CI, p, KM curves, and the reward breakdown;
  B. the reward's preferences: balanced vs. tiny subgroup, strong vs. weak effect;
  C. the loop: uniform sampling vs. the bandit learner over 40 attempts per cohort (several cohorts);
  D. a predictive (treatment-specific) rule: benefit on one drug, none on the other.

All data here are simulated.  Numbers in demo_out/summary.json are produced by this run.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from cohortgrad import (BanditPolicy, GateThresholds, Hypothesis, Trace, grammar, reward, run_loop, simulate_cohort, verify)
from cohortgrad.plot import plot_curve, plot_km, plot_reward_parts, plot_search_space
from cohortgrad.reward import RewardWeights
from cohortgrad.spec import Comparison, Condition
from cohortgrad.stats import kaplan_meier, km_separation
from cohortgrad.loop import ExhaustivePolicy, Memory

OUT = ROOT / "demo_out"
OUT.mkdir(exist_ok=True)

results: dict = {}


# ---------------------------------------------------------------------------
# A. one rule verified
# ---------------------------------------------------------------------------
def part_a():
    co, truth = simulate_cohort(500, seed=7, name="demo-a", effects={"x:CDKN2A:tmb_low": 0.95, "RB1": 0.55})
    thr = round(float(np.median(co.values("tmb"))), 1)
    rules = {
        "CDKN2A == 1": Hypothesis((Condition("CDKN2A", "=="),)),
        "CDKN2A == 1 AND tmb <= %.1f" % thr: Hypothesis((Condition("CDKN2A", "=="), Condition("tmb", "<=", thr))),
        "RB1 == 1": Hypothesis((Condition("RB1", "=="),)),
        "KRAS == 1 AND gi_cd8 >= 0.6": Hypothesis((Condition("KRAS", "=="), Condition("gi_cd8", ">=", 0.6))),
        "ALK == 1 AND FGFR1 == 1": Hypothesis((Condition("ALK", "=="), Condition("FGFR1", "=="))),
        "CDKN2A == 1 AND tmb <= %.1f AND FGFR1 == 1" % thr: Hypothesis((Condition("CDKN2A", "=="), Condition("tmb", "<=", thr), Condition("FGFR1", "=="))),
        "this_is_not_a_feature == 1": Hypothesis((Condition("this_is_not_a_feature", "=="),)),
    }
    tr = Trace(used_feature_detail=True, used_cohort_tool=True, has_reasoning=True)
    rows, brs, kms = [], [], []
    for name, h in rules.items():
        v = verify(h, co)
        b = reward(v, tr)
        rows.append({"rule": name, **{k: (round(vv, 5) if isinstance(vv, float) else vv) for k, vv in v.to_dict().items() if k != "hypothesis"},
                     "reward": b.to_dict()})
        brs.append(b)
    for name in list(rules)[:3]:
        v = verify(rules[name], co)
        m = co.treated_col
        tvec = co.df[co.time_col].to_numpy(); evec = co.df[co.event_col].to_numpy()
        sub = co.subgroup_mask(rules[name])
        kms.append((kaplan_meier(tvec[sub], evec[sub]), kaplan_meier(tvec[~sub], evec[~sub])))
    plot_reward_parts(brs, list(rules), OUT / "fig1_reward_breakdown.png",
                      title="Reward breakdown for seven rules on one simulated cohort")
    plot_km(kms, OUT / "fig2_km.png", title=["CDKN2A altered (planted main effect)", "CDKN2A + low TMB (planted interaction)", "RB1 altered (planted main effect)"])
    results["A_verdicts"] = rows
    print("A. single-rule verification")
    for r in rows:
        v = r
        ptxt = "n/a" if v["p"] is None else ("<1e-300" if v["p"] == 0 else f"{v['p']:.2g}")
        print(f"   {r['rule']:<44} hit={v['hit']:<10} HR={v['hr'] if v['hr'] is None else round(v['hr'], 2)!s:<5} p={ptxt:<8} n={v['n_sub']}/{v['n_comp']}  reward={r['reward']['total']:.2f}  {r['reason'][:44]}")


# ---------------------------------------------------------------------------
# B. what the reward prefers
# ---------------------------------------------------------------------------
def part_b():
    co, _ = simulate_cohort(500, seed=7, name="demo-b", effects={"x:CDKN2A:tmb_low": 0.95})
    # same feature pair, different depth/width: find the densest subgroup among a set of rules
    thr = round(float(np.median(co.values("tmb"))), 1)
    cases = {
        "CDKN2A alone": Hypothesis((Condition("CDKN2A", "=="),)),
        "CDKN2A + low TMB": Hypothesis((Condition("CDKN2A", "=="), Condition("tmb", "<=", thr))),
        "CDKN2A + low TMB + FGFR1": Hypothesis((Condition("CDKN2A", "=="), Condition("tmb", "<=", thr), Condition("FGFR1", "=="))),
        "CDKN2A + low TMB + FGFR1 + RB1": Hypothesis((Condition("CDKN2A", "=="), Condition("tmb", "<=", thr), Condition("FGFR1", "=="), Condition("RB1", "=="))),
    }
    tr = Trace(used_feature_detail=True, used_cohort_tool=True, has_reasoning=True)
    out = []
    for name, h in cases.items():
        v = verify(h, co); b = reward(v, tr)
        out.append({"rule": name, "n_sub": v.n_sub, "hr": v.hr, "p": v.p, "reward": b.total, "B": b.B, "S": b.S, "A": b.A, "gate": b.gate})
        print(f"   {name:<28} n_sub={v.n_sub:3d}  HR={v.hr}  p={v.p}  reward={b.total:.2f} (B={b.B:.2f}, S={b.S:.2f}, A={b.A:.2f})")
    results["B_preference"] = out
    print("B. what the reward prefers")


# ---------------------------------------------------------------------------
# C. the loop: uniform sampling vs. a REINFORCE bandit
# ---------------------------------------------------------------------------
class UniformPolicy:
    """Samples rules uniformly from the depth ≤ 2 grammar (no learning)."""
    def __init__(self):
        self._g = {}

    def propose(self, cohort, memory, rng):
        if cohort.name not in self._g:
            self._g[cohort.name] = grammar(cohort, {cohort.treated_col, cohort.alt_treated_col})
        hs = self._g[cohort.name]
        for _ in range(10):
            h = hs[int(rng.integers(len(hs)))]
            if h.key() not in memory.seen:
                break
        return h, Trace(True, True, True, len(h.conditions))


def part_c():
    n_rep, budget = 6, 50
    t0 = time.time()
    res = {"uniform": [], "bandit": []}
    for rep in range(n_rep):
        seed = 200 + rep
        co, _ = simulate_cohort(380, seed=seed, name=f"demo-c{rep}",
                                effects={"x:CDKN2A:tmb_low": 1.0, "RB1": 0.6, "SMAD4": -0.7, "APC": -0.55})
        mu = run_loop(co, UniformPolicy(), budget=budget, seed=rep)
        pol = BanditPolicy(lr=0.15)
        mb = run_loop(co, pol, budget=budget, seed=rep)
        res["uniform"].append({**mu.summary(), "mean_reward": round(float(np.mean([a.reward.total for a in mu.attempts])), 3)})
        res["bandit"].append({**mb.summary(), "mean_reward": round(float(np.mean([a.reward.total for a in mb.attempts])), 3),
                              "final_probs": [round(float(x), 3) for x in pol.probs()]})
        print(f"   cohort {rep}: uniform hits={mu.summary()['hits']} (mean R {res['uniform'][-1]['mean_reward']:.2f})  "
              f"bandit hits={mb.summary()['hits']} (mean R {res['bandit'][-1]['mean_reward']:.2f})  probs={np.round(pol.probs(), 2)}")
    res["elapsed_s"] = round(time.time() - t0, 1)
    for k in ("uniform", "bandit"):
        res[k + "_mean_hits"] = round(float(np.mean([r["hits"] for r in res[k]])), 2)
        res[k + "_mean_reward"] = round(float(np.mean([r["mean_reward"] for r in res[k]])), 3)
        res[k + "_sd_hits"] = round(float(np.std([r["hits"] for r in res[k]], ddof=1)), 2)
    results["C_loop"] = res
    print(f"C. loop: {n_rep} cohorts × {budget} attempts. Hits: uniform {res['uniform_mean_hits']} ± {res['uniform_sd_hits']} vs bandit {res['bandit_mean_hits']} ± {res['bandit_sd_hits']}. "
          f"Mean reward per attempt: uniform {res['uniform_mean_reward']} vs bandit {res['bandit_mean_reward']} ({res['elapsed_s']} s)")
    # learning curve for the figure: cumulative hits by attempt on one cohort
    co, _ = simulate_cohort(380, seed=205, name="demo-c5", effects={"x:CDKN2A:tmb_low": 1.0, "RB1": 0.6, "SMAD4": -0.7, "APC": -0.55})
    ms = {}
    for nm, pol in (("uniform", UniformPolicy()), ("bandit", BanditPolicy(lr=0.15))):
        m = run_loop(co, pol, budget=budget, seed=5)
        ms[nm] = np.cumsum([1 if (a.verdict.hit != "none" and not a.duplicate) else 0 for a in m.attempts]).tolist()
    plot_curve(list(range(1, budget + 1)), [ms["uniform"], ms["bandit"]], ["uniform sampling", "bandit (REINFORCE)"],
               ["#9CA3AE", "#1B4BE0"], OUT / "fig3_learning_curve.png", "Attempt", "Cumulative hits",
               "Cumulative hits by attempt — one synthetic cohort, 50 attempts")
    results["C_curve"] = ms


# ---------------------------------------------------------------------------
# D. a predictive (treatment-specific) rule
# ---------------------------------------------------------------------------
def part_d():
    rng = np.random.default_rng(11)
    n = 2400
    g = rng.binomial(1, 0.38, n).astype(float)
    alt = rng.binomial(1, 0.5, n).astype(float)            # 1 = alternative drug
    sex = rng.choice(["Female", "Male"], n); ecog = rng.choice(["0", "1", "2+"], n, p=[.35, .45, .2])
    age = np.clip(rng.normal(65, 9, n), 30, 90)
    # planted: on the cohort's drug (alt=0) the marker is protective (log-HR −0.70); on the alternative it is harmful (+0.35)
    lp = -0.70 * g * (1 - alt) + 0.35 * g * alt - 0.25 * (alt == 1) + 0.012 * (age - 65) + 0.18 * (sex == "Male") + 0.45 * (ecog != "0")
    T = rng.exponential(1 / np.exp(lp)) * 24.0
    C = rng.exponential(1.5, n) * 24.0
    import pandas as pd
    from cohortgrad.cohort import Cohort
    df = pd.DataFrame({"time": np.minimum(T, C).round(3), "event": (T <= C).astype(int),
                       "treated": 1.0 - alt, "alt_treated": alt, "g": g, "sex": sex, "ecog": ecog, "age": age.round(1)})
    co = Cohort(df, name="demo-d", strata=["sex", "ecog"], covariates=["age"], require_alt=True)
    H = Hypothesis((Condition("g", "=="),), comparison=Comparison("drugA", "drugB"))
    v = verify(H, co); b = reward(v, Trace(True, True, True))
    print(f"D. predictive rule: {v.hit} | HR(treated)={v.hr:.2f} p={v.p:.2g} | HR(alt)={v.hr_joint_alt:.2f} | ratio={v.hr_ratio:.2f} interaction p={v.p_interaction:.2g} | reward={b.total:.2f} (D={b.D:.2f})")
    results["D_predictive"] = {**{k: (round(vv, 5) if isinstance(vv, float) else vv) for k, vv in v.to_dict().items() if k != "hypothesis"}, "reward": b.to_dict()}
    # KM for the treated arm only (the cohort's drug)
    trt = df["treated"].to_numpy() == 1
    plot_km([(kaplan_meier(df["time"][trt & (g == 1)], df["event"][trt & (g == 1)]),
              kaplan_meier(df["time"][trt & (g == 0)], df["event"][trt & (g == 0)]))],
            OUT / "fig4_predictive_km.png", title="Drug A (cohort drug): marker-positive vs. negative")
    # same on drug B
    altm = df["alt_treated"].to_numpy() == 1
    plot_km([(kaplan_meier(df["time"][altm & (g == 1)], df["event"][altm & (g == 1)]),
              kaplan_meier(df["time"][altm & (g == 0)], df["event"][altm & (g == 0)]))],
            OUT / "fig5_predictive_km_alt.png", title="Drug B (comparison): the same marker")


def main():
    t0 = time.time()
    print("== CohortGrad demo (synthetic data only) ==")
    part_a()
    part_b()
    plot_search_space(OUT / "fig0_search_space.png")
    part_c()
    part_d()
    results["elapsed_total_s"] = round(time.time() - t0, 1)
    (OUT / "summary.json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str), encoding="utf8")
    print(f"done in {results['elapsed_total_s']} s — wrote {OUT}/summary.json and figures")


if __name__ == "__main__":
    main()
