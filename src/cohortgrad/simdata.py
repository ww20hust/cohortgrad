"""A small synthetic cancer-cohort generator with ground truth for tests, the demo and the figures.

It is NOT a claim about any real dataset.  Every patient is simulated from a proportional-hazards
model with a few planted effects; the rest is noise.  That makes it possible to ask the only
question the unit tests care about: *does the verifier recover what was planted, and does the
reward prefer the planted rules over the noise?*

Columns produced (defaults)
    time, event        follow-up months and death indicator
    treated, alt_treated
    sex, ecog          adjustment variables (strata)
    age                numeric covariate (adjustment)
    drv_a, drv_b, …    binary gene-alteration flags with names like "Gene4 altered"
    tmb                continuous log-scale biomarker
    gi_cd8, gi_tagln   continuous tissue-image scores (virtual markers, like anything continuous)
    lab_almost_empty   a lab value that is 0 for 99 % of patients (near-constant → not a feature)
    rare_event         a flag that is 1 for 0.5 % of patients (too rare to be a rule)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cohort import Cohort

GENES = ["ALK", "APC", "ARID1A", "ATM", "BRAF", "BRCA1", "BRCA2", "CCND1", "CDK12", "CDKN2A", "CREBBP", "EGFR",
         "ERBB2", "ESR1", "FBXW7", "FGFR1", "KRAS", "KMT2C", "KMT2D", "MET", "MSH2", "MSH6", "MYC", "NF1", "NOTCH1",
         "NRAS", "PIK3CA", "PTEN", "RB1", "RET", "ROS1", "SMAD4", "STK11", "TCF7L2", "TET2", "TP53", "VHL"]


def simulate_cohort(n: int = 500, *, seed: int = 0, treated: bool = True, alternative: bool = False,
                    effects: dict[str, float] | None = None, alt_effects: dict[str, float] | None = None,
                    name: str = "synthetic") -> tuple[Cohort, dict]:
    """Simulate a cohort.

    ``effects`` maps a column name to the log-hazard-ratio of that feature being 1 — for binary
    flags a *single* feature effect; for the interaction term use the pseudo-key
    ``"x:drv_a:tmb_low"`` meaning the product of the two indicators.
    Returns ``(Cohort, truth)``.
    """
    rng = np.random.default_rng(seed)
    effects = dict(effects or {})
    alt_effects = dict(alt_effects or {})
    sex = rng.choice(["Female", "Male"], n)
    ecog = rng.choice(["0", "1", "2+"], n, p=[0.35, 0.45, 0.20])
    age = np.clip(rng.normal(65, 9, n), 30, 90)

    df = pd.DataFrame({"sex": sex, "ecog": ecog, "age": np.round(age, 1)})
    # gene alteration flags: 37 genes, rare in general
    rates = rng.uniform(0.04, 0.35, len(GENES))
    for g, r in zip(GENES, rates):
        df[g] = rng.binomial(1, r, n).astype(float)
    df["tmb"] = np.round(np.exp(rng.normal(1.6, 0.7, n)), 1)            # 1 … ~30 mut/Mb
    df["gi_cd8"] = np.round(rng.gamma(2.0, 0.35, n), 3)                  # fraction-like, 0 … ~2
    df["gi_tagln"] = np.round(rng.normal(0.5, 0.18, n).clip(0.02, 1), 3)
    df["pd_l1_high"] = rng.binomial(1, 0.3, n).astype(float)
    df["lab_almost_empty"] = np.where(rng.random(n) < 0.012, rng.normal(40, 6, n).clip(1), 0.0).round(1)
    df["rare_event"] = rng.binomial(1, 0.005, n).astype(float)

    # treatment arm: 0 = the cohort's drug, 1 = the alternative drug (balanced).  When alternative
    # effects are given, each patient's arm decides whether the interaction term applies.
    arm_alt = rng.binomial(1, 0.5, n).astype(float) if alternative else np.zeros(n)

    # derived indicators that exist only for the truth model (never offered as features)
    derived = {"tmb_low": (df["tmb"] <= df["tmb"].median()).to_numpy(),
               "gi_cd8_low": (df["gi_cd8"] <= df["gi_cd8"].median()).to_numpy(),
               "pd_l1_low": (df["pd_l1_high"] == 0).to_numpy()}

    def ind(name: str) -> np.ndarray:
        if name in derived:
            return derived[name].astype(float)
        if name in df.columns:
            return (df[name].to_numpy() > 0).astype(float)
        raise KeyError(f"unknown effect term {name!r}")

    lp = 0.012 * (age - 65) + 0.18 * (sex == "Male") + 0.25 * (ecog == "1") + 0.55 * (ecog == "2+")
    for key, beta in effects.items():
        if key.startswith("x:"):
            parts = key.split(":")[1:]
            term = np.ones(n)
            for nm in parts:
                term = term * ind(nm)
            lp = lp + beta * term
        else:
            lp = lp + beta * ind(key)
    for key, beta in alt_effects.items():
        lp = lp + beta * arm_alt * ind(key)
    T = rng.exponential(1.0 / np.exp(lp)) * 24.0      # scale so that median ≈ 15–18 months
    C = rng.exponential(1.5, n) * 24.0                # loss to follow-up / end of study: mean 36 months → ~65 % events
    df["time"] = np.minimum(T, C).round(3)
    df["event"] = (T <= C).astype(int)
    df["treated"] = 1.0 - arm_alt if treated else np.zeros(n)
    if alternative:
        df["alt_treated"] = arm_alt
    truth = {"n": n, "effects": effects, "alt_effects": alt_effects, "events": int(df["event"].sum())}
    co = Cohort(df, name=name, strata=["sex", "ecog"], covariates=["age"], require_alt=alternative)
    return co, truth
