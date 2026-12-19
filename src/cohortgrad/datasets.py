"""Real public clinical datasets → verifier targets.

Four small, openly distributed datasets ship in ``data/raw`` (see ``data/SOURCES.md`` for
provenance, licence and checksums).  Nothing here downloads anything: the CSVs are part of the
repository, and the loaders only *reshape* them into a ``Cohort`` (survival) or a ``Table``
(binary outcome) with a fixed, documented mapping.

===============  ==========================================  =============================================
dataset          target                                      use in the demo
===============  ==========================================  =============================================
veteran          Cohort  137 patients, 2-arm lung trial     survival verifier on a real randomised trial
gbsg             Cohort  686 breast-cancer patients         treatment-policy verifier (hormonal therapy)
pbc              Table   312 randomised PBC patients         enrichment verifier (2-year mortality risk)
heart            Table   303 cardiology patients             screening verifier (coronary disease)
===============  ==========================================  =============================================

The reshaping rules (units, derived labels, which columns are features vs. design) are written
out in each loader and are the only interpretation applied to the raw files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .cohort import Cohort
from .table import Table

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def _raw(name: str) -> Path:
    p = RAW / name
    if not p.exists():
        raise FileNotFoundError(f"missing {p}; see data/SOURCES.md")
    return p


# ---------------------------------------------------------------------------
# veteran — two-arm lung-cancer trial (survival)
# ---------------------------------------------------------------------------
def load_veteran(treated_arm: str = "standard") -> Cohort:
    """Veterans' Administration lung-cancer trial (137 men, two regimens).

    Columns: time (days→months), event = status (1 = death), treated = 1 for the reference
    regimen, covariates: karno, diagtime, age, prior.  Cell type is the only categorical feature.
    """
    df = pd.read_csv(_raw("veteran.csv"))
    out = pd.DataFrame({
        "time": df["time"].astype(float) / 30.44,                 # days → months (mean month length)
        "event": df["status"].astype(float),
        "treated": (df["trt"] == 1).astype(float) if treated_arm == "standard" else (df["trt"] == 2).astype(float),
        "karno": df["karno"].astype(float),
        "diagtime": df["diagtime"].astype(float),
        "prior": df["prior"].astype(float),
        "age": df["age"].astype(float),
    })
    # cell type is categorical → one binary indicator per level (the rule language is numeric)
    for lv in ("squamous", "smallcell", "adeno", "large"):
        out[f"celltype_{lv}"] = (df["celltype"].astype(str) == lv).astype(float)
    # performance status, age and diagnostic delay are adjustment covariates (prognosis proxies);
    # prior therapy is a binary feature (0 / 10 in the source file → 0 / 1)
    out["prior_therapy"] = (df["prior"] > 0).astype(float)
    out = out.drop(columns=["prior"])
    return Cohort(out, name="veteran", covariates=["karno", "diagtime", "age"],
                  features=["celltype_squamous", "celltype_smallcell", "celltype_adeno", "celltype_large", "prior_therapy"])


# ---------------------------------------------------------------------------
# gbsg — breast-cancer hormonal-therapy trial (survival, two arms)
# ---------------------------------------------------------------------------
def load_gbsg(tau_months: float = 60.0) -> tuple[Cohort, float]:
    """German Breast Cancer Study Group trial (686 node-positive patients, hormonal therapy vs none).

    Outcome: recurrence-free survival (rfstime in days → months; status 1 = recurrence or death).
    ``tau_months`` is the horizon of the treatment-policy value (default 60 months).
    Features: meno, size (mm), grade, nodes, er, pgr (receptor concentrations, fmol/l).
    Adjustment: age, size, grade, nodes (so they are covariates, not features, for the marker kind).
    """
    df = pd.read_csv(_raw("gbsg.csv"))
    out = pd.DataFrame({
        "time": df["rfstime"].astype(float) / 30.44,
        "event": df["status"].astype(float),
        "treated": df["hormon"].astype(float),
        "age": df["age"].astype(float),
        "meno": df["meno"].astype(float),
        "size": df["size"].astype(float),
        "grade": df["grade"].astype(float),
        "nodes": df["nodes"].astype(float),
        "er": df["er"].astype(float),
        "pgr": df["pgr"].astype(float),
    })
    co = Cohort(out, name="gbsg", covariates=["age", "size", "grade", "nodes"],
                features=["meno", "er", "pgr", "age", "size", "grade", "nodes"])
    return co, float(tau_months)


# ---------------------------------------------------------------------------
# pbc — primary biliary cholangitis (binary outcome: death within 2 years)
# ---------------------------------------------------------------------------
def load_pbc(horizon_days: float = 730.0) -> Table:
    """Mayo Clinic PBC trial — the 312 randomised patients.

    Label: death from any cause within ``horizon_days`` (status == 2 and time ≤ horizon).  The
    randomised subset was followed for the full horizon (no censoring before it), so the label is
    observed for every patient.  Features: age, ascites, hepato, spiders, bili, chol, albumin,
    copper, alk.phos, ast, trig, platelet, protime.  Excluded from the feature list: identifiers,
    time/status/trt and the coarse `edema` / `stage` scores (kept out so that the task is not
    solved by a single staging variable).
    """
    df = pd.read_csv(_raw("pbc.csv"))
    df = df[df["trt"].notna()].copy()                     # the 312 randomised patients
    df["label"] = ((df["status"] == 2) & (df["time"] <= horizon_days)).astype(int)
    df = df.rename(columns={"protime": "prot"})
    keep = ["age", "ascites", "hepato", "spiders", "bili", "chol", "albumin", "copper", "alk.phos", "ast", "trig",
            "platelet", "prot", "label"]
    return Table(df[keep], name="pbc", label="label")


# ---------------------------------------------------------------------------
# heart — Cleveland heart-disease screening (binary outcome: angiographic disease)
# ---------------------------------------------------------------------------
_HEART_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope",
               "ca", "thal", "num"]


def load_heart() -> Table:
    """UCI Cleveland heart-disease data (303 patients).

    Label: angiographic disease severity ``num`` > 0 (1 = disease present).  Features: the 13
    clinical variables; the multi-level codes (cp, restecg, slope, ca, thal) are kept numeric and
    are therefore treated as ordinal by the rule language (threshold conditions).
    """
    df = pd.read_csv(_raw("heart_cleveland.data"), header=None, names=_HEART_COLS, na_values="?")
    df["label"] = (df["num"] > 0).astype(int)
    df = df.drop(columns=["num"])
    return Table(df, name="heart", label="label")


__all__ = ["load_veteran", "load_gbsg", "load_pbc", "load_heart", "RAW"]
