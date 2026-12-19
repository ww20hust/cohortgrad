"""Cohort: a tidy table (one row per patient, per treatment episode) plus column metadata.

Columns
-------
* ``time``     — follow-up time from treatment start (any consistent unit; months in the demo)
* ``event``    — 1 = death observed, 0 = censored at ``time``
* ``treated``  — 1 = the patient received the cohort's treatment, 0 = otherwise
* ``alt_treated`` — 1 = the patient received the comparison (alternative) treatment,
                    0 = otherwise.  Only required when a hypothesis carries a ``comparison``.
* ``stratum``  — any discrete column named in the adjustment set (sex, stage, …).  Values are
                treated as categories and expanded into dummy indicators.
* numeric covariates — columns named in the adjustment set that are not strata.

Feature metadata is *learned from the data* (binary vs continuous, positive rate, empirical
quantiles, near-constant flag) and frozen at first use — the hypothesis space is what a model is
allowed to say about a cohort, and it must not quietly change between attempts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .spec import Condition, Hypothesis

MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null", "unknown", "not reported", "."}


@dataclass(frozen=True)
class FeatureMeta:
    name: str
    kind: str                 # "binary" | "continuous"
    pos_rate: float           # fraction of non-missing rows equal to 1 (binary features only)
    quantiles: tuple          # empirical quantiles for continuous features
    near_constant: bool = False


def _clean_str(v) -> str:
    if pd.isna(v):
        return ""
    return str(v).strip()


class Cohort:
    """A verifier-ready real-world cohort."""

    def __init__(self, data: pd.DataFrame, *, name: str, time: str = "time", event: str = "event",
                 treated: str = "treated", alt_treated: str = "alt_treated", strata: Iterable[str] = (),
                 covariates: Iterable[str] = (), features: Iterable[str] | None = None,
                 require_alt: bool = False):
        df = data.copy()
        for col in (time, event, treated):
            if col not in df.columns:
                raise ValueError(f"cohort {name!r} lacks required column {col!r}")
        self.name = name
        self.time_col, self.event_col, self.treated_col, self.alt_treated_col = time, event, treated, alt_treated
        self.strata = list(strata)
        self.covariates = list(covariates)
        self.require_alt = require_alt
        if require_alt and alt_treated not in df.columns:
            raise ValueError(f"cohort {name!r} is a comparison cohort but lacks {alt_treated!r}")
        # basic integrity
        df[time] = pd.to_numeric(df[time], errors="coerce")
        df[event] = pd.to_numeric(df[event], errors="coerce")
        df = df[df[time].notna() & (df[time] > 0) & df[event].notna()].copy()
        if df.empty:
            raise ValueError(f"cohort {name!r} has no usable rows")
        df[event] = df[event].astype(int).clip(0, 1)
        self.df = df.reset_index(drop=True)
        self.df["__row__"] = np.arange(len(self.df))

        design = {treated, alt_treated}
        reserved = {time, event} | design | set(self.strata) | set(self.covariates)
        if features is None:
            features = [c for c in self.df.columns if c not in reserved and c != "__row__"]
        self.features: list[str] = []
        self._meta: dict[str, FeatureMeta] = {}
        for f in features:
            meta = self._infer(f)
            if meta is None:
                continue
            self._meta[f] = meta
            self.features.append(f)

    # ---------------- metadata ----------------
    def _infer(self, f: str) -> FeatureMeta | None:
        s = self.df[f]
        if pd.api.types.is_bool_dtype(s):
            s = s.astype(float)
        if pd.api.types.is_numeric_dtype(s):
            x = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        else:
            txt = s.map(_clean_str).str.lower()
            txt = txt.where(~txt.isin(MISSING_TOKENS), np.nan)
            num = pd.to_numeric(txt, errors="coerce")
            x = num.to_numpy(dtype=float)
        obs = x[~np.isnan(x)]
        if obs.size == 0:
            return None
        vals = set(np.unique(obs).tolist())
        if vals <= {0.0, 1.0}:
            return FeatureMeta(f, "binary", float(np.mean(obs == 1.0)), (0.0, 1.0), False)
        qs = tuple(float(q) for q in np.quantile(obs, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]))
        # a numeric column whose values are only 0 and 1 is a binary feature whatever its dtype
        if vals <= {0.0, 1.0}:
            one_rate = float(np.mean(obs == 1.0))
            return FeatureMeta(f, "binary", one_rate, (0.0, 1.0), max(one_rate, 1 - one_rate) > 0.97)
        # near-constant continuous: a single value holds almost all observations (e.g. a lab that is
        # "not done" for nearly everyone, coded as 0)
        _, counts = np.unique(obs, return_counts=True)
        near_const = bool(counts.max() / obs.size > 0.97)
        return FeatureMeta(f, "continuous", float("nan"), qs, near_const)

    def meta(self, f: str) -> FeatureMeta:
        return self._meta[f]

    @property
    def columns(self) -> set[str]:
        return set(self.df.columns)

    def __len__(self) -> int:
        return len(self.df)

    # ---------------- masks ----------------
    def values(self, f: str) -> np.ndarray:
        """Feature column as float array; missing → NaN."""
        s = self.df[f]
        if pd.api.types.is_bool_dtype(s):
            return s.astype(float).to_numpy()
        if pd.api.types.is_numeric_dtype(s):
            return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        txt = s.map(_clean_str).str.lower()
        txt = txt.where(~txt.isin(MISSING_TOKENS), np.nan)
        return pd.to_numeric(txt, errors="coerce").to_numpy(dtype=float)

    def condition_mask(self, c: Condition) -> np.ndarray:
        x = self.values(c.feature)
        ok = ~np.isnan(x)
        if c.op == "==":
            return ok & (x == 1.0)
        if c.op == "!=":
            return ok & (x == 0.0)
        if c.op == "<=":
            return ok & (x <= float(c.value))
        if c.op == ">=":
            return ok & (x >= float(c.value))
        if c.op == "between":
            return ok & (x > float(c.value)) & (x <= float(c.upper))
        raise ValueError(c.op)

    def subgroup_mask(self, h: Hypothesis) -> np.ndarray:
        m = np.ones(len(self.df), dtype=bool)
        for c in h.conditions:
            m &= self.condition_mask(c)
        return m

    def eligible_mask(self, h: Hypothesis) -> np.ndarray:
        """Rows that enter the comparison: treated for this cohort (+ alternative treatment if a comparison is set)."""
        t = pd.to_numeric(self.df[h.treated], errors="coerce").fillna(0).to_numpy() == 1
        if h.comparison is not None:
            if h.alt_treated not in self.df.columns:
                raise ValueError(f"comparison requested but cohort {self.name!r} has no {h.alt_treated!r} column")
            a = pd.to_numeric(self.df[h.alt_treated], errors="coerce").fillna(0).to_numpy() == 1
            return t | a
        return t

    # ---------------- adjustment design ----------------
    def covar_frame(self, mask: np.ndarray, strata_mask: np.ndarray | None = None) -> np.ndarray:
        """Covariate matrix (without intercept) for rows selected by ``mask``.

        Numeric covariates are standardised within the rows selected by ``mask``; strata become
        dummy indicators for every level except the most frequent one.  The two are only
        orthogonal when the odds ratio between covariate and stratum is ≈ 1 (rare exposure);
        when that cannot be assumed, callers that *stratify* the baseline hazard should pass the
        stratum vector as ``strata_mask`` to get within-stratum centring instead of dummies.
        """
        cols = []
        sub = self.df.loc[mask]
        ref = self.df.loc[strata_mask] if strata_mask is not None else sub
        for c in self.covariates:
            v = pd.to_numeric(sub[c], errors="coerce").to_numpy(dtype=float)
            r = pd.to_numeric(ref[c], errors="coerce").to_numpy(dtype=float)
            r = r[~np.isnan(r)]
            sd = r.std() if r.size else 0.0
            if sd < 1e-12:
                continue
            x = (v - r.mean()) / sd
            x = np.where(np.isnan(x), 0.0, x)
            cols.append(x[:, None])
        if strata_mask is None:
            for c in self.strata:
                s = sub[c].map(_clean_str).replace("", "missing").to_numpy()
                levels, counts = np.unique(s, return_counts=True)
                order = levels[np.argsort(-counts)]
                for lv in order[1:]:
                    cols.append((s == lv).astype(float)[:, None])
        return np.hstack(cols) if cols else np.zeros((int(mask.sum()), 0))
