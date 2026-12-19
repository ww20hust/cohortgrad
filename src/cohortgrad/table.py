"""Table: a general tabular verifier target (one row per patient) with a binary outcome.

Screening / triage rules and enrichment rules need a patient table and a binary label, not a
survival endpoint.  ``Table`` gives those verifiers the same interface ``Cohort`` gives the
survival verifier: validated column names, learned feature metadata (binary vs continuous,
quantiles, near-constant flag), and literal condition masks.

Columns
-------
* ``label`` — 0/1 outcome the rule is tested against (1 = the condition to detect / the risk
              event).  Rows with a missing label are dropped.
* ``treated`` / ``alt_treated`` — optional design columns when the table comes from a trial
              (kept out of the hypothesis space).
* any other numeric column is a candidate feature.  Design columns passed via ``exclude`` are
  removed from the feature list (e.g. an arm indicator).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cohort import FeatureMeta, _clean_str, infer_feature
from .spec import Condition, Hypothesis, validate_rule


@dataclass(frozen=True)
class TableMeta:
    name: str
    n: int
    n_positive: int
    prevalence: float | None
    features: tuple[str, ...]
    n_continuous: int
    n_binary: int


class Table:
    """A tidy patient table with a binary outcome label."""

    def __init__(self, data: pd.DataFrame, *, name: str, label: str = "label",
                 exclude: tuple[str, ...] | list[str] = (), features: list[str] | None = None):
        if label not in data.columns:
            raise ValueError(f"table {name!r} lacks the label column {label!r}")
        df = data.copy()
        y = pd.to_numeric(df[label], errors="coerce")
        keep = y.notna() & y.isin([0, 1])
        df = df[keep].copy()
        if df.empty:
            raise ValueError(f"table {name!r} has no rows with a 0/1 label")
        df[label] = y[keep].astype(int)
        self.df = df.reset_index(drop=True)
        self.name = name
        self.label_col = label
        self.exclude = set(exclude)
        if features is None:
            features = [c for c in self.df.columns if c != label and c not in self.exclude]
        self.features: list[str] = []
        self._meta: dict[str, FeatureMeta] = {}
        for f in features:
            if f in self.exclude:
                continue
            meta = infer_feature(f, self.df[f])
            if meta is None:
                continue
            self._meta[f] = meta
            self.features.append(f)

    # ---------------- metadata ----------------
    def meta(self, f: str) -> FeatureMeta:
        return self._meta[f]

    @property
    def columns(self) -> set[str]:
        return set(self.df.columns)

    def __len__(self) -> int:
        return len(self.df)

    def values(self, f: str) -> np.ndarray:
        from .cohort import column_values
        return column_values(self.df[f])

    def labels(self) -> np.ndarray:
        return self.df[self.label_col].to_numpy(dtype=int)

    @property
    def prevalence(self) -> float:
        return float(self.labels().mean())

    def describe(self) -> TableMeta:
        nb = sum(1 for f in self.features if self._meta[f].kind == "binary")
        return TableMeta(name=self.name, n=len(self.df), n_positive=int(self.labels().sum()),
                         prevalence=round(self.prevalence, 4), features=tuple(self.features),
                         n_continuous=len(self.features) - nb, n_binary=nb)

    # ---------------- masks ----------------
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

    def rule_mask(self, h: Hypothesis) -> np.ndarray:
        m = np.ones(len(self.df), dtype=bool)
        for c in h.conditions:
            m &= self.condition_mask(c)
        return m

    def problems(self, h: Hypothesis) -> list[str]:
        exclude = self.exclude | {self.label_col, "treated", "alt_treated", "label", "action"}
        return validate_rule(h, self.columns, self.meta, exclude=exclude)

    def covar_frame(self, mask: np.ndarray, covariates: list[str] | tuple[str, ...] = ()) -> np.ndarray:
        cols = []
        sub = self.df.loc[mask]
        for c in covariates:
            v = pd.to_numeric(sub[c], errors="coerce").to_numpy(dtype=float)
            ok = v[~np.isnan(v)]
            sd = ok.std() if ok.size else 0.0
            if sd < 1e-12:
                continue
            cols.append(((v - ok.mean()) / sd)[:, None])
        return np.hstack(cols) if cols else np.zeros((int(mask.sum()), 0))


def clean_string_column(s: pd.Series) -> np.ndarray:
    return np.array([_clean_str(v) for v in s], dtype=object)
