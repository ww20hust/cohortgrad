"""Hypothesis specification: a small, auditable DSL for subgroup / treatment-effect rules.

A hypothesis is a conjunction of conditions over named cohort columns plus a comparison design
("this treatment vs. an alternative treatment" or "no comparison").  The same JSON object plays
three roles:

* what a language model emits,
* what is validated (``validate``),
* what is scored by the cohort verifier (``cohortgrad.verify``).

Design principles
-----------------
* Conservative by construction: a missing value never satisfies a condition
  (a rule cannot be "true" because data are absent).
* Canonical: conditions are sorted and de-duplicated so that two textual variants of the same
  rule collapse to one key (used for the uniqueness check and the cache).
* Explicit: a continuous feature must name its threshold; nothing is binned behind the scenes.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

ALMOST_ONE = 0.97          # |dropout(rate, y=1) - dropout(rate, y=0)| above which a continuous feature is "near-constant"

BINARY_OPS = {"==", "!="}
NUMERIC_OPS = {"<=", ">=", "between"}
ALL_OPS = BINARY_OPS | NUMERIC_OPS

#: The kinds of recommendation a hypothesis can make.  The same rule language serves all of them;
#: the kind only decides which verifier and which reward read the rule.
KINDS = ("subgroup", "treat", "screen", "enrich")


class SpecError(ValueError):
    """Raised when a hypothesis is not valid (→ zero reward, reason recorded)."""


@dataclass(frozen=True)
class Condition:
    feature: str
    op: str
    value: Any = None          # single threshold, or None for binary tests
    upper: float | None = None # upper bound for "between"

    # ---------- (de)serialisation ----------
    def to_dict(self) -> dict:
        d: dict[str, Any] = {"feature": self.feature, "op": self.op}
        if self.op in NUMERIC_OPS:
            d["value"] = float(self.value)
            if self.op == "between":
                d["upper"] = float(self.upper)
        return d

    @staticmethod
    def from_dict(d: dict) -> "Condition":
        if not isinstance(d, dict):
            raise SpecError(f"condition must be an object, got {type(d).__name__}")
        feat, op = d.get("feature"), d.get("op")
        if not isinstance(feat, str) or not feat:
            raise SpecError("condition.feature must be a non-empty string")
        if op not in ALL_OPS:
            raise SpecError(f"unsupported operator {op!r}; allowed: {sorted(ALL_OPS)}")
        if op in BINARY_OPS:
            return Condition(feat, op, None, None)
        try:
            v = float(d["value"])
        except Exception as exc:  # noqa: BLE001
            raise SpecError(f"condition on numeric feature {feat!r} needs a numeric 'value'") from exc
        if not np.isfinite(v):
            raise SpecError("threshold must be finite")
        if op == "between":
            try:
                u = float(d["upper"])
            except Exception as exc:  # noqa: BLE001
                raise SpecError("'between' needs a numeric 'upper'") from exc
            if not np.isfinite(u) or u <= v:
                raise SpecError("'between' needs upper > value")
            return Condition(feat, op, v, u)
        return Condition(feat, op, v, None)

    def sort_key(self):
        return (self.feature, self.op, -np.inf if self.value is None else float(self.value),
                -np.inf if self.upper is None else float(self.upper))

    def text(self) -> str:
        f = self.feature
        if self.op == "==":
            return f"{f} == 1"
        if self.op == "!=":
            return f"{f} == 0"
        if self.op == "<=":
            return f"{f} <= {self.value:g}"
        if self.op == ">=":
            return f"{f} >= {self.value:g}"
        return f"{self.value:g} < {f} <= {self.upper:g}"


@dataclass(frozen=True)
class Comparison:
    """Treatment contrast used for the interaction (treatment-specificity) test."""
    treatment: str
    control: str

    def to_dict(self) -> dict:
        return {"treatment": self.treatment, "control": self.control}

    @staticmethod
    def from_dict(d: dict | None) -> "Comparison | None":
        if d is None:
            return None
        if not isinstance(d, dict) or not d.get("treatment") or not d.get("control"):
            raise SpecError("comparison needs 'treatment' and 'control' drug names")
        if d["treatment"] == d["control"]:
            raise SpecError("comparison.treatment and comparison.control must differ")
        return Comparison(str(d["treatment"]), str(d["control"]))


@dataclass(frozen=True)
class Hypothesis:
    """A recommendation rule: a conjunction of conditions plus a ``kind``.

    ``kind`` says what the rule recommends:

    * ``subgroup`` — the patients selected by the rule have a different (adjusted) survival than
      the rest of the treated arm (a prognostic / predictive marker hypothesis);
    * ``treat`` — give the treatment to the patients selected by the rule, and not to the rest
      (a treatment policy; tested for interaction with the arm);
    * ``screen`` — the rule is a screening / triage / rule-out test for the binary outcome
      ``label`` (sensitivity, specificity, PPV, likelihood ratios);
    * ``enrich`` — the rule selects a high-risk (or high-yield) subgroup: outcome rate in the
      selected patients vs the rest.

    ``treated`` / ``alt_treated`` / ``label`` name design columns supplied by the cohort, not by
    the hypothesis.
    """
    conditions: tuple[Condition, ...]
    kind: str = "subgroup"
    comparison: Comparison | None = None
    treated: str = "treated"
    alt_treated: str = "alt_treated"
    label: str = "label"
    note: str = field(default="", compare=False)

    # ---------- construction ----------
    @staticmethod
    def from_dict(d: dict) -> "Hypothesis":
        if not isinstance(d, dict):
            raise SpecError("hypothesis must be a JSON object")
        raw = d.get("conditions")
        if not isinstance(raw, list) or not raw:
            raise SpecError("hypothesis needs a non-empty 'conditions' list")
        if len(raw) > 12:
            raise SpecError("at most 12 conditions are allowed")
        conds = sorted((Condition.from_dict(c) for c in raw), key=Condition.sort_key)
        # de-duplicate exact repeats
        uniq: list[Condition] = []
        for c in conds:
            if not uniq or c != uniq[-1]:
                uniq.append(c)
        kind = str(d.get("kind", "subgroup"))
        if kind not in KINDS:
            raise SpecError(f"unsupported kind {kind!r}; allowed: {list(KINDS)}")
        return Hypothesis(
            conditions=tuple(uniq),
            kind=kind,
            comparison=Comparison.from_dict(d.get("comparison")),
            treated=d.get("treated", "treated"),
            alt_treated=d.get("alt_treated", "alt_treated"),
            label=d.get("label", "label"),
            note=str(d.get("note", ""))[:280],
        )

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"conditions": [c.to_dict() for c in self.conditions], "kind": self.kind}
        if self.comparison is not None:
            d["comparison"] = self.comparison.to_dict()
        d["treated"] = self.treated
        d["alt_treated"] = self.alt_treated
        if self.kind in ("screen", "enrich"):
            d["label"] = self.label
        if self.note:
            d["note"] = self.note
        return d

    def canonical(self) -> str:
        core = {"conditions": [c.to_dict() for c in self.conditions], "kind": self.kind,
                "comparison": self.comparison.to_dict() if self.comparison else None}
        if self.kind in ("screen", "enrich"):
            core["label"] = self.label
        return json.dumps(core, sort_keys=True, separators=(",", ":"))

    def key(self) -> str:
        return hashlib.sha1(self.canonical().encode("utf8")).hexdigest()[:16]

    def with_kind(self, kind: str) -> "Hypothesis":
        return Hypothesis(self.conditions, kind=kind, comparison=self.comparison, treated=self.treated,
                          alt_treated=self.alt_treated, label=self.label)

    def design_columns(self) -> set[str]:
        """Columns that belong to the cohort's design and may never appear as conditions."""
        cols = {self.treated, self.alt_treated}
        if self.kind in ("screen", "enrich"):
            cols.add(self.label)
        return cols

    def text(self) -> str:
        body = " AND ".join(c.text() for c in self.conditions)
        if self.comparison is not None:
            body += f"   [{self.comparison.treatment} vs {self.comparison.control}]"
        if self.kind != "subgroup":
            body = f"({self.kind}) " + body
        return body


# ---------------------------------------------------------------------------
# validation against a cohort (or a Table)
# ---------------------------------------------------------------------------
def validate_rule(h: Hypothesis, columns: set[str], meta_of, *, exclude: set[str] | None = None) -> list[str]:
    """Validate a rule against any column table.

    ``columns`` is the set of available column names and ``meta_of(name) -> FeatureMeta``.
    ``exclude`` overrides the design columns that conditions may not mention.
    """
    problems: list[str] = []
    exclude = h.design_columns() if exclude is None else exclude
    for c in h.conditions:
        if c.feature in exclude:
            problems.append(f"{c.feature!r} is a design column and cannot be a hypothesis feature")
            continue
        if c.feature not in columns:
            problems.append(f"unknown feature {c.feature!r}")
            continue
        meta = meta_of(c.feature)
        if meta.kind == "binary":
            if c.op not in BINARY_OPS:
                problems.append(f"{c.feature!r} is binary; use '==' or '!='")
            else:
                rate = meta.pos_rate
                if c.op == "==" and rate < 0.01:
                    problems.append(f"{c.feature!r} is altered/positive in only {rate:.1%} of patients — too rare to be a rule")
                if c.op == "!=" and rate > 0.99:
                    problems.append(f"{c.feature!r} is altered/positive in {rate:.1%} of patients — absence is too rare to be a rule")
        else:
            if c.op not in NUMERIC_OPS:
                problems.append(f"{c.feature!r} is continuous; use '<=', '>=' or 'between'")
                continue
            if meta.near_constant:
                problems.append(f"{c.feature!r} is near-constant (one value holds > {ALMOST_ONE:.0%} of observations)")
                continue
            if c.op == "<=" and meta.quantiles[0] >= c.value:
                problems.append(f"threshold {c.value:g} for {c.feature!r} is outside the observed range (min {meta.quantiles[0]:g})")
            if c.op == ">=" and meta.quantiles[-1] <= c.value:
                problems.append(f"threshold {c.value:g} for {c.feature!r} is outside the observed range (max {meta.quantiles[-1]:g})")
            if c.op == "between" and (c.value < meta.quantiles[0] or c.upper > meta.quantiles[-1]):
                problems.append(f"interval for {c.feature!r} is outside the observed range ({meta.quantiles[0]:g} … {meta.quantiles[-1]:g})")
    return problems


def validate(h: Hypothesis, cohort) -> list[str]:
    """Return a list of human-readable problems (empty = valid) for a survival cohort."""
    problems: list[str] = []
    if h.treated not in cohort.columns:
        problems.append(f"cohort is missing the design column {h.treated!r}")
    if h.comparison is not None and h.alt_treated not in cohort.columns:
        problems.append(f"cohort is missing the alternative-treatment column {h.alt_treated!r} (needed for a comparison)")
    exclude = h.design_columns() | {"treated", "alt_treated", "label", "action", "time", "event"}
    if h.kind == "subgroup":
        # prognosis proxies (age, stage, performance status …) stay in the adjustment set for
        # marker hypotheses; a treatment-policy rule may legitimately select on them
        exclude = exclude | set(cohort.strata) | set(cohort.covariates)
    problems += validate_rule(h, cohort.columns, cohort.meta, exclude=exclude)
    return problems
