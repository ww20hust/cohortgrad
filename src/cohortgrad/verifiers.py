"""The verifier registry: one interface for every kind of recommendation.

A recommendation rule (``cohortgrad.spec.Hypothesis``) has a ``kind``.  Each kind is scored by its
own verifier on its own target (a survival ``Cohort`` or a binary-outcome ``Table``), and the
result is a verdict with a common ``key()`` and ``hit`` attribute.  The reward module then reads
the verdict through the same three questions for every kind: did the evidence gate pass, how
strong is the evidence, how well-supported is the finding.

======================  ======================  =====================================================
kind                    target                  question the verifier answers
======================  ======================  =====================================================
``subgroup``            Cohort (time, event)    do the selected treated patients have a different
                                                (adjusted) survival than the rest?  (prognostic /
                                                predictive marker hypothesis)
``treat``               Cohort (time, event,    should the drug be given to the selected patients
                        treated 0/1)            and withheld from the rest?  (subgroup HR, inter-
                                                action, g-formula policy value at τ, RMST gain)
``screen``              Table (label 0/1)       should the selected patients be flagged for the
                                                next step (refer / test / admit)?  (sens, spec,
                                                PPV, LR+, LR−, rule-out rate, odds ratio)
``enrich``              Table (label 0/1)       do the selected patients have a higher event rate
                                                than the rest (enrichment / prioritisation)?
======================  ======================  =====================================================
"""
from __future__ import annotations

from .cohort import Cohort
from .decision import DecisionGate, EnrichVerdict, ScreenVerdict, enrich_verdict, screen_verdict
from .spec import KINDS, Hypothesis
from .table import Table
from .verify import GateThresholds, PolicyGate, PolicyVerdict, Verdict, policy_verify, verify

#: target type required by each kind
TARGET = {"subgroup": "cohort", "treat": "cohort", "screen": "table", "enrich": "table"}


def target_kind(target) -> str:
    if isinstance(target, Cohort):
        return "cohort"
    if isinstance(target, Table):
        return "table"
    raise TypeError(f"unsupported verifier target of type {type(target).__name__}")


def verify_rule(h: Hypothesis, target, th: GateThresholds | DecisionGate | PolicyGate | None = None):
    """Run the verifier that matches ``h.kind`` on ``target``.

    A hypothesis whose kind does not match the target's type gets an *unverifiable* verdict:
    ``testable = False`` and a ``reason`` (so the reward can be exactly zero).
    """
    want = TARGET.get(h.kind)
    have = target_kind(target)
    if want != have:
        return unverifiable(h, f"rule kind {h.kind!r} needs a {want} target, got a {have}")
    if h.kind == "subgroup":
        return verify(h, target, th)
    if h.kind == "treat":
        return policy_verify(h, target, th)
    if h.kind == "screen":
        return screen_verdict(h, target, th)
    if h.kind == "enrich":
        return enrich_verdict(h, target, th)
    return unverifiable(h, f"unknown kind {h.kind!r}")


def unverifiable(h: Hypothesis, reason: str):
    """A verdict-shaped object for a rule that cannot be scored at all."""
    return Verdict(hypothesis=h.to_dict(), key=h.key(), n_patients=0, reason=reason)


def example_rule(kind: str, conditions, **extra) -> Hypothesis:
    """Convenience constructor: ``example_rule('treat', [{'feature': 'er', 'op': '>=', 'value': 10}])``."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    return Hypothesis.from_dict({"kind": kind, "conditions": conditions, **extra})


__all__ = ["KINDS", "TARGET", "target_kind", "verify_rule", "unverifiable", "example_rule", "GateThresholds",
           "PolicyGate", "DecisionGate", "Verdict", "PolicyVerdict", "ScreenVerdict", "EnrichVerdict",
           "Cohort", "Table"]
