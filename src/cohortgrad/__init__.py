"""CohortGrad — verifiable rewards from real patient data for optimizing what a model recommends.

A recommendation rule (``Hypothesis``) is quantified against a ``Cohort`` (survival) or a
``Table`` (binary outcome) and the quantified result becomes a scalar reward for reinforcement
learning.  Four kinds of recommendation share one rule language and one reward skeleton:
subgroup (prognostic / predictive marker), treat (treatment policy), screen (triage / rule-out
test) and enrich (high-risk subgroup selection).
"""
from .cohort import Cohort, FeatureMeta
from .table import Table, TableMeta
from .spec import Condition, Comparison, Hypothesis, SpecError, KINDS, validate
from .verify import Verdict, GateThresholds, PolicyVerdict, PolicyGate, verify, policy_verify
from .decision import ScreenVerdict, EnrichVerdict, DecisionGate, screen_verdict, enrich_verdict
from .verifiers import verify_rule, example_rule, target_kind
from .reward import RewardBreakdown, RewardWeights, Trace, reward, group_advantages
from .decision_reward import screen_reward, enrich_reward, policy_reward, reward_any
from .loop import Attempt, Memory, run_loop, ExhaustivePolicy, BanditPolicy, grammar, primitive_conditions
from .simdata import simulate_cohort
from . import datasets

__version__ = "0.2.0"
__all__ = [
    "Cohort", "FeatureMeta", "Table", "TableMeta", "Condition", "Comparison", "Hypothesis", "SpecError", "KINDS",
    "validate", "Verdict", "GateThresholds", "PolicyVerdict", "PolicyGate", "verify", "policy_verify",
    "ScreenVerdict", "EnrichVerdict", "DecisionGate", "screen_verdict", "enrich_verdict",
    "verify_rule", "example_rule", "target_kind", "RewardBreakdown", "RewardWeights", "Trace", "reward",
    "group_advantages", "screen_reward", "enrich_reward", "policy_reward", "reward_any",
    "Attempt", "Memory", "run_loop", "ExhaustivePolicy", "BanditPolicy", "grammar", "primitive_conditions",
    "simulate_cohort", "datasets",
]
