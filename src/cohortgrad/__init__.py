"""CohortGrad — verifiable cohort rewards for optimizing hypotheses with large models.

Public API
----------
Cohort, Hypothesis, Condition, verify, reward, run_loop, simulate_cohort
"""
from .cohort import Cohort, FeatureMeta
from .spec import Condition, Comparison, Hypothesis, SpecError, validate
from .verify import Verdict, GateThresholds, verify
from .reward import RewardBreakdown, RewardWeights, Trace, reward, group_advantages
from .loop import Attempt, Memory, run_loop, ExhaustivePolicy, BanditPolicy, grammar, primitive_conditions
from .simdata import simulate_cohort

__version__ = "0.1.0"
__all__ = [
    "Cohort", "FeatureMeta", "Condition", "Comparison", "Hypothesis", "SpecError", "validate",
    "Verdict", "GateThresholds", "verify", "RewardBreakdown", "RewardWeights", "Trace", "reward",
    "group_advantages", "Attempt", "Memory", "run_loop", "ExhaustivePolicy", "BanditPolicy",
    "grammar", "primitive_conditions", "simulate_cohort",
]
