"""The verification loop: a policy proposes, the cohort verifies, the reward is computed, the memory is updated.

Two policies ship with the package so that the loop can be exercised without an LLM:

* ``ExhaustivePolicy`` — enumerates the hypothesis space in a fixed order (the "brute force" baseline);
* ``BanditPolicy``     — a REINFORCE learner over a compact feature-pair grammar; learns, from cohort
                         outcomes alone, which kinds of hypotheses tend to survive verification.

A language-model policy only has to expose the same tiny interface:

    class MyPolicy:
        def propose(self, cohort, memory, rng) -> tuple[Hypothesis, Trace]: ...
        def update(self, cohort, memory, items: list[tuple[Hypothesis, Trace, RewardBreakdown]]) -> None: ...
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .cohort import Cohort
from .decision_reward import reward_any
from .reward import RewardBreakdown, RewardWeights, Trace, reward as compute_reward
from .spec import Condition, Hypothesis, SpecError
from .table import Table
from .verifiers import TARGET, target_kind, verify_rule
from .verify import GateThresholds, Verdict, verify


# ---------------------------------------------------------------------------
# Hypothesis grammar used by the reference policies
# ---------------------------------------------------------------------------
def _round_threshold(t: float, lo: float, hi: float) -> float:
    r = float(f"{t:.3g}")
    if r < t:                      # rounding down would move the cut below the observed value
        r = t
    return r if lo < r < hi else float("nan")


def numeric_thresholds(target, feature: str, n: int = 3) -> list[float]:
    """Candidate cut-points for a continuous feature (``target`` is a Cohort or a Table).

    Interior quantile cut-points (median; quartiles for n=3) rounded for readability, plus — when
    the feature has a floor (a common value at the minimum, e.g. a biomarker that is 0 for
    "negative") — the cut just above the floor, so that "positive vs. zero" is in the grammar.
    """
    q = target.meta(feature).quantiles          # (min, 5, 25, 50, 75, 95, max)
    picks = {1: [q[2]], 2: [q[2], q[3]], 3: [q[2], q[3], q[4]]}.get(n, [q[2], q[4]])
    out: list[float] = []
    for t in picks:
        r = _round_threshold(t, q[0], q[-1])
        if np.isfinite(r) and r not in out:
            out.append(r)
    x = target.values(feature)
    x = x[~np.isnan(x)]
    if x.size and q[0] < q[-1]:
        floor = float(np.mean(x <= q[0]))
        if floor >= 0.05:
            above = x[x > q[0]]
            if above.size:
                r = _round_threshold(float(above.min()), q[0], q[-1])
                if np.isfinite(r) and r not in out:
                    out.append(r)
    return out


def primitive_conditions(target, exclude: set[str] | None = None, both_sides: bool = False) -> list[Condition]:
    """Primitive conditions: binary flags (== and !=) and continuous thresholds (>=; <= if both_sides)."""
    exclude = exclude or set()
    out: list[Condition] = []
    for f in target.features:
        if f in exclude:
            continue
        m = target.meta(f)
        if m.near_constant:
            continue
        if m.kind == "binary":
            if m.pos_rate >= 0.01:
                out.append(Condition(f, "=="))
            if m.pos_rate <= 0.99:
                out.append(Condition(f, "!="))
        else:
            for t in numeric_thresholds(target, f, 2 if len(target) < 300 else 3):
                out.append(Condition(f, ">=", t))
                if both_sides:
                    out.append(Condition(f, "<=", t))
    return out


def grammar(target, design_cols: set[str] | None = None, both_sides: bool = False) -> list[Hypothesis]:
    """Depth ≤ 2 grammar over a Cohort or Table: every primitive and every pair of primitives on different features."""
    prims = primitive_conditions(target, design_cols, both_sides)
    hs: list[Hypothesis] = []
    for c in prims:
        hs.append(Hypothesis((c,)))
    for a, b in itertools.combinations(prims, 2):
        if a.feature == b.feature:
            continue
        hs.append(Hypothesis(tuple(sorted((a, b), key=Condition.sort_key))))
    return hs


def rule_mask(target, h: Hypothesis) -> np.ndarray:
    """Rows selected by a rule on a Cohort or a Table."""
    if isinstance(target, Table):
        return target.rule_mask(h)
    return target.subgroup_mask(h)


# ---------------------------------------------------------------------------
# Memory / results
# ---------------------------------------------------------------------------
@dataclass
class Attempt:
    n: int
    hypothesis: Hypothesis
    verdict: Verdict
    reward: RewardBreakdown
    trace: Trace
    duplicate: bool = False


@dataclass
class Memory:
    """Everything the policy and the harness know after n attempts on one cohort."""
    attempts: list[Attempt] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)             # canonical rule keys already proposed
    masks: list[np.ndarray] = field(default_factory=list)    # subgroup indicators of earlier *gated* rules

    def add(self, a: Attempt) -> None:
        self.attempts.append(a)
        self.seen.add(a.hypothesis.key())

    def jaccard(self, mask: np.ndarray) -> float:
        """Highest overlap (Jaccard index) between a subgroup mask and those of earlier gated rules."""
        best = 0.0
        for m in self.masks:
            inter = float(np.logical_and(mask, m).sum())
            union = float(np.logical_or(mask, m).sum())
            if union > 0:
                best = max(best, inter / union)
        return best

    @property
    def best(self) -> Attempt | None:
        ok = [a for a in self.attempts if a.reward.gate == 1]
        return max(ok, key=lambda a: a.reward.total) if ok else None

    def summary(self) -> dict:
        n = len(self.attempts)
        gate = sum(a.reward.gate for a in self.attempts)
        hits = sum(a.verdict.hit != "none" and not a.duplicate for a in self.attempts)
        pred = sum(a.verdict.hit == "predictive" and not a.duplicate for a in self.attempts)
        return {"attempts": n, "gated": gate, "unique_gated": gate - sum(1 for a in self.attempts if a.duplicate and a.reward.gate == 1),
                "hits": hits, "predictive_hits": pred,
                "hit_rate": hits / n if n else 0.0, "predictive_hit_rate": pred / n if n else 0.0}


def run_loop(cohort, policy, *, budget: int = 50, th=None, weights: RewardWeights | None = None,
             seed: int = 0, design_cols: set[str] | None = None, kind: str | None = None) -> Memory:
    """Run ``budget`` sequential attempts on a Cohort or a Table; every attempt sees the memory of earlier ones.

    ``kind`` (subgroup / treat / screen / enrich) selects the verifier and reward; it defaults to
    the policy's ``kind`` attribute, or to the kind of the hypotheses the policy proposes.
    ``th`` is the threshold object of that verifier (GateThresholds, PolicyGate or DecisionGate).
    """
    rng = np.random.default_rng(seed)
    mem = Memory()
    for t in range(budget):
        h, trace = policy.propose(cohort, mem, rng)
        k = kind or getattr(policy, "kind", None)
        if k is not None and h.kind != k:
            h = h.with_kind(k)
        v = verify_rule(h, cohort, th)            # statistics are always computed: a repeat still gets its (real) reward
        r = reward_any(v, trace, weights)
        dup = h.key() in mem.seen
        if not dup and v.testable:
            # Uniqueness is a property of the partition, not of the text: "X == 0" and "X == 1" define the same
            # split with opposite labels, and a rule that differs by one condition may still select almost the
            # same patients.  Subgroups overlapping an earlier gated rule with Jaccard ≥ 0.95 are repeats.
            mask = rule_mask(cohort, h)
            if isinstance(cohort, Cohort):
                mask = mask[cohort.eligible_mask(h)]
            dup = mem.jaccard(mask) >= 0.95
            if not dup:
                mem.masks.append(mask)
        a = Attempt(t + 1, h, v, r, trace, duplicate=dup)
        mem.add(a)
        upd = getattr(policy, "update", None)
        if upd is not None:
            upd(cohort, mem, [a])
    return mem


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------
class ExhaustivePolicy:
    """Deterministic baseline: spend the budget on the first `budget` hypotheses of the grammar.

    Because the grammar is sorted by feature order, this is a fair stand-in for "test the obvious
    single markers first"; the bandit below has to learn to do better with the same budget.
    """

    def __init__(self, design_cols: set[str] | None = None, kind: str | None = None, both_sides: bool = False):
        self.design_cols = design_cols or {"treated", "alt_treated"}
        self.kind = kind
        self.both_sides = both_sides
        self._cache: dict[str, list[Hypothesis]] = {}

    def propose(self, cohort, memory: Memory, rng) -> tuple[Hypothesis, Trace]:
        if cohort.name not in self._cache:
            hs = grammar(cohort, self.design_cols, both_sides=self.both_sides)
            if self.kind is not None:
                hs = [h.with_kind(self.kind) for h in hs]
            self._cache[cohort.name] = hs
        hs = self._cache[cohort.name]
        for h in hs:
            if h.key() not in memory.seen:
                return h, Trace(used_feature_detail=False, used_cohort_tool=False, has_reasoning=True, n_conditions=len(h.conditions))
        # exhausted the grammar → propose a random duplicate
        return hs[int(rng.integers(len(hs)))], Trace(has_reasoning=True)


class BanditPolicy:
    """A tiny policy-gradient learner over hypothesis *templates* (buckets).

    The grammar is partitioned into buckets by feature kind and condition count:

        binary_1           a single altered/unaltered gene
        binary_binary      a conjunction of two gene flags
        binary_continuous  a gene flag paired with a threshold on a continuous marker

    The policy keeps logits θ over the buckets, samples a bucket from softmax(θ / τ), then a
    hypothesis uniformly inside it.  Every ``batch`` attempts it applies a GRPO-style update on
    the sliding window of recent attempts: rewards are z-scored within the window and the
    REINFORCE gradient  ∂/∂θ_j log π(bucket) = 1[j = bucket] − π_j  is weighted by the
    advantage.  No labels, no literature — only the cohort's reward.
    """

    BUCKETS = ("binary_1", "binary_binary", "binary_continuous")

    def __init__(self, lr: float = 0.15, temperature: float = 1.0, batch: int = 5, window: int = 20,
                 design_cols: set[str] | None = None, kl: float = 0.0, kind: str | None = None,
                 both_sides: bool = False):
        self.lr = lr
        self.temperature = temperature
        self.batch = batch
        self.window = window
        self.kl = kl
        self.kind = kind
        self.both_sides = both_sides
        self.design_cols = design_cols or {"treated", "alt_treated"}
        self._cache: dict[str, dict[str, list[Hypothesis]]] = {}
        self._z0 = np.zeros(len(self.BUCKETS))
        self.logits = np.zeros(len(self.BUCKETS))
        self.history: list[tuple[int, float]] = []
        self.prob_history: list[list[float]] = []

    def _bank(self, cohort) -> dict[str, list[Hypothesis]]:
        if cohort.name in self._cache:
            return self._cache[cohort.name]
        prims = primitive_conditions(cohort, self.design_cols, both_sides=self.both_sides)
        if self.kind is not None:
            prims = [c for c in prims]
        bank: dict[str, list[Hypothesis]] = {b: [] for b in self.BUCKETS}
        for c in prims:
            if cohort.meta(c.feature).kind == "binary":
                bank["binary_1"].append(Hypothesis((c,)))
        for a, b in itertools.combinations(prims, 2):
            if a.feature == b.feature:
                continue
            ka, kb = cohort.meta(a.feature).kind, cohort.meta(b.feature).kind
            pair = Hypothesis(tuple(sorted((a, b), key=Condition.sort_key)))
            if ka == kb == "binary":
                bank["binary_binary"].append(pair)
            elif ka != kb:
                bank["binary_continuous"].append(pair)
        if self.kind is not None:
            bank = {k: [h.with_kind(self.kind) for h in v] for k, v in bank.items()}
        self._cache[cohort.name] = bank
        return bank

    def probs(self) -> np.ndarray:
        z = self.logits / self.temperature
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def propose(self, cohort, memory: Memory, rng) -> tuple[Hypothesis, Trace]:
        bank = self._bank(cohort)
        p = self.probs()
        self.prob_history.append([round(float(x), 4) for x in p])
        avail = np.array([len(bank[b]) > 0 for b in self.BUCKETS], dtype=float)
        pa = p * avail
        if pa.sum() <= 0:
            raise ValueError(f"no hypotheses available for target {cohort.name!r}")
        pa /= pa.sum()
        idx = int(rng.choice(len(self.BUCKETS), p=pa))
        hs = bank[self.BUCKETS[idx]]
        # uniform inside the bucket, retrying a few times to avoid repeats
        if not hs:
            raise ValueError(f"bucket {self.BUCKETS[idx]!r} is empty for target {cohort.name!r}")
        for _ in range(12):
            h = hs[int(rng.integers(len(hs)))]
            if h.key() not in memory.seen:
                break
        self._last_idx = idx
        return h, Trace(used_feature_detail=True, used_cohort_tool=True, has_reasoning=True, n_conditions=len(h.conditions))

    def update(self, cohort: Cohort, memory: Memory, items) -> None:
        a = items[-1]
        self.history.append((self._last_idx, a.reward.total))
        if len(self.history) % self.batch != 0 or len(self.history) < 2 * self.batch:
            return
        win = self.history[-self.window:]
        rs = np.array([r for _, r in win])
        sd = rs.std()
        if sd < 1e-9:
            return
        adv = np.clip((rs - rs.mean()) / sd, -3.0, 3.0)
        p = self.probs()
        grad = np.zeros_like(self.logits)
        for (i, _), a_i in zip(win, adv):
            g = -p.copy()
            g[i] += 1.0
            grad += float(a_i) * g
        grad /= len(win)
        # KL regulariser toward the prior: keeps every bucket alive early on, when a single
        # lucky attempt would otherwise collapse the policy onto one template
        kl_grad = p - self._prior_probs
        self.logits = np.clip(self.logits + (self.lr * grad - self.kl * kl_grad) / self.temperature, -3.0, 3.0)

    @property
    def _prior_probs(self) -> np.ndarray:
        z = self._z0 / self.temperature
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------
def memory_to_dict(mem: Memory) -> dict:
    return {
        "summary": mem.summary(),
        "attempts": [
            {"n": a.n, "rule": a.hypothesis.text(), "key": a.hypothesis.key(), "duplicate": a.duplicate,
             "verdict": a.verdict.to_dict(), "reward": a.reward.to_dict()}
            for a in mem.attempts
        ],
    }


def save_memory(mem: Memory, path: str | Path) -> None:
    Path(path).write_text(json.dumps(memory_to_dict(mem), indent=1, ensure_ascii=False), encoding="utf8")
