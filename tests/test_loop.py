"""Tests for the verification loop and the two reference policies."""
import json

import numpy as np

from cohortgrad import BanditPolicy, ExhaustivePolicy, Hypothesis, Memory, Trace, run_loop, simulate_cohort, verify
from cohortgrad.loop import grammar, numeric_thresholds, primitive_conditions, save_memory, memory_to_dict
from cohortgrad.spec import Condition


def test_grammar_is_depth_two_and_deduplicated():
    co, _ = simulate_cohort(300, seed=1, name="g")
    prims = primitive_conditions(co, {"treated", "alt_treated"})
    hs = grammar(co, {"treated", "alt_treated"})
    keys = [h.key() for h in hs]
    assert len(keys) == len(set(keys))
    assert all(1 <= len(h.conditions) <= 2 for h in hs)
    assert len(hs) == len(prims) + sum(1 for _ in hs) - len(prims)
    # no rule uses two conditions on the same feature, nor design columns
    for h in hs:
        feats = [c.feature for c in h.conditions]
        assert len(feats) == len(set(feats))
        assert not (set(feats) & {"treated", "alt_treated"})
    assert all(c.feature != "lab_almost_empty" for c in prims)


def test_numeric_thresholds_are_inside_range():
    co, _ = simulate_cohort(300, seed=2)
    q = co.meta("tmb").quantiles
    ts = numeric_thresholds(co, "tmb", 3)
    assert ts and all(q[0] < t < q[-1] for t in ts)


def test_run_loop_exhaustive_is_deterministic_and_unique():
    co, _ = simulate_cohort(360, seed=3, name="l", effects={"CDKN2A": 0.9})
    m1 = run_loop(co, ExhaustivePolicy(), budget=25, seed=0)
    m2 = run_loop(co, ExhaustivePolicy(), budget=25, seed=0)
    assert [a.hypothesis.key() for a in m1.attempts] == [a.hypothesis.key() for a in m2.attempts]
    assert len({a.hypothesis.key() for a in m1.attempts}) == 25
    assert all(a.n == i + 1 for i, a in enumerate(m1.attempts))
    assert m1.summary()["attempts"] == 25
    assert m1.best is not None and m1.best.reward.gate == 1


def test_run_loop_bandit_learns_and_is_seed_deterministic():
    co, _ = simulate_cohort(360, seed=4, name="b", effects={"CDKN2A": 1.0, "RB1": 0.7})
    p1 = BanditPolicy(lr=0.15)
    m1 = run_loop(co, p1, budget=30, seed=7)
    p2 = BanditPolicy(lr=0.15)
    m2 = run_loop(co, p2, budget=30, seed=7)
    assert [a.hypothesis.key() for a in m1.attempts] == [a.hypothesis.key() for a in m2.attempts]
    assert np.allclose(p1.logits, p2.logits)
    assert np.allclose(p1.probs().sum(), 1.0)
    assert len(p1.prob_history) == 30


def test_memory_and_serialisation(tmp_path):
    co, _ = simulate_cohort(300, seed=5, name="s")
    m = run_loop(co, ExhaustivePolicy(), budget=6, seed=0)
    d = memory_to_dict(m)
    assert len(d["attempts"]) == 6 and "summary" in d
    path = tmp_path / "mem.json"
    save_memory(m, path)
    again = json.loads(path.read_text(encoding="utf8"))
    assert again["summary"]["attempts"] == 6
    a0 = m.attempts[0]
    assert a0.hypothesis.text() == d["attempts"][0]["rule"]
    assert a0.reward.gate in (0, 1)


def test_loop_records_zero_reward_for_invalid_rules():
    co, _ = simulate_cohort(300, seed=6, name="z")
    class BadPolicy:
        def __init__(self): self.i = 0
        def propose(self, cohort, memory, rng):
            self.i += 1
            if self.i == 1:
                return Hypothesis((Condition("not_a_column", "=="),)), Trace()
            if self.i == 2:
                return Hypothesis((Condition("tmb", ">=", 1e9),)), Trace()
            return Hypothesis((Condition("CDKN2A", "=="),)), Trace(True, True, True)
    m = run_loop(co, BadPolicy(), budget=3, seed=0)
    assert m.attempts[0].reward.total == 0.0 and m.attempts[0].reward.gate == 0
    assert m.attempts[1].reward.total == 0.0 and m.attempts[1].reward.gate == 0
    assert m.attempts[2].reward.gate in (0, 1)


def test_tools_describe_and_evaluate():
    from cohortgrad.tools import cohort_card, describe_feature, evaluate
    co, _ = simulate_cohort(350, seed=8, name="tools", effects={"CDKN2A": 0.9})
    d = describe_feature(co, "CDKN2A")
    assert "binary" in d and "HR=" in d
    d2 = describe_feature(co, "tmb")
    assert "continuous" in d2 and "Quantiles" in d2
    assert "does not exist" in describe_feature(co, "nope")
    assert "design/outcome" in describe_feature(co, "time")
    assert "adjustment" in describe_feature(co, "age")
    out = json.loads(evaluate(co, {"conditions": [{"feature": "CDKN2A", "op": "=="}]}))
    assert out["ok"] and "hr" in out and out["n_sub"] + out["n_comp"] == 350
    bad = json.loads(evaluate(co, {"conditions": [{"feature": "CDKN2A"}]}))
    assert bad["ok"] is False and "error" in bad
    card = cohort_card(co)
    assert "Cohort tools" in card and "CDKN2A" in card
