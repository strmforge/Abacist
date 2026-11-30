"""Step 0 is the same for every planner and simulator.

`plan`, `plan_concurrent`, `simulate` and `simulate_concurrent` all start from
`settle_initial(initial_state, rules)`: the initial state with only the rules marked
`settle=True` applied. By default rules are reactions and fire only after a step's action,
so step 0 is the recorded state itself. Every rule fires once after every step.

The fixed cases come from an independent review of the planner's start: the same inputs through the
planners and the simulators must give the same paths, end values and hard-constraint
verdicts. A random check replays every plan the planner returns through the simulator's
step function and compares the earliest goal depth with an exhaustive simulation.
"""
from __future__ import annotations

import random
import unittest

from abacist.concurrent import plan_concurrent, simulate_concurrent
from abacist.core import (
    Action,
    Constraint,
    Entity,
    Goal,
    PropagationRule,
    Relation,
    StateEffect as E,
    StatePredicate as P,
    WorldState,
    _apply_step,
    counterfactual,
    plan,
    propagate,
    settle_initial,
    simulate,
)


def world(initial_ready: bool | None = None) -> WorldState:
    attrs = {} if initial_ready is None else {"ready": initial_ready}
    return WorldState(
        entities={"a": Entity("a", "node", attrs={"approved": True}), "b": Entity("b", "node", attrs=attrs)},
        relations={"ab": Relation("ab", "a", "b", "feeds")},
        vars={"count": 0},
    )


def rule(effect: E, settle: bool = False) -> PropagationRule:
    return PropagationRule("feed", "feed", "feeds", source_conditions=[P("entity.{src}.approved", "eq", True)],
                           effects=[effect], settle=settle)


NOOP = Action("noop", "noop", actor="ops", effects=[E("n", "set", 1)])
DEPLOY = Action("deploy", "deploy", actor="ops", preconditions=[P("entity.b.ready", "eq", True)],
                effects=[E("entity.b.deployed", "set", True)])
DEPLOYED = Goal("deployed", "deployed", [P("entity.b.deployed", "eq", True)])


def outcomes(w, goal, actions, rules, constraints=(), budget=1):
    """Earliest goal paths and their end values, from each of the four entry points."""
    constraints = list(constraints)
    p = plan(w, goal, actions, rules, constraints, max_depth=budget)
    s = simulate(w, actions, rules, constraints, horizon=budget, max_branches=10_000)
    cp = plan_concurrent(w, goal, actions, rules, constraints, max_ticks=budget)
    cs = simulate_concurrent(w, actions, rules, constraints, horizon=budget, max_branches=10_000)

    def row(path, st, ok):
        return (tuple(path), st.vars.get("count"), st.entities["b"].attrs.get("ready"), bool(ok))

    plans = sorted(row(x["actionPath"], x["finalState"], x["hardConstraintsProvenOk"]) for x in p["plans"])
    sims = sorted(row(b["actionPath"], b["finalState"], b["hardConstraintsProvenOk"]) for b in s["branches"]
                  if goal.is_satisfied(b["finalState"]) and b["hardConstraintsOk"])
    cplans = sorted(row([next(iter(j.values())) for j in x["jointPath"]], x["finalState"], x["hardConstraintsProvenOk"])
                    for x in cp["plans"])
    csims = sorted(row([next(iter(j.values())) for j in b["jointPath"]], b["finalState"], b["hardConstraintsProvenOk"])
                   for b in cs["branches"] if goal.is_satisfied(b["finalState"]) and b["hardConstraintsOk"])
    return {"plan": plans, "simulate": sims, "plan_concurrent": cplans, "simulate_concurrent": csims,
            "overwrites": (p["initialOverwrites"], s["initialOverwrites"], cp["initialOverwrites"],
                           cs["initialOverwrites"])}


class TestStepZeroIsShared(unittest.TestCase):
    def agree(self, out, expected):
        for entry in ("plan", "simulate", "plan_concurrent", "simulate_concurrent"):
            with self.subTest(entry=entry):
                self.assertEqual(out[entry], expected)

    # ------------------------------------------------ reactions (the default)
    def test_a_derived_value_appears_after_the_first_step(self):
        rules = [rule(E("entity.{dst}.ready", "set", True))]
        self.agree(outcomes(world(), DEPLOYED, [NOOP, DEPLOY], rules, budget=1), [])
        self.agree(outcomes(world(), DEPLOYED, [NOOP, DEPLOY], rules, budget=2),
                   [(("noop", "deploy"), 0, True, True)])

    def test_a_reaction_does_not_undo_a_recorded_precondition_before_the_first_step(self):
        out = outcomes(world(True), DEPLOYED, [NOOP, DEPLOY], [rule(E("entity.{dst}.ready", "set", False))])
        self.agree(out, [(("deploy",), 0, False, True)])
        self.assertEqual(out["overwrites"], ([], [], [], []))

    def test_an_accumulating_reaction_counts_once_per_step(self):
        rules = [rule(E("count", "add", 1))]
        for target, expected in ((1, [(("noop",), 1, None, True)]), (2, [])):
            goal = Goal("g", "g", [P("n", "eq", 1), P("count", "eq", target)])
            with self.subTest(count=target):
                self.agree(outcomes(world(), goal, [NOOP], rules), expected)

    def test_a_hard_constraint_is_judged_on_the_same_count(self):
        quota = Constraint("quota", "count reaches 2", [P("count", "gte", 2)])
        out = outcomes(world(), Goal("done", "done", [P("n", "eq", 1)]), [NOOP], [rule(E("count", "add", 1))], [quota])
        self.agree(out, [])        # count is 1 after one step everywhere, so no entry proves the quota

    def test_step_zero_checks_the_recorded_state(self):
        goal = Goal("c1", "count is 1", [P("count", "eq", 1)])
        out = outcomes(world(), goal, [NOOP], [rule(E("count", "add", 1))], budget=0)
        self.agree(out, [])
        self.assertEqual(outcomes(world(), goal, [NOOP], [rule(E("count", "add", 1))], budget=1)["plan"],
                         [(("noop",), 1, None, True)])

    # ------------------------------------------------ standing derivations (settle=True)
    def test_a_settling_rule_holds_before_the_first_step(self):
        rules = [rule(E("entity.{dst}.ready", "set", True), settle=True)]
        self.agree(outcomes(world(), DEPLOYED, [NOOP, DEPLOY], rules, budget=1), [(("deploy",), 0, True, True)])

    def test_a_settling_rule_that_contradicts_the_record_is_reported(self):
        out = outcomes(world(True), DEPLOYED, [NOOP, DEPLOY], [rule(E("entity.{dst}.ready", "set", False), settle=True)])
        self.agree(out, [])
        expected = [{"ref": "entity.b.ready", "recorded": True, "derived": False}]
        self.assertEqual(out["overwrites"], (expected,) * 4)

    def test_an_overwritten_relation_attribute_is_reported_too(self):
        w = world()
        w.relations["ab"].attrs["checked"] = False
        settle = PropagationRule("check", "check", "feeds", source_conditions=[P("entity.{src}.approved", "eq", True)],
                                 effects=[E("rel.{rel}.checked", "set", True)], settle=True)
        out = outcomes(w, DEPLOYED, [NOOP, DEPLOY], [settle])
        expected = [{"ref": "rel.ab.checked", "recorded": False, "derived": True}]
        self.assertEqual(out["overwrites"], (expected,) * 4)

    def test_a_step_zero_write_conflict_is_reported_whatever_the_rule_order(self):
        # Two settling rules write opposite values to one attribute; which one wins depends only on
        # rule ids, so every entry point must say so, even when nothing recorded was overwritten.
        for ids in (("r_false", "r_true"), ("r_true", "r_false")):
            rules = [PropagationRule(rid, rid, "feeds", effects=[E("rel.{rel}.checked", "set", rid == "r_true")],
                                     settle=True) for rid in ids]
            w = world()
            goal = Goal("checked", "checked", [P("rel.ab.checked", "eq", True)])
            p = plan(w, goal, [NOOP], rules, [], max_depth=1)
            s = simulate(w, [NOOP], rules, [], horizon=1)
            cp = plan_concurrent(w, goal, [NOOP], rules, [], max_ticks=1)
            cs = simulate_concurrent(w, [NOOP], rules, [], horizon=1)
            with self.subTest(order=ids):
                for res in (p, s, cp, cs):
                    self.assertEqual(len(res["initialWriteConflicts"]), 1)
                    self.assertEqual(res["initialWriteConflicts"][0]["ref"], "rel.ab.checked")
                self.assertGreaterEqual(s["propagationWriteConflictCount"], 1)

    def test_a_small_weight_change_is_an_overwrite_and_a_changed_outcome(self):
        w = world()
        w.relations["ab"].weight = 1.00001
        settle = PropagationRule("w", "w", "feeds", effects=[E("rel.{rel}.weight", "set", 1.00002)], settle=True)
        out = outcomes(w, DEPLOYED, [NOOP, DEPLOY], [settle])
        expected = [{"ref": "rel.ab.weight", "recorded": 1.00001, "derived": 1.00002}]
        self.assertEqual(out["overwrites"], (expected,) * 4)
        heavy = Goal("heavy", "weight above 1.000015", [P("rel.ab.weight", "gt", 1.000015)])
        cf = counterfactual(world(), E("rel.ab.weight", "set", 1.00002), [NOOP], [], [], goal=heavy, horizon=1)
        self.assertTrue(cf["goalDelta"]["flipsReachability"])
        self.assertIn("rel.ab.weight", [d["ref"] for d in cf["stateDiffs"]])
        self.assertTrue(cf["changedOutcome"])

    def test_a_rule_that_depends_on_a_small_weight_change_still_fires(self):
        w = world()
        w.relations["ab"].weight = 0.12341
        rules = [
            PropagationRule("a_raise", "raise", "feeds", effects=[E("rel.{rel}.weight", "set", 0.12344)], settle=True),
            PropagationRule("b_flag", "flag", "feeds", relation_conditions=[P("rel.{rel}.weight", "gt", 0.12342)],
                            effects=[E("entity.{dst}.flagged", "set", True)], settle=True),
        ]
        start = settle_initial(w, rules)
        self.assertTrue(start["finalState"].entities["b"].attrs.get("flagged"))
        self.assertEqual(start["hopCount"], 2)

    def test_an_accumulating_rule_cannot_settle(self):
        with self.assertRaises(ValueError):
            plan(world(), DEPLOYED, [NOOP], [rule(E("count", "add", 1), settle=True)], [], max_depth=1)
        with self.assertRaises(ValueError):
            simulate(world(), [NOOP], [rule(E("count", "add", 1), settle=True)], [], horizon=1)


class TestPlansReplayThroughTheSimulator(unittest.TestCase):
    """Random small worlds with settling and reacting rules: every plan replays, and the
    earliest depth at which the planner reaches the goal is the earliest depth at which an
    exhaustive simulation does."""

    def test_random_worlds(self):
        rng = random.Random(20261130)
        names = ["x", "y", "z"]
        mismatches = []
        stepped = 0
        for case in range(1000):
            st = WorldState(
                entities={"a": Entity("a", "node", attrs={"on": rng.random() < 0.5}), "b": Entity("b", "node")},
                relations={"ab": Relation("ab", "a", "b", "feeds")},
                vars={v: rng.randint(0, 2) for v in names},
            )
            rules = []
            for i in range(rng.randint(0, 2)):
                settle = rng.random() < 0.5
                ops = ["set"] if settle else ["set", "add"]
                rules.append(PropagationRule(
                    f"r{i}", f"r{i}", "feeds", source_conditions=[P("entity.{src}.on", "eq", True)],
                    relation_conditions=[P(rng.choice(names), rng.choice(["gte", "lte"]), rng.randint(0, 2))],
                    effects=[E(rng.choice(names + ["entity.{dst}.flag"]), rng.choice(ops), rng.choice([0, 1, 2]))],
                    settle=settle))
            acts = []
            for i in range(rng.randint(2, 4)):
                pre = [P(rng.choice(names), rng.choice(["eq", "gte", "lte"]), rng.randint(0, 2))
                       for _ in range(rng.randint(0, 1))]
                if rng.random() < 0.3:
                    pre.append(P("entity.b.flag", "exists"))
                eff = [E(rng.choice(names), rng.choice(["set", "add"]), rng.choice([-1, 1, 2]))]
                acts.append(Action(f"a{i}", f"a{i}", preconditions=pre, effects=eff, repeatable=rng.random() < 0.4))
            target = rng.choice(names)
            goal = Goal("g", "g", [P(target, "eq", rng.choice([v for v in range(5) if v != st.vars[target]]))])
            depth = rng.randint(1, 3)
            res = plan(st, goal, acts, rules, [], max_depth=depth, max_states=10 ** 6)
            stepped += any(p["actionPath"] for p in res["plans"])
            by_id = {a.id: a for a in acts}
            for p in res["plans"]:
                cur = settle_initial(st, rules)["finalState"]
                for aid in p["actionPath"]:
                    cur = _apply_step(cur, by_id[aid], rules, [])["state"]
                if not goal.is_satisfied(cur) or cur.canonical_signature() != p["finalState"].canonical_signature():
                    mismatches.append((case, "replay", p["actionPath"]))
            earliest_plan = min((len(p["actionPath"]) for p in res["plans"]), default=None)
            earliest_sim = None
            for d in range(depth + 1):
                sim = simulate(st, acts, rules, [], horizon=d, max_branches=10 ** 5)
                if any(len(b["actionPath"]) == d and goal.is_satisfied(b["finalState"]) for b in sim["branches"]):
                    earliest_sim = d
                    break
            if earliest_plan != earliest_sim:
                mismatches.append((case, "earliest", earliest_plan, earliest_sim))
        self.assertEqual(mismatches, [])
        self.assertGreater(stepped, 60)          # the check exercises plans that take steps


class TestConflictsAndCounterfactualJudgeLikeThePlanner(unittest.TestCase):
    """Write conflicts are judged on the values actually written; a counterfactual counts a goal
    path as reachable only if the planner would accept it."""

    def two_feeds(self) -> WorldState:
        return WorldState(entities={"a": Entity("a", "n"), "b": Entity("b", "n"), "c": Entity("c", "n")},
                          relations={"ab": Relation("ab", "a", "b", "feeds"), "cb": Relation("cb", "c", "b", "feeds")},
                          vars={"one": 1, "src": 0})

    def test_two_expressions_that_write_the_same_value_do_not_conflict(self):
        rules = [PropagationRule("r_set", "set", "feeds", effects=[E("out", "set", 1)]),
                 PropagationRule("r_ref", "ref", "feeds", effects=[E("out", "set_ref", "var.one")])]
        self.assertEqual(propagate(self.two_feeds(), rules)["writeConflicts"], [])

    def test_identical_firings_do_not_conflict(self):
        # The same rule on two relations: any order gives the same result, so there is no conflict.
        rule = PropagationRule("bump_copy", "bump", "feeds",
                               effects=[E("src", "add", 1), E("out", "set_ref", "var.src")])
        self.assertEqual(propagate(self.two_feeds(), [rule])["writeConflicts"], [])

    def test_a_copy_whose_result_depends_on_rule_order_conflicts(self):
        # Each rule sets its own source, then copies it: whichever runs last decides out.
        rules = [PropagationRule("r1", "r1", "feeds", effects=[E("src", "set", 1), E("out", "set_ref", "var.src")]),
                 PropagationRule("r2", "r2", "feeds", effects=[E("src", "set", 2), E("out", "set_ref", "var.src")])]
        w = WorldState(entities={"a": Entity("a", "n"), "b": Entity("b", "n")},
                       relations={"ab": Relation("ab", "a", "b", "feeds")}, vars={"src": 0})
        self.assertEqual({c["ref"] for c in propagate(w, rules)["writeConflicts"]}, {"src", "out"})

    def test_a_max_or_sum_over_a_source_changed_in_the_same_hop_conflicts(self):
        for op in ("max_ref", "add_ref"):
            rules = [PropagationRule("a_raise", "raise", "feeds", effects=[E("src", "set", 2)]),
                     PropagationRule("b_read", "read", "feeds", effects=[E("out", op, "var.src")])]
            w = WorldState(entities={"a": Entity("a", "n"), "b": Entity("b", "n")},
                           relations={"ab": Relation("ab", "a", "b", "feeds")}, vars={"src": 1, "out": 0})
            with self.subTest(op=op):
                conflicts = propagate(w, rules)["writeConflicts"]
                self.assertEqual([c["ref"] for c in conflicts], ["out"])
                self.assertEqual(conflicts[0]["orderSensitiveFirings"], ["a_raise@ab", "b_read@ab"])
                # Stable sources commute: no conflict.
                stable = [PropagationRule("a_add", "a", "feeds", effects=[E("out", op, "var.one")]),
                          PropagationRule("b_add", "b", "feeds", effects=[E("out", op, "var.one")])]
                w2 = WorldState(entities=w.entities, relations=w.relations, vars={"one": 1, "out": 0})
                self.assertEqual(propagate(w2, stable)["writeConflicts"], [])

    def test_a_counterfactual_does_not_count_a_path_that_breaks_a_hard_constraint(self):
        finish = Action("finish", "finish", "op", effects=[E("done", "set", True)])
        goal = Goal("done", "done", [P("done", "eq", True)])
        safe = [Constraint("safe", "safe", [P("safe", "eq", True)])]
        start = WorldState(entities={"a": Entity("a", "n")}, vars={"safe": True, "done": False, "blocked": False})
        # Unsafe after the intervention: the only goal path now breaks the hard constraint.
        cf = counterfactual(start, E("safe", "set", False), [finish], [], safe, goal=goal, horizon=1,
                            include_idle_branch=False)
        self.assertEqual(cf["goalDelta"]["counterfactualReachableGoalPaths"], [])
        self.assertTrue(cf["goalDelta"]["flipsReachability"])
        self.assertTrue(cf["changedOutcome"])
        self.assertFalse(plan(_with(start, safe=False), goal, [finish], [], safe,
                              max_depth=1)["reachable"])
        # Unreachable before and after: a violating path that disappears is not a flip.
        gated = Action("finish", "finish", "op", [P("blocked", "eq", False)], [E("done", "set", True)])
        unsafe = _with(start, safe=False)
        cf2 = counterfactual(unsafe, E("blocked", "set", True), [gated], [], safe, goal=goal, horizon=1,
                             include_idle_branch=False)
        self.assertEqual(cf2["goalDelta"]["baselineReachableGoalPaths"], [])
        self.assertFalse(cf2["goalDelta"]["flipsReachability"])


class TestOrderAndCounterfactualBoundaries(unittest.TestCase):
    """Order-sensitive sums and maxima are conflicts; a counterfactual counts goals met before
    the last step."""

    T0 = P("clock.tick", "eq", 0)
    DONE = P("done", "eq", True)

    def world(self, **fields):
        return WorldState(entities={"a": Entity("a", "node"), "b": Entity("b", "node")},
                          relations={"ab": Relation("ab", "a", "b", "feeds")}, vars={"done": False, **fields})

    def settle(self, rid, ref, value, op="set", preds=()):
        return PropagationRule(rid, rid, "feeds", source_conditions=[self.T0, *preds], effects=[E(ref, op, value)],
                               settle=True)

    def test_order_sensitive_max_and_sum_are_conflicts_at_the_start_and_in_steps(self):
        for setter in ("a_set", "z_set"):
            rules = [self.settle(setter, "src", 2), self.settle("m_read", "score", "var.src", op="max_ref"),
                     self.settle("n_floor", "score", "var.floor", op="max_ref")]
            settled = settle_initial(self.world(src=0, floor=1, score=0), rules)
            with self.subTest(setter=setter):
                self.assertIn("score", [c["ref"] for c in settled["writeConflicts"]])
            step = propagate(self.world(src=0, total=0), [
                PropagationRule(setter, setter, "feeds", effects=[E("src", "set", 2)]),
                PropagationRule("m_ref", "m_ref", "feeds", effects=[E("total", "add_ref", "var.src")]),
                PropagationRule("n_fixed", "n_fixed", "feeds", effects=[E("total", "add", 1)])])
            with self.subTest(setter=setter, where="step"):
                self.assertIn("total", [c["ref"] for c in step["writeConflicts"]])

    def test_a_counterfactual_counts_a_goal_met_before_the_last_step(self):
        go = Action("go", "go", "op", [P("ready", "eq", True)], [E("done", "set", True)])
        undo = Action("undo", "undo", "op", effects=[E("done", "set", False)], repeatable=True)
        goal = Goal("done", "done", [self.DONE])
        cf = counterfactual(self.world(ready=True), E("ready", "set", False), [go, undo], [], [], goal=goal,
                            horizon=2, include_idle_branch=False)
        self.assertTrue(cf["goalDelta"]["flipsReachability"])
        self.assertTrue(cf["changedOutcome"])
        # Already met at step 0 before the intervention, not after it.
        cf0 = counterfactual(self.world(done=True), E("done", "set", False), [undo], [], [], goal=goal, horizon=1,
                             include_idle_branch=False)
        self.assertTrue(cf0["goalDelta"]["flipsReachability"])


def _with(state: WorldState, **vars) -> WorldState:
    out = state.clone()
    out.vars.update(vars)
    return out


if __name__ == "__main__":
    unittest.main()
