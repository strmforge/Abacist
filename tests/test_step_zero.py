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

    def test_one_expression_that_writes_different_values_conflicts(self):
        # Each firing first bumps src, then copies it: the two firings write 1 and then 2 to out.
        rule = PropagationRule("bump_copy", "bump", "feeds",
                               effects=[E("src", "add", 1), E("out", "set_ref", "var.src")])
        conflicts = propagate(self.two_feeds(), [rule])["writeConflicts"]
        self.assertEqual([c["ref"] for c in conflicts], ["out"])           # src only sums: no conflict
        self.assertEqual(sorted(w["wrote"] for w in conflicts[0]["writers"] if w["op"] == "set_ref"), [1.0, 2.0])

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


def _with(state: WorldState, **vars) -> WorldState:
    out = state.clone()
    out.vars.update(vars)
    return out


if __name__ == "__main__":
    unittest.main()
