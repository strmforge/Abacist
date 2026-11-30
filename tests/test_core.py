"""Regression and property tests for the core: signatures, conflicts, invariants, pending facts.

1. Canonical state signatures are stable for set-valued fields.
2. Same-hop propagation write conflicts are reported, not silently resolved.
3. Hard constraints declared with `scope="path"` are invariants along a path.
4. Plans report hard-constraint facts that are still missing, and can be required to be proven.

The last test compares `plan` with an independent brute-force search on random small problems.
"""
from __future__ import annotations

import os
import random
import subprocess
import sys
import unittest
from pathlib import Path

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
    check,
    plan,
    propagate,
    simulate,
)

ROOT = Path(__file__).resolve().parents[1]


class TestSetValuedSignature(unittest.TestCase):
    def test_equal_sets_with_different_insertion_order_share_a_signature(self) -> None:
        items = [f"clue{i}" for i in range(40)]
        forward = set(items)
        backward: set[str] = set()
        for x in reversed(items):
            backward.add(x)
        self.assertEqual(forward, backward)
        s1 = WorldState(vars={"known": forward, "tags": frozenset(items)})
        s2 = WorldState(vars={"known": backward, "tags": frozenset(reversed(items))})
        self.assertEqual(s1.canonical_signature(), s2.canonical_signature())
        s3 = WorldState(vars={"known": set(items[:-1])})
        self.assertNotEqual(s1.canonical_signature(), s3.canonical_signature())

    def test_signature_does_not_depend_on_the_process_hash_seed(self) -> None:
        code = (
            "from abacist.core import WorldState;"
            "print(WorldState(vars={'k': set('abcdefghijklmnop'), 'n': 1}).canonical_signature())"
        )
        outputs = set()
        for seed in ("1", "2", "3"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
            res = subprocess.run(
                [sys.executable, "-B", "-c", code], cwd=str(ROOT), env=env,
                capture_output=True, text=True, encoding="utf-8", check=True,
            )
            outputs.add(res.stdout.strip())
        self.assertEqual(len(outputs), 1)

    def test_signature_of_plain_states_is_unchanged(self) -> None:
        import json
        st = WorldState(vars={"a": 1, "b": [1, 2], "c": {"x": None}})
        expected = json.dumps(
            {"tick": 0, "cycles": {}, "vars": st.vars, "entities": {}, "relations": {}},
            sort_keys=True, ensure_ascii=False, default=str,
        )
        self.assertEqual(st.canonical_signature(), expected)


class TestPropagationWriteConflicts(unittest.TestCase):
    def _state(self) -> WorldState:
        return WorldState(
            entities={"a": Entity("a", "n"), "b": Entity("b", "n", attrs={"v": 0})},
            relations={"r": Relation("r", "a", "b", "k")},
        )

    def test_conflicting_set_writes_are_reported(self) -> None:
        r1 = PropagationRule("A", "set 1", "k", effects=[E("entity.{dst}.v", "set", 1)])
        r2 = PropagationRule("B", "set 2", "k", effects=[E("entity.{dst}.v", "set", 2)])
        out = propagate(self._state(), [r1, r2])
        # Resolution is unchanged (sorted order, last write wins) ...
        self.assertEqual(out["finalState"].entities["b"].attrs["v"], 2)
        # ... but it is no longer silent.
        self.assertEqual(len(out["writeConflicts"]), 1)
        conflict = out["writeConflicts"][0]
        self.assertEqual(conflict["ref"], "entity.b.v")
        self.assertEqual([w["ruleId"] for w in conflict["writers"]], ["A", "B"])

    def test_commuting_and_agreeing_writes_are_not_conflicts(self) -> None:
        adds = [
            PropagationRule("A", "+1", "k", effects=[E("entity.{dst}.v", "add", 1)]),
            PropagationRule("B", "+2", "k", effects=[E("entity.{dst}.v", "add", 2)]),
        ]
        out = propagate(self._state(), adds)
        self.assertEqual(out["writeConflicts"], [])
        self.assertEqual(out["finalState"].entities["b"].attrs["v"], 3.0)
        same = [
            PropagationRule("A", "set 1", "k", effects=[E("entity.{dst}.v", "set", 1)]),
            PropagationRule("B", "set 1", "k", effects=[E("entity.{dst}.v", "set", 1)]),
        ]
        self.assertEqual(propagate(self._state(), same)["writeConflicts"], [])

    def test_var_prefix_and_bare_name_are_the_same_reference(self) -> None:
        st = WorldState(entities={"a": Entity("a", "n"), "b": Entity("b", "n")},
                        relations={"r": Relation("r", "a", "b", "k")}, vars={"flag": 0})
        rules = [
            PropagationRule("A", "set", "k", effects=[E("var.flag", "set", 1)]),
            PropagationRule("B", "set", "k", effects=[E("flag", "set", 2)]),
        ]
        conflicts = propagate(st, rules)["writeConflicts"]
        self.assertEqual([c["ref"] for c in conflicts], ["flag"])

    def test_simulate_surfaces_conflicts(self) -> None:
        r1 = PropagationRule("A", "set 1", "k", effects=[E("entity.{dst}.v", "set", 1)])
        r2 = PropagationRule("B", "set 2", "k", effects=[E("entity.{dst}.v", "set", 2)])
        sim = simulate(self._state(), [], [r1, r2], [], horizon=1)
        self.assertEqual(sim["propagationWriteConflictCount"], 1)
        self.assertIn("writeConflicts", sim["branches"][0]["steps"][0])
        self.assertTrue(any("entity.b.v" in msg for msg in sim["uncomputableBoundaries"]))


class TestPathInvariants(unittest.TestCase):
    def _problem(self, scope: str):
        s = WorldState(vars={"x": 0})
        acts = [
            Action("up2", "x+2", effects=[E("x", "add", 2)]),
            Action("down1", "x-1", effects=[E("x", "add", -1)]),
        ]
        cons = [Constraint("cap", "x <= 1", conditions=[P("x", "lte", 1)], scope=scope)]
        goal = Goal("g", "x == 1", [P("x", "eq", 1)])
        return s, acts, cons, goal

    def test_final_scope_keeps_the_original_behaviour(self) -> None:
        s, acts, cons, goal = self._problem("final")
        res = plan(s, goal, acts, [], cons, max_depth=3)
        self.assertEqual(sorted(p["actionPath"] for p in res["plans"]), [["down1", "up2"], ["up2", "down1"]])

    def test_path_scope_rejects_a_path_through_a_forbidden_state(self) -> None:
        s, acts, cons, goal = self._problem("path")
        res = plan(s, goal, acts, [], cons, max_depth=3)
        self.assertEqual([p["actionPath"] for p in res["plans"]], [["down1", "up2"]])
        self.assertTrue(res["reachable"])

    def test_path_scope_can_make_a_goal_unreachable_with_a_reason(self) -> None:
        s = WorldState(vars={"x": 0})
        acts = [Action("up2", "x+2", effects=[E("x", "add", 2)]),
                Action("down1", "x-1", effects=[E("x", "add", -1)])]
        cons = [Constraint("cap", "x <= 1", conditions=[P("x", "lte", 1)], scope="path"),
                Constraint("floor", "x >= 0", conditions=[P("x", "gte", 0)], scope="path")]
        res = plan(s, Goal("g", "x == 1", [P("x", "eq", 1)]), acts, [], cons, max_depth=3)
        self.assertFalse(res["reachable"])
        self.assertIn("hard_constraint_conflict", res["failureReasonCodes"])

    def test_simulate_reports_the_first_violation_depth(self) -> None:
        s, acts, cons, _ = self._problem("path")
        sim = simulate(s, acts, [], cons, horizon=2)
        by_path = {tuple(b["actionPath"]): b for b in sim["branches"]}
        bad = by_path[("up2", "down1")]
        good = by_path[("down1", "up2")]
        self.assertTrue(bad["hardConstraintsOk"])          # final state is fine ...
        self.assertFalse(bad["pathInvariantsOk"])          # ... but the path was not.
        self.assertEqual(bad["firstInvariantViolationDepth"], 1)
        self.assertEqual(bad["steps"][0]["violatedPathInvariants"], ["cap"])
        self.assertTrue(good["pathInvariantsOk"])
        self.assertIsNone(good["firstInvariantViolationDepth"])

    def test_unknown_scope_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check(WorldState(), [Constraint("c", "c", [P("x", "eq", 1)], scope="sometimes")])


class TestPendingFacts(unittest.TestCase):
    def _problem(self):
        s = WorldState(vars={"x": 0})
        acts = [
            Action("go", "walk through the door", preconditions=[P("door_open", "eq", True)],
                   effects=[E("x", "set", 1)]),
            Action("force", "force through", effects=[E("x", "set", 1)]),
        ]
        cons = [Constraint("door", "the door must be open", conditions=[P("door_open", "eq", True)])]
        return s, acts, cons, Goal("g", "x == 1", [P("x", "eq", 1)])

    def test_reachable_plan_reports_missing_hard_facts(self) -> None:
        s, acts, cons, goal = self._problem()
        res = plan(s, goal, acts, [], cons, max_depth=2)
        self.assertTrue(res["reachable"])
        self.assertFalse(res["provenReachable"])
        self.assertEqual(res["reachabilityStatus"], "pending_facts")
        self.assertEqual(res["plans"][0]["actionPath"], ["force"])
        self.assertEqual(res["plans"][0]["pendingHardPredicates"], ["door_open eq True"])
        self.assertEqual(res["plans"][0]["hardConstraintStatus"], "unknown_pending_facts")

    def test_strict_mode_refuses_unproven_plans(self) -> None:
        s, acts, cons, goal = self._problem()
        res = plan(s, goal, acts, [], cons, max_depth=2, require_proven_hard_constraints=True)
        self.assertFalse(res["reachable"])
        self.assertEqual(res["reachabilityStatus"], "unreachable")
        self.assertEqual([p["actionPath"] for p in res["pendingPlans"]], [["force"]])
        self.assertIn("hard_constraint_pending_facts", res["failureReasonCodes"])

    def test_known_facts_give_a_proven_plan(self) -> None:
        s, acts, cons, goal = self._problem()
        s.vars["door_open"] = True
        res = plan(s, goal, acts, [], cons, max_depth=2, require_proven_hard_constraints=True)
        self.assertTrue(res["reachable"])
        self.assertTrue(res["provenReachable"])
        self.assertEqual(res["reachabilityStatus"], "proven")

    def test_strict_mode_searches_past_an_unproven_goal_state(self) -> None:
        s, acts, cons, goal = self._problem()
        acts.append(Action("open", "open the door", effects=[E("door_open", "set", True)]))
        res = plan(s, goal, acts, [], cons, max_depth=3, require_proven_hard_constraints=True)
        self.assertTrue(res["provenReachable"])
        self.assertIn(["force", "open"], [p["actionPath"] for p in res["plans"]])

    def test_a_cheap_unproven_path_does_not_hide_a_proven_one(self) -> None:
        # Both routes end in the same state; the cheap one passes a state whose path
        # invariant cannot be evaluated, the dear one never does.
        s = WorldState(vars={"x": 0, "watch": 0})
        acts = [
            Action("cheap", "cheap", effects=[E("x", "set", 1), E("watch", "set", None)], cost=1),
            Action("fix", "restore", preconditions=[P("x", "eq", 1)], effects=[E("watch", "set", 0), E("x", "set", 2)], cost=1),
            Action("dear", "dear", effects=[E("x", "set", 1)], cost=5),
        ]
        cons = [Constraint("w", "watch == 0", conditions=[P("watch", "eq", 0)], scope="path")]
        goal = Goal("g", "x == 2", [P("x", "eq", 2)])
        res = plan(s, goal, acts, [], cons, max_depth=3, require_proven_hard_constraints=True)
        self.assertTrue(res["provenReachable"])
        self.assertIn(["dear", "fix"], [p["actionPath"] for p in res["plans"]])
        self.assertIn(["cheap", "fix"], [p["actionPath"] for p in res["pendingPlans"]])


class TestEdgeCases(unittest.TestCase):
    """Start-state invariants, memoised replay, ordered effects, strict flag, budget cuts."""

    CAP = [Constraint("cap", "x <= 1", [P("x", "lte", 1)], scope="path")]

    def test_plan_rejects_a_start_that_violates_a_path_invariant(self) -> None:
        down = [Action("down1", "x-1", effects=[E("x", "add", -1)])]
        res = plan(WorldState(vars={"x": 2}), Goal("g", "x == 1", [P("x", "eq", 1)]), down, [], self.CAP, max_depth=2)
        self.assertFalse(res["reachable"])
        self.assertEqual(res["failureReasonCodes"], ["hard_constraint_conflict"])
        relaxed = plan(WorldState(vars={"x": 2}), Goal("g", "x == 1", [P("x", "eq", 1)]), down, [], self.CAP,
                       max_depth=2, require_hard_constraints=False)
        self.assertTrue(relaxed["reachable"])

    def test_simulate_checks_the_start_as_depth_zero(self) -> None:
        down = [Action("down1", "x-1", effects=[E("x", "add", -1)])]
        branch = simulate(WorldState(vars={"x": 2}), down, [], self.CAP, horizon=1)["branches"][0]
        self.assertFalse(branch["pathInvariantsOk"])
        self.assertEqual(branch["firstInvariantViolationDepth"], 0)
        door = [Constraint("door", "door open", [P("door_open", "eq", True)], scope="path")]
        opener = [Action("open", "open", effects=[E("door_open", "set", True)])]
        branch = simulate(WorldState(vars={"x": 0}), opener, [], door, horizon=1)["branches"][0]
        self.assertTrue(branch["pathInvariantsOk"])
        self.assertFalse(branch["pathInvariantsProvenOk"])
        self.assertEqual(branch["pathInvariantUnknownPredicates"], ["door_open eq True"])

    def test_memoised_simulate_keeps_the_branch_that_honours_invariants(self) -> None:
        acts = [
            Action("a_up2", "", effects=[E("x", "add", 2)], cost=1, repeatable=True),
            Action("b_down1", "", preconditions=[P("x", "eq", 2)], effects=[E("x", "add", -1)], cost=1, repeatable=True),
            Action("c_up1", "", preconditions=[P("x", "eq", 0)], effects=[E("x", "add", 1)], cost=2, repeatable=True),
            Action("d_wait", "", preconditions=[P("x", "eq", 1)], effects=[], cost=2, repeatable=True),
        ]
        sim = simulate(WorldState(vars={"x": 0}), acts, [], self.CAP, horizon=2, memoize_states=True)
        at_one = {tuple(b["actionPath"]): b["pathInvariantsOk"] for b in sim["branches"]
                  if b["finalState"].vars["x"] == 1}
        self.assertEqual(at_one.get(("c_up1", "d_wait")), True)

    def test_ordered_effects_of_one_rule_are_not_a_conflict(self) -> None:
        st = WorldState(entities={"a": Entity("a", "n"), "b": Entity("b", "n", attrs={"v": 5})},
                        relations={"r1": Relation("r1", "a", "b", "k"), "r2": Relation("r2", "a", "b", "k")})
        reset_add = PropagationRule("R1", "reset then add", "k",
                                    effects=[E("entity.{dst}.v", "set", 0), E("entity.{dst}.v", "add", 1)])
        single = WorldState(entities=st.entities, relations={"r1": st.relations["r1"]})
        out = propagate(single, [reset_add])
        self.assertEqual(out["writeConflicts"], [])
        self.assertEqual(out["finalState"].entities["b"].attrs["v"], 1.0)
        # Two firings with the same write sequence agree, so they do not conflict either.
        self.assertEqual(propagate(st, [reset_add])["writeConflicts"], [])

    def test_budget_cut_is_not_reported_as_unreachable(self) -> None:
        # A 6x6 walk needs 10 steps; a tiny state budget stops the search before any goal.
        n = 6
        acts = [
            Action("right", "", preconditions=[P("x", "lt", n - 1)], effects=[E("x", "add", 1)], repeatable=True),
            Action("left", "", preconditions=[P("x", "gt", 0)], effects=[E("x", "add", -1)], repeatable=True),
            Action("up", "", preconditions=[P("y", "lt", n - 1)], effects=[E("y", "add", 1)], repeatable=True),
            Action("down", "", preconditions=[P("y", "gt", 0)], effects=[E("y", "add", -1)], repeatable=True),
        ]
        goal = Goal("corner", "", [P("x", "eq", n - 1), P("y", "eq", n - 1)])
        cut = plan(WorldState(vars={"x": 0, "y": 0}), goal, acts, [], [], max_depth=10, max_states=20)
        self.assertFalse(cut["reachable"])
        self.assertTrue(cut["truncated"])
        self.assertEqual(cut["reachabilityStatus"], "undetermined_truncated")
        self.assertIn("state_budget_truncated", cut["failureReasonCodes"])
        full = plan(WorldState(vars={"x": 0, "y": 0}), goal, acts, [], [], max_depth=10, max_states=100000)
        self.assertEqual(full["reachabilityStatus"], "proven")
        short = plan(WorldState(vars={"x": 0, "y": 0}), goal, acts, [], [], max_depth=4, max_states=100000)
        self.assertFalse(short["truncated"])
        self.assertEqual(short["reachabilityStatus"], "unreachable")

    def test_strict_flag_needs_hard_constraints_to_be_required(self) -> None:
        cons = [Constraint("door", "door", [P("door_open", "eq", True)])]
        res = plan(WorldState(vars={"x": 1}), Goal("g", "x == 1", [P("x", "eq", 1)]), [], [], cons,
                   require_hard_constraints=False, require_proven_hard_constraints=True)
        self.assertTrue(res["reachable"])
        self.assertEqual(res["reachabilityStatus"], "pending_facts")


class TestSimulatePathFlagsAgainstReplay(unittest.TestCase):
    def test_random_small_problems(self) -> None:
        rng = random.Random(1130)
        names = ["x", "y"]
        problems = []
        for case in range(150):
            st = WorldState(vars={v: rng.randint(0, 2) for v in names if rng.random() > 0.2})
            acts = [Action(f"a{i}", f"a{i}",
                           preconditions=[P(rng.choice(names), rng.choice(["eq", "gte", "lte"]), rng.randint(0, 2))
                                          for _ in range(rng.randint(0, 1))],
                           effects=[E(rng.choice(names), rng.choice(["set", "add"]), rng.choice([-1, 1, 2]))],
                           cost=rng.choice([1, 2]), repeatable=rng.random() < 0.5)
                    for i in range(rng.randint(2, 4))]
            cons = [Constraint(f"c{j}", f"c{j}", [P(rng.choice(names), rng.choice(["lte", "gte"]), rng.randint(0, 2))],
                               scope="path") for j in range(rng.randint(1, 2))]
            sim = simulate(st, acts, [], cons, horizon=2, max_branches=10 ** 6)
            memo = simulate(st, acts, [], cons, horizon=2, max_branches=10 ** 6, memoize_states=True)
            by_id = {a.id: a for a in acts}
            seen_keys = set()
            for b in sim["branches"]:
                cur = st.clone()
                states = [cur]
                for aid in b["actionPath"]:
                    cur = cur.clone()
                    cur.clock.advance(1)
                    if aid is not None:
                        for e in by_id[aid].effects:
                            e.apply(cur)
                    states.append(cur)
                first_bad, unknown = None, set()
                for depth, s in enumerate(states):
                    chk = check(s, cons)
                    if first_bad is None and chk["violated"]:
                        first_bad = depth
                    unknown |= {p for u in chk["unknown"] for p in u["unknownPredicates"]}
                expected = (first_bad, sorted(unknown))
                got = (b["firstInvariantViolationDepth"], b["pathInvariantUnknownPredicates"])
                if got != expected:
                    problems.append((case, b["actionPath"], got, expected))
                used = frozenset(a for a in b["actionPath"] if a is not None and not by_id[a].repeatable)
                seen_keys.add((b["finalState"].canonical_signature(), used, b["pathInvariantsOk"],
                               tuple(b["pathInvariantUnknownPredicates"])))
            memo_keys = set()
            for b in memo["branches"]:
                used = frozenset(a for a in b["actionPath"] if a is not None and not by_id[a].repeatable)
                memo_keys.add((b["finalState"].canonical_signature(), used, b["pathInvariantsOk"],
                               tuple(b["pathInvariantUnknownPredicates"])))
            if memo_keys != seen_keys:
                problems.append((case, "memo keeps a different set of (state, invariant status)"))
        self.assertEqual(problems, [])


def _brute_force_plans(state, goal, actions, constraints, depth, strict):
    """Independent reference search over every action sequence (no memoisation).

    Semantics mirrored from the documented contract:
      - preconditions must evaluate to true; non-repeatable actions run once per path;
      - a state violating a hard `scope="path"` invariant ends the path, including the
        initial state (then nothing is reachable);
      - a goal state whose hard constraints are not violated is a plan; its pending facts are
        the path-invariant unknowns along the path plus the hard unknowns at the goal state;
      - default mode stops at every accepted goal state; strict mode keeps unproven goal
        states as pending plans and continues past them.
    """
    path_ids = {c.id for c in constraints if c.scope == "path" and c.severity == "hard"}

    def status(st):
        chk = check(st, constraints)
        inv_bad = any(v["constraintId"] in path_ids for v in chk["violated"])
        inv_unknown = {p for u in chk["unknown"] if u["constraintId"] in path_ids for p in u["unknownPredicates"]}
        return chk, inv_bad, inv_unknown

    found, pending = [], []
    chk0, bad0, unk0 = status(state)
    if bad0:
        return [], []
    if goal.is_satisfied(state) and chk0["hardConstraintsOk"]:
        if not (strict and chk0["unknownHardPredicates"]):
            return [((), not chk0["unknownHardPredicates"])], []
        pending.append(())

    def rec(st, used, path, path_pending):
        if len(path) >= depth:
            return
        for a in sorted(actions, key=lambda x: x.id):
            if (not a.repeatable) and a.id in used:
                continue
            if any(p.evaluate(st) != "true" for p in a.preconditions):
                continue
            nxt = st.clone()
            nxt.clock.advance(1)
            for e in a.effects:
                e.apply(nxt)
            chk, inv_bad, inv_unknown = status(nxt)
            if inv_bad:
                continue
            new_pending = path_pending | inv_unknown
            new_path = path + [a.id]
            new_used = used | ({a.id} if not a.repeatable else set())
            if goal.is_satisfied(nxt) and chk["hardConstraintsOk"]:
                plan_pending = new_pending | set(chk["unknownHardPredicates"])
                if strict and plan_pending:
                    pending.append(tuple(new_path))
                else:
                    found.append((tuple(new_path), not plan_pending))
                    continue
            rec(nxt, new_used, new_path, new_pending)

    rec(state, set(), [], set(unk0))
    return found, pending


class TestPlanAgainstBruteForce(unittest.TestCase):
    def test_random_small_problems(self) -> None:
        rng = random.Random(20261130)
        names = ["x", "y", "z"]
        mismatches = []
        for case in range(250):
            st = WorldState(vars={v: rng.randint(0, 2) for v in names if rng.random() > 0.15})
            acts = []
            for i in range(rng.randint(3, 5)):
                pre = [P(rng.choice(names), rng.choice(["eq", "gte", "lte"]), rng.randint(0, 2))
                       for _ in range(rng.randint(0, 2))]
                eff = [E(rng.choice(names), rng.choice(["set", "add"]), rng.choice([-1, 1, 2]))
                       for _ in range(rng.randint(1, 2))]
                acts.append(Action(f"a{i}", f"a{i}", preconditions=pre, effects=eff,
                                   cost=rng.choice([1, 2, 3]), repeatable=rng.random() < 0.3))
            cons = []
            for j in range(rng.randint(0, 2)):
                cons.append(Constraint(
                    f"c{j}", f"c{j}",
                    conditions=[P(rng.choice(names), rng.choice(["lte", "gte"]), rng.randint(-1, 3))],
                    scope=rng.choice(["final", "path"]),
                ))
            goal = Goal("g", "g", [P(rng.choice(names), "eq", rng.randint(0, 4))])
            depth = rng.randint(1, 3)
            for strict in (False, True):
                ref_found, ref_pending = _brute_force_plans(st, goal, acts, cons, depth, strict)
                for memo in (True, False):
                    res = plan(st, goal, acts, [], cons, max_depth=depth, memoize=memo,
                               max_states=10 ** 6, require_proven_hard_constraints=strict)
                    ref_reachable = bool(ref_found)
                    ref_proven = any(ok for _, ok in ref_found)
                    got = (res["reachable"], res["provenReachable"])
                    if got != (ref_reachable, ref_proven):
                        mismatches.append((case, strict, memo, got, (ref_reachable, ref_proven)))
                        continue
                    if ref_found and not res["alreadySatisfied"]:
                        ref_len = min(len(p) for p, _ in ref_found)
                        got_len = min(len(p["actionPath"]) for p in res["plans"])
                        if ref_len != got_len:
                            mismatches.append((case, strict, memo, "shortest", got_len, ref_len))
        self.assertEqual(mismatches, [])


if __name__ == "__main__":
    unittest.main()
