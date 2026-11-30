"""Every fast entry point against the slow reference in reference_semantics.py, on random small
worlds with settling and reacting rules, assigning and accumulating effects, booleans and
numbers, a variable spelled like a relation attribute, sources that may be missing, several
actors, idle steps, and final and path constraints. A disagreement names the case number."""
from __future__ import annotations

import random
import unittest

import reference_semantics as ref
from abacist.concurrent import plan_concurrent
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
    counterfactual,
    plan,
    propagate,
    settle_initial,
)

VARS = ["x", "y", "z"]
ALIAS = "var.rel.ab.mark"            # a variable whose name looks like a relation attribute


def random_rules(rng: random.Random, n: int, missing: float = 0.15) -> list[PropagationRule]:
    rules = []
    for i in range(n):
        settle = rng.random() < 0.5
        ops = ["set", "set_ref", "max_ref"] if settle else ["set", "set_ref", "max_ref", "add", "add_ref"]
        effs = []
        for _ in range(rng.randint(1, 2)):
            op = rng.choice(ops)
            target = rng.choice(VARS + ["entity.{dst}.flag", "rel.{rel}.mark", ALIAS])
            source = rng.choice(VARS + ["entity.{src}.flag"] * (rng.random() < missing))
            value = (source if source.startswith("entity.") else f"var.{source}") if op.endswith("_ref") \
                else rng.choice([0, 1, 2, True, 0.00005, 0.00019, 0.00028])
            if target in ("entity.{dst}.flag", "rel.{rel}.mark", ALIAS) and op not in ("set", "set_ref"):
                op, value = "set", rng.choice([0, 1, True, False])
            effs.append(E(target, op, value))
        conds = [P(rng.choice(VARS), rng.choice(["gte", "lte", "eq"]), rng.randint(0, 2))
                 for _ in range(rng.randint(0, 1))]
        rules.append(PropagationRule(f"r{i}{rng.choice('az')}", f"r{i}", "feeds", relation_conditions=conds,
                                     effects=effs, settle=settle))
    return rules


def random_world(rng: random.Random, two_relations: bool | None = None) -> WorldState:
    rels = {"ab": Relation("ab", "a", "b", "feeds")}
    if two_relations if two_relations is not None else rng.random() < 0.5:
        rels["cb"] = Relation("cb", "c", "b", "feeds")
    vars_ = {v: rng.randint(0, 2) for v in VARS}
    vars_["rel.ab.mark"] = rng.choice([0, 1])
    return WorldState(entities={k: Entity(k, "n") for k in "abc"}, relations=rels, vars=vars_)


def random_case(rng: random.Random, max_rules: int = 6, missing: float = 0.15):
    """A world and rules with at most six firings per hop, so the reference can try every order."""
    if rng.random() < 0.5:
        return random_world(rng, two_relations=False), random_rules(rng, rng.randint(1, max_rules), missing)
    return random_world(rng, two_relations=True), random_rules(rng, rng.randint(1, min(3, max_rules)), missing)


def random_actions(rng: random.Random) -> list[Action]:
    acts = []
    for i in range(rng.randint(2, 3)):
        pre = [P(rng.choice(VARS), rng.choice(["eq", "gte", "lte"]), rng.randint(0, 2))
               for _ in range(rng.randint(0, 1))]
        eff = [E(rng.choice(VARS), rng.choice(["set", "add"]), rng.choice([-1, 1, 2]))]
        acts.append(Action(f"a{i}", f"a{i}", rng.choice(["p", "q"]), preconditions=pre, effects=eff,
                           repeatable=rng.random() < 0.4))
    return acts


def random_constraints(rng: random.Random) -> list[Constraint]:
    return [Constraint(f"c{j}", f"c{j}", [P(rng.choice(VARS + ["w"] * (rng.random() < 0.2)),
                                            rng.choice(["lte", "gte"]), rng.randint(0, 3))],
                       scope=rng.choice(["final", "path"]))
            for j in range(rng.randint(0, 2))]


def fields(write_conflicts: list[dict]) -> list[set]:
    by_hop: dict[int, set] = {}
    for c in write_conflicts:
        by_hop.setdefault(c["hop"], set()).add(ref.location(c["ref"], write=True))
    return [by_hop[h] for h in sorted(by_hop)]


def outcome(fn, *args, **kw):
    try:
        return fn(*args, **kw), None
    except Exception as exc:  # noqa: BLE001
        return None, type(exc).__name__


class TestAgainstReference(unittest.TestCase):
    def test_propagation_and_conflicts(self):
        rng = random.Random(1201)
        bad, conflicted, failing = [], 0, 0
        for case in range(1500):
            w, rules = random_case(rng)
            got, got_err = outcome(propagate, w, rules)
            want, want_err = outcome(ref.propagate, w, rules)
            if (got_err is None) != (want_err is None):
                bad.append((case, "raises", got_err, want_err))
                continue
            if got_err:
                failing += 1
                continue
            want_state, want_conf = want
            if got["finalState"].canonical_signature() != want_state.canonical_signature():
                bad.append((case, "state"))
            if fields(got["writeConflicts"]) != [c for c in want_conf if c]:
                bad.append((case, "conflicts", fields(got["writeConflicts"]), want_conf))
            if any(not c["orderVerified"] for c in got["writeConflicts"]):
                bad.append((case, "unverified in a small hop"))
            conflicted += any(want_conf)
            s = settle_initial(w, rules)
            want_s, want_sc = ref.settle(w, rules)
            if s["finalState"].canonical_signature() != want_s.canonical_signature():
                bad.append((case, "settle state"))
            if {ref.location(c["ref"], write=True) for c in s["writeConflicts"]} != want_sc:
                bad.append((case, "settle conflicts", s["writeConflicts"], want_sc))
        self.assertEqual(bad, [])
        self.assertGreater(conflicted, 150)
        self.assertGreater(failing, 5)

    def test_planners_reach_what_the_reference_reaches(self):
        rng = random.Random(1202)
        bad, stepped = [], 0
        for case in range(600):
            w, rules = random_case(rng, max_rules=2, missing=0.03)
            rules = rules if rng.random() < 0.7 else []      # some worlds with actions only
            acts, cons = random_actions(rng), random_constraints(rng)
            targets = rng.sample(VARS, 2 if rng.random() < 0.4 else 1)   # two fields: two actors may help
            goal = Goal("g", "g", [P(t, "eq", rng.choice([v for v in range(4) if v != w.vars[t]])) for t in targets])
            depth = rng.randint(1, 3)
            idle = rng.choice(["never", "when_stuck", "always"])
            want, err1 = outcome(ref.reachable, w, goal, acts, rules, cons, depth, idle=idle)
            got, err2 = outcome(plan, w, goal, acts, rules, cons, max_depth=depth, max_states=10 ** 6, idle=idle)
            want_ticks, err3 = outcome(ref.reachable_concurrent, w, goal, acts, rules, cons, depth)
            cp, err4 = outcome(plan_concurrent, w, goal, acts, rules, cons, max_ticks=depth)
            if err1 or err2 or err3 or err4:
                continue                     # some step's rules cannot be applied in the order used
            want_len = want[0]
            got_len = min((len(p["actionPath"]) for p in got["plans"]), default=None)
            if got_len != want_len:
                bad.append((case, "plan earliest", idle, got_len, want_len))
            for p in got["plans"]:
                if not ref.path_is_acceptable(w, p["actionPath"], acts, rules, cons):
                    bad.append((case, "plan path not acceptable", p["actionPath"]))
            if cp["minTicks"] != want_ticks:
                bad.append((case, "plan_concurrent earliest", cp["minTicks"], want_ticks))
            stepped += bool(want_len)
        self.assertEqual(bad, [])
        self.assertGreater(stepped, 40)

    def test_several_actors_in_one_tick(self):
        """Each actor owns the actions on one field; goals need two fields."""
        rng = random.Random(1206)
        bad, faster = [], 0
        for case in range(300):
            w, rules = random_case(rng, max_rules=1, missing=0.0)
            rules = rules if rng.random() < 0.5 else []
            acts = []
            for k, v in enumerate(VARS):
                for j in range(rng.randint(1, 2)):
                    pre = [P(rng.choice(VARS), rng.choice(["eq", "gte", "lte"]), rng.randint(0, 2))
                           for _ in range(rng.random() < 0.3)]
                    acts.append(Action(f"{v}{j}", f"{v}{j}", f"actor_{v}", preconditions=pre,
                                       effects=[E(v, rng.choice(["set", "add"]), rng.choice([1, 2]))],
                                       repeatable=rng.random() < 0.5))
            cons = random_constraints(rng)
            targets = rng.sample(VARS, 2)
            goal = Goal("g", "g", [P(t, "eq", rng.choice([v for v in range(4) if v != w.vars[t]])) for t in targets])
            depth = rng.randint(1, 2)
            want, e1 = outcome(ref.reachable_concurrent, w, goal, acts, rules, cons, depth)
            got, e2 = outcome(plan_concurrent, w, goal, acts, rules, cons, max_ticks=depth)
            seq, e3 = outcome(ref.reachable, w, goal, acts, rules, cons, depth)
            if e1 or e2 or e3:
                continue
            if got["minTicks"] != want:
                bad.append((case, got["minTicks"], want))
            faster += want is not None and (seq[0] is None or want < seq[0])
        self.assertEqual(bad, [])
        self.assertGreater(faster, 12)

    def test_non_repeatable_actions_are_used_once(self):
        w = WorldState(vars={"n": 0})
        once = Action("inc", "inc", "op", effects=[E("n", "add", 1)])
        self.assertFalse(ref.path_is_acceptable(w, ["inc", "inc"], [once], [], []))
        self.assertIsNone(ref.reachable(w, Goal("g", "g", [P("n", "eq", 2)]), [once], [], [], 2)[0])
        self.assertIsNone(plan(w, Goal("g", "g", [P("n", "eq", 2)]), [once], [], [], max_depth=2)["plans"] or None)

    def test_counterfactual_flips_as_the_reference(self):
        rng = random.Random(1203)
        bad, decided, undecided = [], 0, 0
        for case in range(300):
            w, rules = random_case(rng, max_rules=3, missing=0.03)
            acts, cons = random_actions(rng), random_constraints(rng)
            goal = Goal("g", "g", [P(rng.choice(VARS), "eq", rng.randint(0, 3))])
            intervention = E(rng.choice(VARS), "set", rng.randint(0, 2))
            alt = w.clone()
            intervention.apply(alt)
            depth, with_idle = rng.randint(1, 2), rng.random() < 0.5
            idle = "always" if with_idle else "when_stuck"
            base_ref, err1 = outcome(ref.reachable, w, goal, acts, rules, cons, depth, idle=idle)
            alt_ref, err2 = outcome(ref.reachable, alt, goal, acts, rules, cons, depth, idle=idle)
            cf, err3 = outcome(counterfactual, w, intervention, acts, rules, cons, goal=goal, horizon=depth,
                               include_idle_branch=with_idle)
            if err1 or err2 or err3:
                continue
            flips = cf["goalDelta"]["flipsReachability"]
            if flips is None:
                # only when the rule order mattered somewhere the engine looked (the reference
                # looks at every step within the depth)
                undecided += 1
                if not (base_ref[2] or alt_ref[2]):
                    bad.append((case, "undetermined without rule-order dependence"))
                continue
            decided += 1
            want = (base_ref[0] is not None) != (alt_ref[0] is not None)
            if flips != want:
                bad.append((case, flips, want))
            if want and not cf["changedOutcome"]:
                bad.append((case, "flip not reported as a changed outcome"))
        self.assertEqual(bad, [])
        self.assertGreater(decided, 150)
        self.assertGreater(undecided, 5)

    def test_the_answers_agree_with_the_reference(self):
        from abacist.queries import check_now, reachable
        from abacist.world import Built
        rng = random.Random(1205)
        bad, yes, flagged = [], 0, 0
        for case in range(700):
            w, rules = random_case(rng, max_rules=3, missing=0.03)
            acts, cons = random_actions(rng), random_constraints(rng)
            target = rng.choice(VARS)
            goal = Goal("g", "g", [P(target, "eq", rng.choice([v for v in range(4) if v != w.vars[target]]))])
            depth = rng.randint(1, 3)
            built = Built(w, acts, rules, cons, {}, {}, [])
            r, e1 = outcome(reachable, built, goal, max_depth=depth, max_states=10 ** 6)
            want, e2 = outcome(ref.reachable, w, goal, acts, rules, cons, depth)
            if e1 or e2:
                continue
            if (r["answer"] in ("yes", "yes_if_facts")) != (want[0] is not None):
                bad.append((case, "answer", r["answer"], want[0]))
            if r.get("plan"):
                yes += 1
                path = [s["action"] for s in r["plan"]["steps"]]
                states, conflict_depths = ref.replay(w, path, acts, rules)
                if {c["step"] for c in r.get("planWriteConflicts", [])} != {k for k in conflict_depths if k > 0}:
                    bad.append((case, "planWriteConflicts", r.get("planWriteConflicts"), conflict_depths))
                flagged += bool(r.get("planWriteConflicts"))
            settled, conflicts = ref.settle(w, rules)
            now = check_now(built)
            if {ref.location(c["ref"], write=True) for c in now.get("startWriteConflicts", [])} != conflicts:
                bad.append((case, "startWriteConflicts", now.get("startWriteConflicts"), conflicts))
            if {ref.location(o["ref"], write=True) for o in now.get("startOverwrites", [])} != _overwritten(w, settled):
                bad.append((case, "startOverwrites", now.get("startOverwrites")))
        self.assertEqual(bad, [])
        self.assertGreater(yes, 40)
        self.assertGreater(flagged, 3)


def _overwritten(before: WorldState, after: WorldState) -> set:
    """Fields that had a value before step 0 and a different one after it."""
    out = set()
    for k, v in before.vars.items():
        if not ref.same_field((True, v), ref.read(after, ("var", k))):
            out.add(("var", k))
    for eid, e in before.entities.items():
        out |= {("entity", eid, a) for a, v in e.attrs.items()
                if not ref.same_field((True, v), ref.read(after, ("entity", eid, a)))}
    for rid, r in before.relations.items():
        for a in list(r.attrs) + ["active", "weight"]:
            if not ref.same_field(ref.read(before, ("rel", rid, a)), ref.read(after, ("rel", rid, a))):
                out.add(("rel", rid, a))
    return out


class TestReportedCases(unittest.TestCase):
    """Counterexamples found in review, kept as fixed cases."""

    def _rule(self, i, dest, value, op):
        return PropagationRule(f"r{i:02d}", f"r{i:02d}", "feeds", source_conditions=[P("clock.tick", "eq", 0)],
                               effects=[E(dest, op, value)], settle=True)

    def test_six_linked_assignments_are_a_conflict_in_every_numbering(self):
        # z=y, z=x, x=y, z=1, y=1, y=z: the order used and every single swap and the reverse all
        # give x=y=z=1, but 1,2,3,5,6,4 gives y=0.
        assignments = (("z", "y"), ("z", "x"), ("x", "y"), ("z", 1), ("y", 1), ("y", "z"))
        w = WorldState(entities={"a": Entity("a", "n"), "b": Entity("b", "n")},
                       relations={"ab": Relation("ab", "a", "b", "feeds")}, vars={"x": 0, "y": 1, "z": 1})
        for order in ((0, 1, 2, 3, 4, 5), (0, 1, 2, 4, 5, 3)):
            rules = [self._rule(j, d, f"var.{v}" if isinstance(v, str) else v, "set_ref" if isinstance(v, str) else "set")
                     for j, (d, v) in enumerate(assignments[i] for i in order)]
            got = settle_initial(w, rules)
            self.assertEqual({c["ref"] for c in got["writeConflicts"]}, {"x", "y", "z"})
            self.assertEqual({c["ref"] for c in got["writeConflicts"]}, {f[1] for f in ref.settle(w, rules)[1]})

    def test_three_writers_and_three_maxima_are_a_conflict(self):
        # x=y=z=out=0; three rules set x, y, z to 1, three fold them into out with max_ref.
        # Set x, set y, read y, read x, read z, set z gives out=1; reading first gives out=0.
        w = WorldState(entities={"a": Entity("a", "n"), "b": Entity("b", "n")},
                       relations={"ab": Relation("ab", "a", "b", "feeds")}, vars={"x": 0, "y": 0, "z": 0, "out": 0})
        for order in (("sx", "sy", "my", "mx", "mz", "sz"), ("mx", "my", "mz", "sx", "sy", "sz")):
            effect = {"sx": E("x", "set", 1), "sy": E("y", "set", 1), "sz": E("z", "set", 1),
                      "mx": E("out", "max_ref", "var.x"), "my": E("out", "max_ref", "var.y"),
                      "mz": E("out", "max_ref", "var.z")}
            rules = [PropagationRule(f"r{j}", f"r{j}", "feeds", source_conditions=[P("clock.tick", "eq", 0)],
                                     effects=[effect[k]], settle=True) for j, k in enumerate(order)]
            got = settle_initial(w, rules)
            self.assertIn("out", {c["ref"] for c in got["writeConflicts"]})
            self.assertEqual({c["ref"] for c in got["writeConflicts"]}, {f[1] for f in ref.settle(w, rules)[1]})

    def test_a_variable_named_like_a_relation_attribute_is_its_own_field(self):
        w = WorldState(entities={"a": Entity("a", "n"), "b": Entity("b", "n")},
                       relations={"ab": Relation("ab", "a", "b", "feeds")}, vars={"rel.ab.permit": False})
        for last in (False, True):
            rules = [self._rule(1, "var.rel.ab.permit", not last, "set"), self._rule(2, "var.rel.ab.permit", last, "set")]
            got = settle_initial(w, rules)
            self.assertEqual([c["ref"] for c in got["writeConflicts"]], ["var.rel.ab.permit"])
            self.assertNotIn("permit", got["finalState"].relations["ab"].attrs)
            self.assertEqual(ref.settle(w, rules)[1], {("var", "rel.ab.permit")})

    def test_true_and_one_are_different_values(self):
        w = WorldState(entities={"a": Entity("a", "n"), "b": Entity("b", "n")},
                       relations={"ab": Relation("ab", "a", "b", "feeds")}, vars={"out": 0})
        rules = [self._rule(1, "out", True, "set"), self._rule(2, "out", 1, "set")]
        self.assertEqual([c["ref"] for c in settle_initial(w, rules)["writeConflicts"]], ["out"])
        rules = [self._rule(1, "out", 2, "set"), self._rule(2, "out", 2.0, "set")]
        self.assertEqual(settle_initial(w, rules)["writeConflicts"], [])

    def test_an_unfinished_check_is_reported_not_assumed_safe(self):
        hub = {f"s{i:02d}": Relation(f"s{i:02d}", f"n{i:02d}", "hub", "feeds") for i in range(16)}
        w = WorldState(entities={k: Entity(k, "n") for k in [f"n{i:02d}" for i in range(16)] + ["hub"]},
                       relations=hub, vars={"total": 0})
        # sixteen firings that add and then copy the running total: too many orders to check
        rule = PropagationRule("acc", "acc", "feeds", effects=[E("total", "add", 0.1), E("log", "set_ref", "var.total")])
        got = propagate(w, [rule])
        rows = {c["ref"]: c for c in got["writeConflicts"]}
        self.assertEqual(set(rows), {"total", "log"})
        self.assertFalse(any(c["orderVerified"] for c in rows.values()))
        # sixteen plain additions of 4-decimal amounts commute exactly: nothing to report
        plain = PropagationRule("acc", "acc", "feeds", effects=[E("total", "add", 0.1)])
        self.assertEqual(propagate(w, [plain])["writeConflicts"], [])

    def test_additions_that_round_differently_by_order_are_a_conflict(self):
        w = WorldState(entities={"a": Entity("a", "n"), "b": Entity("b", "n")},
                       relations={"ab": Relation("ab", "a", "b", "feeds")}, vars={"v": 0})
        amounts = (0.00005, 0.00019, 0.00028)       # 0.0005 or 0.0006 depending on the order
        rules = [PropagationRule(f"r{i}", f"r{i}", "feeds", effects=[E("v", "add", a)]) for i, a in enumerate(amounts)]
        got = {c["ref"] for c in propagate(w, rules)["writeConflicts"]}
        self.assertEqual(got, {"v"})
        self.assertEqual(got, {f[1] for hop in ref.propagate(w, rules)[1] for f in hop})

    def test_counterfactual_counts_waiting(self):
        react = PropagationRule("open", "open", "feeds", source_conditions=[P("clock.tick", "eq", 1),
                                                                            P("enabled", "eq", True)],
                                effects=[E("done", "set", True)])
        w = WorldState(entities={"a": Entity("a", "n"), "b": Entity("b", "n")},
                       relations={"ab": Relation("ab", "a", "b", "feeds")}, vars={"done": False, "enabled": True})
        stalled = Action("stalled", "stalled", "op", [P("available", "eq", True)], [])
        cf = counterfactual(w, E("enabled", "set", False), [stalled], [react], [],
                            goal=Goal("done", "done", [P("done", "eq", True)]), horizon=1, include_idle_branch=True)
        self.assertTrue(cf["goalDelta"]["flipsReachability"])
        self.assertEqual(cf["goalDelta"]["baselineReachableGoalPaths"], [[None]])


if __name__ == "__main__":
    unittest.main()
