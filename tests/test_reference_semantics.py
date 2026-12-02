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
            want_ticks, err3 = outcome(ref.concurrent_witness_times, w, goal, acts, rules, cons, depth)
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
            got_ticks = (cp["minTicks"], cp["minProvenTicks"])
            if got_ticks != want_ticks:
                bad.append((case, "plan_concurrent earliest witnesses", got_ticks, want_ticks))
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
            for strict in (True, False):
                want, e1 = outcome(ref.concurrent_witness_times, w, goal, acts, rules, cons, depth,
                                   require_hard_constraints=strict)
                got, e2 = outcome(plan_concurrent, w, goal, acts, rules, cons, max_ticks=depth,
                                  require_hard_constraints=strict)
                if e1 or e2:
                    continue
                got_ticks = (got["minTicks"], got["minProvenTicks"])
                if got_ticks != want:
                    bad.append((case, strict, got_ticks, want))
                if strict and want[0] is not None:
                    seq, error = outcome(ref.reachable, w, goal, acts, rules, cons, depth)
                    faster += not error and (seq[0] is None or want[0] < seq[0])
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

    def test_one_route_gets_one_verdict_in_every_entry_point(self):
        """Plans of the planner and of the concurrent planner, strict and not, against the verdict
        of the same route in the reference; statuses against what the reference finds."""
        rng = random.Random(1207)
        bad, kinds = [], {}
        for case in range(400):
            w, rules = random_case(rng, max_rules=2, missing=0.0)
            if rng.random() < 0.4 and len(w.relations) == 1:   # two reacting rules disagreeing on a side field
                rules = rules + [PropagationRule(f"q{k}", f"q{k}", "feeds", effects=[E("noise", "set", k)])
                                 for k in (1, 2)]
            acts, cons = random_actions(rng), random_constraints(rng)
            target = rng.choice(VARS)
            goal = Goal("g", "g", [P(target, "eq", rng.choice([v for v in range(4) if v != w.vars[target]]))])
            depth = rng.randint(1, 2)
            for strict in (False, True):
                got = plan(w, goal, acts, rules, cons, max_depth=depth, max_states=10 ** 6,
                           require_proven_hard_constraints=strict)
                for p in got["plans"] + got["pendingPlans"]:
                    want = ref.run_verdict(w, p["actionPath"], acts, rules, cons)
                    mine = "proven" if p["hardConstraintsProvenOk"] else "pending"
                    if mine != want:
                        bad.append((case, strict, "plan verdict", p["actionPath"], mine, want))
                    if strict and p in got["plans"] and mine != "proven":
                        bad.append((case, "strict plan not proven", p["actionPath"]))
                status = got["reachabilityStatus"]
                kinds[status] = kinds.get(status, 0) + 1
                first, _, _ = ref.reachable(w, goal, acts, rules, cons, depth)
                conflicted = ref.any_conflict_within(w, acts, rules, cons, depth)
                if status == "unreachable" and got["pendingPlans"]:
                    pass                             # strict: routes exist but none is proven
                elif status == "unreachable" and (first is not None or conflicted):
                    bad.append((case, strict, "unreachable", first, conflicted))
                if status == "undetermined_rule_order" and not conflicted:
                    bad.append((case, strict, "undetermined without a conflict"))
                if status == "proven" and not any(p["hardConstraintsProvenOk"] for p in got["plans"]):
                    bad.append((case, strict, "proven without a proven plan"))
            cp = plan_concurrent(w, goal, acts, rules, cons, max_ticks=depth)
            for p in cp["plans"]:
                want = ref.run_verdict_joint(w, p["jointPath"], acts, rules, cons)
                mine = "proven" if p["hardConstraintsProvenOk"] else "pending"
                if mine != want:
                    bad.append((case, "joint plan verdict", p["jointPath"], mine, want))
            if cp["reachabilityStatus"] == "unreachable" and ref.any_conflict_within(w, acts, rules, cons, depth):
                pass   # joint steps explore other states than single steps; checked by the verdicts above
        self.assertEqual(bad, [])
        self.assertTrue(all(kinds.get(k, 0) > 5 for k in ("proven", "pending_rule_order", "unreachable",
                                                            "undetermined_rule_order")), kinds)

    def test_the_answers_agree_with_the_reference(self):
        """Answer, the plan shown, its conflicts and dependsOnRuleOrder, start findings, and the
        rule-order flag of without-actor and simulate answers."""
        from abacist.queries import check_now, reachable, simulate_summary, without_actor
        from abacist.world import Built
        rng = random.Random(1205)
        bad, yes, flagged, order_dependent = [], 0, 0, 0
        for case in range(450):
            w, rules = random_case(rng, max_rules=3, missing=0.0)
            acts, cons = random_actions(rng), random_constraints(rng)
            target = rng.choice(VARS)
            goal = Goal("g", "g", [P(target, "eq", rng.choice([v for v in range(4) if v != w.vars[target]]))])
            depth = rng.randint(1, 3)
            built = Built(w, acts, rules, cons, {"g": goal}, {}, [])
            r = reachable(built, goal, max_depth=depth, max_states=10 ** 6)
            first, first_proven = ref.serial_witness_times(w, goal, acts, rules, cons, depth)
            got_times = tuple((r["earliest"][tier] or {}).get("ticks") for tier in ("reachable", "proven"))
            if got_times != (first, first_proven):
                bad.append((case, "earliest route summaries", got_times, (first, first_proven)))
            if (r["answer"] in ("yes", "yes_if_facts")) != (first is not None):
                bad.append((case, "answer", r["answer"], first))
            settled, start_conflicts = ref.settle(w, rules)
            if r.get("plan"):
                yes += 1
                path = [s["action"] for s in r["plan"]["steps"]]
                states, conflict_depths = ref.replay(w, path, acts, rules)
                if {c["step"] for c in r.get("planWriteConflicts", [])} != {k for k in conflict_depths if k > 0}:
                    bad.append((case, "planWriteConflicts", r.get("planWriteConflicts"), conflict_depths))
                if r["dependsOnRuleOrder"] != bool(conflict_depths):
                    bad.append((case, "dependsOnRuleOrder of the plan shown", r["dependsOnRuleOrder"], conflict_depths))
                if (r["answer"] == "yes") != (not r["plan"]["pendingHardFacts"]):
                    bad.append((case, "answer and plan shown disagree", r["answer"], r["plan"]["pendingHardFacts"]))
                flagged += bool(r.get("planWriteConflicts"))
            else:
                want_flag = ref.any_conflict_within(w, acts, rules, cons, depth)
                if r["dependsOnRuleOrder"] != want_flag:
                    bad.append((case, "dependsOnRuleOrder without a plan", r["dependsOnRuleOrder"], want_flag))
            order_dependent += r["dependsOnRuleOrder"]
            actor = rng.choice(sorted({a.actor for a in acts}))
            wo = without_actor(built, goal, actor, max_depth=depth, max_states=10 ** 6)
            if wo["dependsOnRuleOrder"] != (wo["withActor"]["dependsOnRuleOrder"] or wo["withoutActor"]["dependsOnRuleOrder"]):
                bad.append((case, "without_actor flag"))
            if wo["withActor"]["dependsOnRuleOrder"] != r["dependsOnRuleOrder"]:
                bad.append((case, "without_actor withActor flag"))
            horizon = rng.randint(1, 2)
            sm = simulate_summary(built, horizon=horizon, goals=["g"])
            want_sim = any(run[1] for run in ref.all_runs(w, acts, rules, horizon).values())
            if sm["dependsOnRuleOrder"] != want_sim:
                bad.append((case, "simulate dependsOnRuleOrder", sm["dependsOnRuleOrder"], want_sim))
            now = check_now(built)
            if now["dependsOnRuleOrder"] != bool(start_conflicts):
                bad.append((case, "check_now flag"))
            if {ref.location(c["ref"], write=True) for c in now.get("startWriteConflicts", [])} != start_conflicts:
                bad.append((case, "startWriteConflicts", now.get("startWriteConflicts"), start_conflicts))
            if {ref.location(o["ref"], write=True) for o in now.get("startOverwrites", [])} != _overwritten(w, settled):
                bad.append((case, "startOverwrites", now.get("startOverwrites")))
        self.assertEqual(bad, [])
        self.assertGreater(yes, 25)
        self.assertGreater(flagged, 3)
        self.assertGreater(order_dependent, 20)

    def test_action_blockers_match_exhaustive_reference_states(self):
        from abacist.queries import reachable, reachable_concurrent
        from abacist.world import Built

        w = WorldState(vars={"status": 0, "limit": 1})
        goal = Goal("done", "done", [P("done")])
        actions = [
            Action("advance", "advance", "operator", effects=[E("status", "set", 1)]),
            Action("release", "release", "operator", [P("status", "eq_ref", "limit"), P("status", "eq", 0)],
                   [E("done", "set", True)]),
        ]
        worlds = [states[-1] for n in range(2)
                  for states, _ in ref.all_runs(w, actions, [], n, idle="never").values()]
        expected = {p.describe(): {p.evaluate(s) for s in worlds} for p in actions[1].preconditions}
        for query in (reachable, reachable_concurrent):
            with self.subTest(query=query.__name__):
                built = Built(w, actions, [], [], {"done": goal}, {}, [])
                answer = query(built, goal)
                rows = answer["preconditionBlockers"]["conditions"]
                self.assertFalse(answer["search"]["truncated"])
                self.assertEqual({row["precondition"]: set(row["outcomes"]) for row in rows}, expected)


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

    def _world(self, **values):
        return WorldState(entities={"a": Entity("a", "n"), "b": Entity("b", "n")},
                          relations={"ab": Relation("ab", "a", "b", "feeds")}, vars={"done": False, **values})

    def test_a_rule_reading_its_own_earlier_write_is_not_a_conflict(self):
        rules = [PropagationRule("a", "a", "feeds", effects=[E("src", "set", 1)]),
                 PropagationRule("b", "b", "feeds", effects=[E("out", "set_ref", "var.src")]),
                 PropagationRule("c", "c", "feeds", effects=[E("src", "set", 1), E("out", "set", 1),
                                                             E("out", "max_ref", "var.out")])]
        w = WorldState(entities={"a": Entity("a", "n"), "b": Entity("b", "n")},
                       relations={"ab": Relation("ab", "a", "b", "feeds")})
        self.assertEqual(propagate(w, rules)["writeConflicts"], [])
        self.assertEqual([c for c in ref.propagate(w, rules)[1] if c], [])

    def test_a_planner_does_not_prove_a_route_through_a_conflict(self):
        ship = Action("ship", "ship", "op", effects=[E("done", "set", True)])
        goal = Goal("done", "done", [P("done", "eq", True)])
        permit = Constraint("permit", "permit", [P("permit", "eq", True)], scope="path")
        for tick in (0, 1):
            for last in (True, False):
                rules = [PropagationRule(i, i, "feeds", source_conditions=[P("clock.tick", "eq", tick)],
                                         effects=[E("permit", "set", v)], settle=(tick == 0))
                         for i, v in (("a", not last), ("z", last))]
                w = self._world(permit=True)
                strict = plan(w, goal, [ship], rules, [permit], max_depth=1, require_proven_hard_constraints=True)
                self.assertFalse(strict["provenReachable"])
                self.assertIn(strict["reachabilityStatus"], ("undetermined_rule_order", "pending_rule_order"))
                joint = plan_concurrent(w, goal, [ship], rules, [permit], max_ticks=1)
                self.assertFalse(joint["provenReachable"])
                self.assertIn(joint["reachabilityStatus"], ("undetermined_rule_order", "pending_rule_order"))
                cf = counterfactual(w, E("unrelated", "set", 1), [ship], rules, [permit], goal=goal, horizon=1,
                                    include_idle_branch=False)["goalDelta"]
                self.assertIn(cf["baselineReachability"], ("undetermined_rule_order", "pending_rule_order"))
                self.assertIsNone(cf["flipsReachability"])

    def test_simultaneous_additions_that_round_by_order_do_not_share_a_tick(self):
        w = WorldState(vars={"amount": 0})
        goal = Goal("g", "g", [P("amount", "eq", 0.0003)])
        results = []
        for first, second in (("a", "b"), ("b", "a")):
            acts = [Action("one", "one", first, effects=[E("amount", "add", 0.00005)]),
                    Action("two", "two", second, effects=[E("amount", "add", 0.00015)])]
            results.append(plan_concurrent(w, goal, acts, [], [], max_ticks=1)["reachable"])
            self.assertEqual(plan_concurrent(w, goal, acts, [], [], max_ticks=1)["minTicks"],
                             ref.reachable_concurrent(w, goal, acts, [], [], 1))
        self.assertEqual(results[0], results[1])

    def test_concurrent_additions_respect_storage_and_the_total_bound(self):
        boolean = self._world(a_done=False, b_done=False)
        boolean.relations["ab"].active = False
        for w, target, amounts in (
            (boolean, "rel.ab.active", (-1, 1)),
            (self._world(total=60_000_000), "total", (25_000_000, 25_000_000)),
            (self._world(total=8_696_507.8756), "total", (88_037_790.7771, 3_265_701.3473)),
        ):
            acts = [Action(a, a, a, effects=[E(target, "add", amount), E(f"{a}_done", "set", True)])
                    for a, amount in zip("ab", amounts)]
            g = Goal("g", "g", [P("a_done", "eq", True), P("b_done", "eq", True)])
            with self.subTest(target=target):
                self.assertIsNone(ref.reachable_concurrent(w, g, acts, [], [], 1))
                self.assertFalse(plan_concurrent(w, g, acts, [], [], max_ticks=1)["reachable"])

    def test_concurrent_plan_keeps_conflict_details_at_each_step(self):
        w = self._world()
        rules = [self._rule(i, "start", i, "set") for i in (1, 2)]
        rules += [PropagationRule(f"r{i}", f"r{i}", "feeds", effects=[E("noise", "set", i)]) for i in (3, 4)]
        ship = Action("ship", "ship", "op", effects=[E("done", "set", True)])
        goal = Goal("g", "g", [P("done", "eq", True)])
        result = plan_concurrent(w, goal, [ship], rules, [], max_ticks=1)
        self.assertFalse(result["provenReachable"])
        self.assertTrue(result["dependsOnRuleOrder"])
        conflicts = result["plans"][0]["writeConflicts"]
        self.assertEqual([(c["step"], c["hop"], c["ref"]) for c in conflicts], [(0, 1, "start"), (1, 1, "noise")])
        self.assertEqual([[writer["wrote"] for writer in c["writers"]] for c in conflicts], [[1, 2], [3, 4]])

    def test_waiting_and_a_free_action_tie_without_error(self):
        react = PropagationRule("opens", "opens", "feeds", source_conditions=[P("clock.tick", "eq", 1),
                                                                             P("enabled", "eq", True)],
                                effects=[E("done", "set", True)])
        free = Action("noop", "noop", "op", cost=0.0)
        w = self._world(enabled=True)
        goal = Goal("done", "done", [P("done", "eq", True)])
        got = plan(w, goal, [free], [react], [], max_depth=1, idle="always")
        self.assertEqual(sorted(map(str, (p["actionPath"] for p in got["plans"]))), ["['noop']", "[None]"])
        cf = counterfactual(w, E("enabled", "set", False), [free], [react], [], goal=goal, horizon=1,
                            include_idle_branch=True)
        self.assertTrue(cf["goalDelta"]["flipsReachability"])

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

    def test_large_numbers_compare_exactly_without_coercing_unequal_integers(self):
        n = 2 ** 53
        w = self._world()
        for left, right, same in ((n, float(n), True), (n + 1, float(n), False)):
            with self.subTest(left=left, right=right):
                rules = [self._rule(1, "out", left, "set"), self._rule(2, "out", right, "set")]
                self.assertEqual(bool(settle_initial(w, rules)["writeConflicts"]), not same)
                self.assertEqual(bool(ref.settle(w, rules)[1]), not same)
                acts = [Action(a, a, a, effects=[E("out", "set", v), E(f"{a}_done", "set", True)])
                        for a, v in zip("ab", (left, right))]
                g = Goal("g", "g", [P("a_done", "eq", True), P("b_done", "eq", True)])
                self.assertEqual(plan_concurrent(w, g, acts, [], [], max_ticks=1)["reachable"], same)
                self.assertEqual(ref.reachable_concurrent(w, g, acts, [], [], 1), 1 if same else None)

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

    def test_counterfactual_flags_the_compared_branch_even_with_a_clean_goal_path(self):
        w = self._world(gate=False, quiet=False, out=0)
        guards = [P("gate", "eq", True), P("quiet", "eq", False)]
        trial = Action("a_trial", "trial", "op")
        finish = Action("z_finish", "finish", "op", effects=[E("quiet", "set", True), E("done", "set", True)])
        g = Goal("g", "g", [P("done", "eq", True)])
        for last in (0, 1):
            rules = [PropagationRule(a, a, "feeds", source_conditions=guards, effects=[E("out", "set", v)])
                     for a, v in zip("ab", (1 - last, last))]
            rules += [PropagationRule("reset", "reset", "feeds", effects=[E("gate", "set", False)])]
            for goal in (None, g):
                with self.subTest(last=last, goal=goal is not None):
                    result = counterfactual(w, E("gate", "set", True), [trial, finish], rules, [],
                                            goal=goal, horizon=1, include_idle_branch=False)
                    self.assertEqual(result["changedOutcome"], bool(last))
                    self.assertTrue(result["dependsOnRuleOrder"])
                    if goal is not None:
                        self.assertFalse(result["goalDelta"]["dependsOnRuleOrder"])
                        self.assertFalse(result["goalDelta"]["flipsReachability"])
            clean = counterfactual(w, E("gate", "set", False), [trial, finish], rules, [],
                                   goal=g, horizon=1, include_idle_branch=False)
            self.assertFalse(clean["dependsOnRuleOrder"])

if __name__ == "__main__":
    unittest.main()
