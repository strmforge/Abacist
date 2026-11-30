"""Every fast entry point against the slow reference in reference_semantics.py, on random small
worlds with settling and reacting rules, assigning and accumulating effects, and final and path
constraints. A disagreement names the case seed so it can be replayed."""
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


def random_rules(rng: random.Random, n: int) -> list[PropagationRule]:
    rules = []
    for i in range(n):
        settle = rng.random() < 0.5
        ops = ["set", "set_ref", "max_ref"] if settle else ["set", "set_ref", "max_ref", "add", "add_ref"]
        effs = []
        for _ in range(rng.randint(1, 2)):
            op = rng.choice(ops)
            target = rng.choice(VARS + ["entity.{dst}.flag", "rel.{rel}.mark"])
            value = f"var.{rng.choice(VARS)}" if op.endswith("_ref") else rng.choice([0, 1, 2])
            if target.endswith(("flag", "mark")) and op != "set":
                op, value = "set", rng.choice([0, 1])
            effs.append(E(target, op, value))
        conds = [P(rng.choice(VARS), rng.choice(["gte", "lte", "eq"]), rng.randint(0, 2))
                 for _ in range(rng.randint(0, 1))]
        rules.append(PropagationRule(f"r{i}{rng.choice('az')}", f"r{i}", "feeds", relation_conditions=conds,
                                     effects=effs, settle=settle))
    return rules


def random_world(rng: random.Random) -> WorldState:
    rels = {"ab": Relation("ab", "a", "b", "feeds")}
    if rng.random() < 0.5:
        rels["cb"] = Relation("cb", "c", "b", "feeds")
    return WorldState(entities={k: Entity(k, "n") for k in "abc"}, relations=rels,
                      vars={v: rng.randint(0, 2) for v in VARS})


def random_actions(rng: random.Random) -> list[Action]:
    acts = []
    for i in range(rng.randint(2, 3)):
        pre = [P(rng.choice(VARS), rng.choice(["eq", "gte", "lte"]), rng.randint(0, 2))
               for _ in range(rng.randint(0, 1))]
        eff = [E(rng.choice(VARS), rng.choice(["set", "add"]), rng.choice([-1, 1, 2]))]
        acts.append(Action(f"a{i}", f"a{i}", "op", preconditions=pre, effects=eff, repeatable=rng.random() < 0.4))
    return acts


def random_constraints(rng: random.Random) -> list[Constraint]:
    return [Constraint(f"c{j}", f"c{j}", [P(rng.choice(VARS), rng.choice(["lte", "gte"]), rng.randint(0, 3))],
                       scope=rng.choice(["final", "path"]))
            for j in range(rng.randint(0, 2))]


def conflict_refs(write_conflicts: list[dict]) -> list[set[str]]:
    by_hop: dict[int, set[str]] = {}
    for c in write_conflicts:
        by_hop.setdefault(c["hop"], set()).add(c["ref"])
    return [by_hop[h] for h in sorted(by_hop)]


class TestAgainstReference(unittest.TestCase):
    def test_propagation_and_conflicts(self):
        rng = random.Random(1201)
        bad = []
        for case in range(1500):
            w, rules = random_world(rng), random_rules(rng, rng.randint(1, 3))
            got = propagate(w, rules)
            want, want_conf = ref.propagate(w, rules)
            if got["finalState"].canonical_signature() != want.canonical_signature():
                bad.append((case, "state"))
            if conflict_refs(got["writeConflicts"]) != [c for c in want_conf if c]:
                bad.append((case, "conflicts", conflict_refs(got["writeConflicts"]), want_conf))
            s = settle_initial(w, rules)
            want_s, want_sc = ref.settle(w, rules)
            if s["finalState"].canonical_signature() != want_s.canonical_signature():
                bad.append((case, "settle state"))
            if {c["ref"] for c in s["writeConflicts"]} != want_sc:
                bad.append((case, "settle conflicts", {c["ref"] for c in s["writeConflicts"]}, want_sc))
        self.assertEqual(bad, [])

    def test_planners_reach_what_the_reference_reaches(self):
        rng = random.Random(1202)
        bad, stepped = [], 0
        for case in range(500):
            w, rules, acts = random_world(rng), random_rules(rng, rng.randint(0, 3)), random_actions(rng)
            cons = random_constraints(rng)
            target = rng.choice(VARS)
            goal = Goal("g", "g", [P(target, "eq", rng.choice([v for v in range(4) if v != w.vars[target]]))])
            depth = rng.randint(1, 3)
            want_len, want_paths = ref.reachable(w, goal, acts, rules, cons, depth)
            got = plan(w, goal, acts, rules, cons, max_depth=depth, max_states=10 ** 6)
            got_len = min((len(p["actionPath"]) for p in got["plans"]), default=None)
            if got_len != want_len:
                bad.append((case, "plan earliest", got_len, want_len))
            for p in got["plans"]:
                if not ref.path_is_acceptable(w, p["actionPath"], acts, rules, cons):
                    bad.append((case, "plan path not acceptable", p["actionPath"]))
            cp = plan_concurrent(w, goal, acts, rules, cons, max_ticks=depth)
            if cp["minTicks"] != want_len:
                bad.append((case, "plan_concurrent earliest", cp["minTicks"], want_len))
            stepped += bool(want_len)
        self.assertEqual(bad, [])
        self.assertGreater(stepped, 60)

    def test_counterfactual_flips_as_the_reference(self):
        rng = random.Random(1203)
        bad = []
        for case in range(300):
            w, rules, acts = random_world(rng), random_rules(rng, rng.randint(0, 2)), random_actions(rng)
            cons = random_constraints(rng)
            goal = Goal("g", "g", [P(rng.choice(VARS), "eq", rng.randint(0, 3))])
            target = rng.choice(VARS)
            intervention = E(target, "set", rng.randint(0, 2))
            alt = w.clone()
            intervention.apply(alt)
            depth = rng.randint(1, 2)
            want = (ref.reachable(w, goal, acts, rules, cons, depth)[0] is not None) != \
                   (ref.reachable(alt, goal, acts, rules, cons, depth)[0] is not None)
            cf = counterfactual(w, intervention, acts, rules, cons, goal=goal, horizon=depth, include_idle_branch=False)
            if cf["goalDelta"]["flipsReachability"] != want:
                bad.append((case, cf["goalDelta"]["flipsReachability"], want))
            if want and not cf["changedOutcome"]:
                bad.append((case, "flip not reported as a changed outcome"))
        self.assertEqual(bad, [])

    def test_the_answers_agree_with_the_reference(self):
        from abacist.queries import check_now, reachable
        from abacist.world import Built
        rng = random.Random(1205)
        bad, yes = [], 0
        for case in range(700):
            w, rules, acts = random_world(rng), random_rules(rng, rng.randint(0, 3)), random_actions(rng)
            cons = random_constraints(rng)
            target = rng.choice(VARS)
            goal = Goal("g", "g", [P(target, "eq", rng.choice([v for v in range(4) if v != w.vars[target]]))])
            depth = rng.randint(1, 3)
            built = Built(w, acts, rules, cons, {}, {}, [])
            r = reachable(built, goal, max_depth=depth, max_states=10 ** 6)
            want = ref.reachable(w, goal, acts, rules, cons, depth)[0] is not None
            if (r["answer"] in ("yes", "yes_if_facts")) != want:
                bad.append((case, "answer", r["answer"], want))
            yes += want
            settled, conflicts = ref.settle(w, rules)
            now = check_now(built)
            if {c["ref"] for c in now.get("startWriteConflicts", [])} != conflicts:
                bad.append((case, "startWriteConflicts", now.get("startWriteConflicts"), conflicts))
            if {o["ref"] for o in now.get("startOverwrites", [])} != _overwritten(w, settled):
                bad.append((case, "startOverwrites"))
        self.assertEqual(bad, [])
        self.assertGreater(yes, 60)


def _overwritten(before: WorldState, after: WorldState) -> set[str]:
    """References that had a value before step 0 and a different one after it."""
    out = {f"var.{k}" for k, v in before.vars.items() if after.vars.get(k) != v}
    for eid, e in before.entities.items():
        out |= {f"entity.{eid}.{a}" for a, v in e.attrs.items() if after.entities[eid].attrs.get(a) != v}
    for rid, r in before.relations.items():
        r2 = after.relations[rid]
        out |= {f"rel.{rid}.{a}" for a, v in r.attrs.items() if r2.attrs.get(a) != v}
        if r.active != r2.active:
            out.add(f"rel.{rid}.active")
        if r.weight != r2.weight:
            out.add(f"rel.{rid}.weight")
    return out

if __name__ == "__main__":
    unittest.main()
