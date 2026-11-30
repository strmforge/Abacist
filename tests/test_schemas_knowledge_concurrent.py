"""Tests for truncation reporting, action schemas, the knowledge layer and concurrent steps."""
from __future__ import annotations

import itertools
import random
import unittest

from abacist.schemas import ActionSchema, ParamDomain, ground_all, ground_schema
from abacist.concurrent import actor_threads, enumerate_joint_steps, plan_concurrent, simulate_concurrent
from abacist.knowledge import (
    believes_truth, does_not_know, knowledge_changes, knowledge_table, knows, learn_effects,
    lie_effects, misbeliefs, seed_knowledge, tell_effects, tell_schema, who_knows,
)
from abacist.core import (
    Action, Constraint, Entity, Goal, StateEffect as E, StatePredicate as P, WorldState, check, plan, simulate,
)


class TestTruncation(unittest.TestCase):
    ACTS = [Action(c, c, effects=[E(f"v_{c}", "set", True)]) for c in "abcdefghij"]

    def test_default_policy_is_unchanged_and_reports_what_it_dropped(self) -> None:
        sim = simulate(WorldState(), self.ACTS, [], [], horizon=2, max_branches=20)
        self.assertEqual(sorted({b["actionPath"][0] for b in sim["branches"]}), ["a", "b", "c"])
        self.assertEqual(sum(sim["truncatedByFirstAction"].values()), sim["truncatedBranches"])
        self.assertNotIn("a", sim["truncatedByFirstAction"])

    def test_round_robin_spreads_the_budget(self) -> None:
        sim = simulate(WorldState(), self.ACTS, [], [], horizon=2, max_branches=20, truncation_policy="round_robin")
        self.assertEqual(sorted({b["actionPath"][0] for b in sim["branches"]}), list("abcdefghij"))

    def test_policies_agree_when_nothing_is_dropped(self) -> None:
        a = simulate(WorldState(), self.ACTS[:4], [], [], horizon=2)
        b = simulate(WorldState(), self.ACTS[:4], [], [], horizon=2, truncation_policy="round_robin")
        self.assertEqual([x["actionPath"] for x in a["branches"]], [x["actionPath"] for x in b["branches"]])

    def test_unknown_policy_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate(WorldState(), self.ACTS, [], [], truncation_policy="random")


def _people(*ids: str) -> dict[str, Entity]:
    return {i: Entity(i, "person") for i in ids}


class TestActionSchemas(unittest.TestCase):
    def test_grounding_distinct_and_types(self) -> None:
        st = WorldState(entities={**_people("a", "b", "c"), "s": Entity("s", "store")})
        schema = ActionSchema(
            "give", "{giver} gives {n} to {taker}",
            params={"giver": ParamDomain(kind="person"), "taker": ParamDomain(kind="person"),
                    "n": ParamDomain(values=(1, 2))},
            actor="{giver}",
            preconditions=[P("entity.{giver}.coins", "gte", "{n}")],
            effects=[E("entity.{giver}.coins", "add", -1), E("entity.{taker}.last_gift", "set", "{n}")],
            distinct=(("giver", "taker"),),
        )
        res = ground_schema(schema, st)
        self.assertEqual(res["parameterSpaceSize"], 18)
        self.assertEqual(res["skippedByDistinct"], 6)
        self.assertEqual(res["groundedCount"], 12)
        first = res["actions"][0]
        self.assertEqual(first.id, "give[giver=a;taker=b;n=1]")
        self.assertNotIn(",", first.id)
        self.assertEqual(first.actor, "a")
        self.assertEqual(first.preconditions[0].value, 1)          # exact placeholder keeps the int
        self.assertEqual(first.label, "a gives 1 to b")

    def test_undeclared_parameter_is_rejected(self) -> None:
        bad = ActionSchema("x", "x", params={"p": ParamDomain(values=(1,))}, effects=[E("entity.{q}.v", "set", 1)])
        with self.assertRaises(ValueError):
            ground_schema(bad, WorldState())

    def test_grounded_schema_plans_like_hand_written_actions(self) -> None:
        st = WorldState(entities={"a": Entity("a", "person", {"at": "home"}), "b": Entity("b", "person", {"at": "home"})},
                        vars={"store_open": False})
        schema = ActionSchema("open_store", "{who} opens the store", params={"who": ParamDomain(kind="person")},
                              actor="{who}", preconditions=[P("entity.{who}.has_key", "eq", True)],
                              effects=[E("store_open", "set", True)])
        st.entities["b"].attrs["has_key"] = True
        st.entities["a"].attrs["has_key"] = False
        grounded = ground_all([schema], st)["actions"]
        hand = [Action("open_store[who=a]", "", actor="a", preconditions=[P("entity.a.has_key", "eq", True)], effects=[E("store_open", "set", True)]),
                Action("open_store[who=b]", "", actor="b", preconditions=[P("entity.b.has_key", "eq", True)], effects=[E("store_open", "set", True)])]
        goal = Goal("g", "open", [P("store_open", "eq", True)])
        self.assertEqual([p["actionPath"] for p in plan(st, goal, grounded, [], [])["plans"]],
                         [p["actionPath"] for p in plan(st, goal, hand, [], [])["plans"]])


class TestKnowledge(unittest.TestCase):
    def _world(self) -> WorldState:
        st = WorldState(entities=_people("keeper", "heir", "elder"))
        return seed_knowledge(st, {"keeper": {"grain_promise": "weak_clan"}}, truth={"grain_promise": "weak_clan"})

    def test_tell_copies_belief_with_source_and_time(self) -> None:
        st = self._world()
        act = Action("tell", "", actor="keeper", preconditions=[knows("keeper", "grain_promise")],
                     effects=tell_effects("keeper", "heir", "grain_promise"))
        res = simulate(st, [act], [], [], horizon=1)
        final = res["branches"][0]["finalState"]
        row = [r for r in knowledge_table(final) if r["agent"] == "heir"][0]
        self.assertEqual((row["belief"], row["status"], row["heardFrom"], row["learnedAt"]),
                         ("weak_clan", "correct", "keeper", 1))
        self.assertEqual(who_knows(final, "grain_promise"), ["heir", "keeper"])
        self.assertEqual(knowledge_changes(st, final)[0]["agent"], "heir")

    def test_lie_creates_a_detectable_misbelief(self) -> None:
        st = self._world()
        act = Action("lie", "", actor="elder", effects=lie_effects("elder", "heir", "grain_promise", "nobody"))
        final = simulate(st, [act], [], [], horizon=1)["branches"][0]["finalState"]
        self.assertEqual([(r["agent"], r["belief"], r["heardFrom"]) for r in misbeliefs(final)], [("heir", "nobody", "elder")])
        self.assertEqual(believes_truth("heir", "grain_promise").evaluate(final), "false")

    def test_not_knowing_is_a_fact_not_missing_evidence(self) -> None:
        st = self._world()
        self.assertEqual(does_not_know("heir", "grain_promise").evaluate(st), "true")
        self.assertEqual(knows("heir", "grain_promise").evaluate(st), "false")
        learned = simulate(st, [Action("see", "", effects=learn_effects("heir", "grain_promise", "weak_clan"))], [], [], horizon=1)
        self.assertEqual(knows("heir", "grain_promise").evaluate(learned["branches"][0]["finalState"]), "true")

    def test_tell_schema_relays_through_a_chain(self) -> None:
        st = self._world()
        acts = ground_all([tell_schema(speaker_kind="person", facts=("grain_promise",))], st)["actions"]
        goal = Goal("g", "elder knows", [knows("elder", "grain_promise")])
        res = plan(st, goal, acts, [], [], max_depth=2)
        self.assertIn(["tell[speaker=keeper;listener=elder;fact=grain_promise]"], [p["actionPath"] for p in res["plans"]])
        # Without the keeper telling anyone directly, the elder can only learn through the heir.
        relay_only = [a for a in acts if a.id != "tell[speaker=keeper;listener=elder;fact=grain_promise]"]
        res2 = plan(st, goal, relay_only, [], [], max_depth=2)
        self.assertEqual([p["actionPath"] for p in res2["plans"]],
                         [["tell[speaker=keeper;listener=heir;fact=grain_promise]",
                           "tell[speaker=heir;listener=elder;fact=grain_promise]"]])


class TestConcurrent(unittest.TestCase):
    def test_independent_actions_share_one_tick(self) -> None:
        acts = [Action(f"{p}_work", "", actor=p, effects=[E(f"entity.{p}.done", "set", True)]) for p in "abc"]
        st = WorldState(entities=_people("a", "b", "c"))
        con = simulate_concurrent(st, acts, [], [], horizon=1)
        self.assertEqual(con["branchCount"], 7)                 # every non-empty subset, once
        self.assertIn({"a": "a_work", "b": "b_work", "c": "c_work"}, [b["jointPath"][0] for b in con["branches"]])
        seq = simulate(st, acts, [], [], horizon=3)
        self.assertEqual(seq["branchCount"], 6)                  # 3! orderings of the same three events

    def test_grabbing_the_same_item_is_never_simultaneous(self) -> None:
        st = WorldState(entities=_people("a", "b"), vars={"holder": None})
        acts = [Action(f"{p}_grab", "", actor=p, preconditions=[P("holder", "missing")], effects=[E("holder", "set", p)]) for p in "ab"]
        js = enumerate_joint_steps(st, acts)
        self.assertEqual(sorted(len(j) for j in js["jointSteps"]), [1, 1])
        self.assertEqual(js["rejectedByReason"], {"write_conflict": 1})

    def test_a_read_after_write_needs_two_ticks(self) -> None:
        st = WorldState(entities=_people("a", "b"), vars={"door_open": False})
        acts = [Action("a_open", "", actor="a", effects=[E("door_open", "set", True)]),
                Action("b_enter", "", actor="b", preconditions=[P("door_open", "eq", True)], effects=[E("entity.b.inside", "set", True)])]
        res = plan_concurrent(st, Goal("g", "", [P("entity.b.inside", "eq", True)]), acts, [], [], max_ticks=3)
        self.assertEqual(res["minTicks"], 2)
        self.assertEqual(res["plans"][0]["jointPath"], [{"a": "a_open"}, {"b": "b_enter"}])

    def test_parallel_tasks_finish_in_fewer_ticks_than_sequential_steps(self) -> None:
        st = WorldState(entities=_people("a", "b"))
        acts = [Action(f"{p}_task", "", actor=p, effects=[E(f"entity.{p}.done", "set", True)]) for p in "ab"]
        goal = Goal("g", "", [P("entity.a.done", "eq", True), P("entity.b.done", "eq", True)])
        self.assertEqual(plan_concurrent(st, goal, acts, [], [], max_ticks=3)["minTicks"], 1)
        self.assertEqual(len(plan(st, goal, acts, [], [], max_depth=3)["plans"][0]["actionPath"]), 2)

    def test_path_invariants_and_threads(self) -> None:
        st = WorldState(entities=_people("a", "b"), vars={"noise": 0})
        acts = [Action("a_shout", "", actor="a", effects=[E("noise", "add", 2)]),
                Action("b_shout", "", actor="b", effects=[E("noise", "add", 2)]),
                Action("a_hush", "", actor="a", preconditions=[P("noise", "gte", 2)], effects=[E("noise", "add", -2)])]
        quiet = [Constraint("quiet", "noise <= 2", [P("noise", "lte", 2)], scope="path")]
        con = simulate_concurrent(st, acts, [], quiet, horizon=2)
        loud = [b for b in con["branches"] if b["jointPath"][0] == {"a": "a_shout", "b": "b_shout"}]
        self.assertTrue(loud and all(not b["pathInvariantsOk"] and b["firstInvariantViolationDepth"] == 1 for b in loud))
        threads = actor_threads(con["branches"][0])
        self.assertTrue(set(threads) <= {"a", "b"})

    def test_joint_steps_commute_with_any_sequential_order(self) -> None:
        """Soundness of the interference rule on random problems: every joint step can be run
        one action at a time in any order, every precondition still holds, and the end state
        is the same as applying the step at once."""
        rng = random.Random(42)
        names = ["x", "y", "z"]
        problems = []
        for case in range(200):
            st = WorldState(vars={v: rng.randint(0, 2) for v in names})
            acts = []
            for i in range(rng.randint(2, 4)):
                acts.append(Action(
                    f"act{i}", "", actor=f"p{i % 3}",
                    preconditions=[P(rng.choice(names), rng.choice(["gte", "lte"]), rng.randint(0, 2)) for _ in range(rng.randint(0, 1))],
                    effects=[E(rng.choice(names), rng.choice(["set", "add"]), rng.choice([0, 1, 2])) for _ in range(rng.randint(1, 2))],
                ))
            for joint in enumerate_joint_steps(st, acts)["jointSteps"]:
                at_once = st.clone()
                for a in joint:
                    for e in a.effects:
                        e.apply(at_once)
                for order in itertools.permutations(joint):
                    cur = st.clone()
                    for a in order:
                        if any(p.evaluate(cur) != "true" for p in a.preconditions):
                            problems.append((case, [x.id for x in order], "precondition broke"))
                        for e in a.effects:
                            e.apply(cur)
                    if cur.canonical_signature() != at_once.canonical_signature():
                        problems.append((case, [x.id for x in order], "different end state"))
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
