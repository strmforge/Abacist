"""Evidence and budget contracts for concurrent planning."""

import unittest

from abacist import (
    Action, Constraint, Entity, Goal, PropagationRule, Relation,
    StateEffect as E, StatePredicate as P, WorldState, plan_concurrent,
)


GOAL = Goal("done", "done", [P("done", "eq", True)])


def world(**values):
    return WorldState(entities={"a": Entity("a", "node"), "b": Entity("b", "node")},
                      relations={"r": Relation("r", "a", "b", "link")},
                      vars={"done": False, **values})


def act(name, pre=(), effects=()):
    return Action(name, name, "operator", list(pre), list(effects))


def put(name, field, value, tick, *conditions):
    return PropagationRule(name, name, "link",
                           source_conditions=[P("clock.tick", "eq", tick), *conditions],
                           effects=[E(field, "set", value)], settle=tick == 0)


class ConcurrentEvidenceTests(unittest.TestCase):
    def test_early_conflict_does_not_hide_a_later_proven_route(self):
        moves = [
            act("shortcut", [P("clock.tick", "eq", 0)], [E("risk", "set", True), E("done", "set", True)]),
            act("prepare", [P("clock.tick", "eq", 0)], [E("prepared", "set", True)]),
            act("finish", [P("clock.tick", "eq", 1), P("prepared", "eq", True)], [E("done", "set", True)]),
        ]
        for last in (1, 2):
            rules = [put(i, "marker", v, 1, P("risk", "eq", True)) for i, v in (("a", 3 - last), ("z", last))]
            args = (world(risk=False, prepared=False), GOAL, moves, rules, [])
            for label, ticks, states in (("normal", 2, 4096), ("deadline", 1, 4096), ("state_limit", 2, 0)):
                with self.subTest(last=last, budget=label):
                    res = plan_concurrent(*args, max_ticks=ticks, max_states=states)
                    self.assertEqual(res["minTicks"], 1)
                    self.assertFalse(res["plans"][0]["hardConstraintsProvenOk"])
                    conflict, = res["plans"][0]["writeConflicts"]
                    self.assertEqual((conflict["step"], conflict["hop"], conflict["ref"]), (1, 1, "marker"))
                    self.assertTrue(conflict["orderVerified"])
                    self.assertEqual([w["wrote"] for w in conflict["writers"]], [3 - last, last])
                    self.assertEqual(res["provenReachable"], label == "normal")
                    self.assertEqual(res["dependsOnRuleOrder"], label != "normal")
                    self.assertEqual(res["minProvenTicks"], 2 if label == "normal" else None)
                    self.assertEqual(res["truncated"], label == "state_limit")
                    if label == "normal":
                        self.assertEqual(res["reachabilityStatus"], "proven")
                        self.assertEqual([p["jointPath"] for p in res["provenPlans"]],
                                         [[{"operator": "prepare"}, {"operator": "finish"}]])
                    else:
                        self.assertEqual(res["reachabilityStatus"], "pending_rule_order")
                        self.assertEqual(res["provenPlans"], [])

        with self.subTest(budget="missing_final_fact"):
            permit = Constraint("permit", "permit", [P("permit", "eq", True)])
            moves = [act("finish", [P("clock.tick", "eq", 0)], [E("done", "set", True)]),
                     act("confirm", [P("clock.tick", "eq", 1)], [E("permit", "set", True)])]
            res = plan_concurrent(world(), GOAL, moves, [], [permit], max_ticks=2)
            self.assertEqual((res["minTicks"], res["minProvenTicks"]), (1, 2))
            self.assertTrue(res["plans"][0]["pendingHardPredicates"])
            self.assertEqual(res["provenPlans"][0]["jointPath"], [{"operator": "finish"}, {"operator": "confirm"}])

    def test_relaxed_zero_tick_is_structural_not_proof_and_can_continue(self):
        permit = Constraint("permit", "permit", [P("permit", "eq", True)])
        restore = act("restore", effects=[E("permit", "set", True)])
        for starting, status in ((False, "reachable_relaxed_constraints"), (None, "pending_facts"), (True, "proven")):
            with self.subTest(permit=starting):
                args = (world(done=True, permit=starting), GOAL, [restore], [], [permit])
                zero = plan_concurrent(*args, max_ticks=0, require_hard_constraints=False)
                self.assertEqual(zero["minTicks"], 0)
                self.assertEqual(zero["provenReachable"], starting is True)
                self.assertEqual(zero["plans"][0]["hardConstraintsProvenOk"], starting is True)
                self.assertEqual(zero["reachabilityStatus"], status)
                self.assertIsNone(zero["plans"][0]["firstInvariantViolationDepth"])
                fixed = plan_concurrent(*args, max_ticks=1, require_hard_constraints=False)
                self.assertEqual(fixed["minTicks"], 0)
                self.assertEqual(fixed["minProvenTicks"], 0 if starting is True else 1)
                self.assertTrue(fixed["provenReachable"])
        strict = plan_concurrent(world(done=True, permit=False), GOAL, [], [], [permit], max_ticks=0)
        self.assertFalse(strict["reachable"])

    def test_relaxed_path_violation_is_not_erased_by_final_recovery(self):
        safety = Constraint("safety", "safety", [P("safe", "eq", True)], scope="path")
        moves = [act("break", [P("clock.tick", "eq", 0)], [E("safe", "set", False)]),
                 act("restore", [P("clock.tick", "eq", 1)], [E("safe", "set", True), E("done", "set", True)])]
        res = plan_concurrent(world(safe=True), GOAL, moves, [], [safety], max_ticks=2,
                              require_hard_constraints=False)
        self.assertTrue(res["reachable"])
        self.assertFalse(res["plans"][0]["hardConstraintsProvenOk"])
        self.assertFalse(res["provenReachable"])
        self.assertEqual(res["plans"][0]["firstInvariantViolationDepth"], 1)
        self.assertIsNone(res["minProvenTicks"])
        self.assertEqual(res["reachabilityStatus"], "reachable_relaxed_constraints")

    def test_joint_step_budget_does_not_turn_omitted_goal_into_unreachable(self):
        moves = [act("a_other"), act("z_goal", effects=[E("done", "set", True)])]
        cut = plan_concurrent(world(), GOAL, moves, [], [], max_ticks=1, max_joint_steps=1)
        self.assertTrue(cut["jointStepEnumerationTruncated"])
        self.assertTrue(cut["truncated"])
        self.assertEqual(cut["reachabilityStatus"], "undetermined_truncated")
        self.assertEqual(cut["failureReasonCodes"], ["joint_step_budget_truncated"])
        self.assertIsNone(cut["minProvenTicks"])
        full = plan_concurrent(world(), GOAL, moves, [], [], max_ticks=1, max_joint_steps=2)
        self.assertFalse(full["truncated"])
        self.assertFalse(full["jointStepEnumerationTruncated"])
        self.assertEqual(full["minProvenTicks"], 1)


if __name__ == "__main__":
    unittest.main()
