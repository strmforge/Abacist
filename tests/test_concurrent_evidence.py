"""Evidence and budget contracts for concurrent planning."""

import unittest

from abacist import (
    Action, Constraint, Entity, Goal, PropagationRule, Relation,
    SearchCancelled, StateEffect as E, StatePredicate as P, WorldState, build,
    plan_concurrent, search_guard,
)
from abacist.queries import reachable, reachable_concurrent
from test_ledger import claim, rule_order_world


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


def parallel_release_world():
    return [
        {"kind": "entity", "id": "api", "type": "service"},
        {"kind": "entity", "id": "worker", "type": "service"},
        {"kind": "relation", "id": "compat", "type": "link", "source": "api", "target": "worker"},
        claim("c_owner", "var.owner_report", True, "reported", "worker owner reported compatibility"),
        {"kind": "action", "id": "deploy_api", "actor": "api", "pre": [["clock.tick", "eq", 0]],
         "effects": [["var.api_ready", "set", True]]},
        {"kind": "action", "id": "deploy_worker", "actor": "worker", "pre": [["clock.tick", "eq", 0]],
         "effects": [["var.worker_ready", "set", True]]},
        {"kind": "action", "id": "request_check", "actor": "release", "pre": [["clock.tick", "eq", 1],
         ["var.api_ready", "eq", True], ["var.worker_ready", "eq", True]],
         "effects": [["var.check_requested", "set", True]]},
        {"kind": "rule", "id": "check_compat", "relation_type": "link",
         "source_when": [["clock.tick", "eq", 2], ["var.check_requested", "eq", True]],
         "effects": [["var.compatible", "set_ref", "var.owner_report"]]},
        {"kind": "constraint", "id": "compatible", "when": [["var.compatible", "eq", True]]},
        {"kind": "goal", "id": "deployed", "when": [["var.api_ready", "eq", True], ["var.worker_ready", "eq", True]]},
    ]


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

    def test_guard_is_checked_when_applying_joint_steps(self):
        steps = 0

        def guard(n):
            nonlocal steps
            steps += n
            if steps == 5:  # one dequeued state, three combinations, then the first joint step
                raise SearchCancelled("cancel joint rollout")

        with search_guard(guard), self.assertRaisesRegex(SearchCancelled, "cancel joint rollout"):
            plan_concurrent(world(), GOAL, [act("a"), act("b")], [], [], max_ticks=1)


class ConcurrentQueryTests(unittest.TestCase):
    def test_no_route_after_a_rule_conflict_is_undetermined_in_both_queries(self):
        entries = rule_order_world()
        for entry in entries:
            if entry["kind"] == "rule":
                entry["effects"][0][2] = entry["id"] == "a_rule"
        built = build(entries)
        clean = build([entry for entry in entries if entry["id"] != "a_rule"])
        for query, limits in ((reachable, {"max_depth": 2}), (reachable_concurrent, {"max_ticks": 2})):
            with self.subTest(query=query.__name__):
                result = query(built, "shipped", **limits)
                self.assertEqual(result["answer"], "undetermined")
                self.assertTrue(result["dependsOnRuleOrder"])
                self.assertFalse(result["search"]["truncated"])
                self.assertIn("rule_order_dependent", result["gaps"]["codes"])
                self.assertEqual(query(clean, "shipped", **limits)["answer"], "not_within_depth")

    def test_start_invariant_violation_keeps_order_uncertainty(self):
        entries = rule_order_world()
        for entry in entries:
            if entry["kind"] == "rule":
                entry["settle"] = True
                entry.pop("source_when")
                entry["effects"][0][2] = entry["id"] == "a_rule"
        entries.append({"kind": "constraint", "id": "permit", "scope": "path",
                        "when": [["var.permit", "eq", True]]})
        conflicted = build(entries)
        definite = build([entry for entry in entries if entry["id"] != "a_rule"])
        for query in (reachable, reachable_concurrent):
            for built, answer, order_dependent in ((conflicted, "undetermined", True), (definite, "no", False)):
                with self.subTest(query=query.__name__, order_dependent=order_dependent):
                    result = query(built, "shipped")
                    self.assertEqual(result["answer"], answer)
                    self.assertIs(result["dependsOnRuleOrder"], order_dependent)
                    self.assertEqual(result["gaps"]["startViolates"], ["permit"])
                    self.assertEqual(bool(result.get("startWriteConflicts")), order_dependent)

    def test_migration_preconditions_require_an_earlier_tick_for_checks(self):
        checks = [[f"var.{actor}_compatible", "eq", True] for actor in ("api", "worker")]
        entries = [
            {"kind": "goal", "id": "migrated", "when": [["var.migrated", "eq", True]]},
            *[{"kind": "action", "id": f"check_{actor}", "actor": actor,
               "effects": [[f"var.{actor}_compatible", "set", True]]} for actor in ("api", "worker")],
        ]
        migrate = {"kind": "action", "id": "migrate", "actor": "dba",
                   "effects": [["var.migrated", "set", True]]}
        final = {"kind": "constraint", "id": "compatible", "scope": "final", "when": checks}
        final_only = reachable_concurrent(build([*entries, migrate, final]), "migrated", max_ticks=2)
        prerequisite = reachable_concurrent(build([*entries, {**migrate, "pre": checks}]), "migrated", max_ticks=2)
        self.assertEqual(final_only["minProvenTicks"], 1)
        self.assertEqual(prerequisite["minProvenTicks"], 2)
        self.assertEqual([[a["action"] for a in tick["actions"]] for tick in prerequisite["plan"]["steps"]],
                         [["check_api", "check_worker"], ["migrate"]])

    def test_earliest_proven_plan_traces_rules_at_joint_tick_boundaries(self):
        answer = reachable_concurrent(build(parallel_release_world()), "deployed", max_ticks=2)
        self.assertEqual((answer["answer"], answer["minTicks"], answer["minProvenTicks"]), ("yes", 1, 2))
        self.assertTrue(answer["provenReachable"])
        self.assertEqual([[a["action"] for a in s["actions"]] for s in answer["plan"]["steps"]],
                         [["deploy_api", "deploy_worker"], ["request_check"]])
        self.assertEqual(answer["basis"], "depends_on_reports")
        self.assertEqual(answer["dependsOn"][0]["ref"], "var.owner_report")
        self.assertEqual(answer["dependsOn"][0]["sources"][0]["claim"], "c_owner")
        self.assertEqual(answer["derived"], [{"ref": "var.compatible", "producedBy": ["check_compat@compat"]}])
        faster = answer["fasterUnprovenPlan"]
        self.assertEqual(len(faster["steps"]), 1)
        self.assertIn("var.compatible", faster["pendingHardFacts"][0])
        self.assertNotIn("var.owner_report", [f["ref"] for f in faster["dependsOn"]])

    def test_start_and_faster_route_keep_full_rule_conflicts(self):
        entries = parallel_release_world()[:3] + [
            claim("c_marker", "var.marker", 0),
            {"kind": "goal", "id": "done", "when": [["var.done", "eq", True]]},
            {"kind": "action", "id": "shortcut", "pre": [["clock.tick", "eq", 0]],
             "effects": [["var.risk", "set", True], ["var.done", "set", True]]},
            {"kind": "action", "id": "prepare", "pre": [["clock.tick", "eq", 0]],
             "effects": [["var.prepared", "set", True]]},
            {"kind": "action", "id": "finish", "pre": [["var.prepared", "eq", True]],
             "effects": [["var.done", "set", True]]},
        ]
        rules = [{"kind": "rule", "id": rid, "relation_type": "link", "effects": [["var.marker", "set", n]]}
                 for n, rid in enumerate(("a_rule", "z_rule"), 1)]
        later = [{**r, "source_when": [["var.risk", "eq", True]]} for r in rules]
        answer = reachable_concurrent(build(entries + later), "done", max_ticks=2)
        self.assertFalse(answer["dependsOnRuleOrder"])
        self.assertEqual((answer["minTicks"], answer["minProvenTicks"]), (1, 2))
        faster = answer["fasterUnprovenPlan"]
        self.assertTrue(faster["dependsOnRuleOrder"])
        conflict, = faster["planWriteConflicts"]
        self.assertEqual((conflict["step"], conflict["hop"], conflict["ref"]), (1, 1, "var.marker"))
        self.assertTrue(conflict["orderVerified"])
        self.assertEqual([w["wrote"] for w in conflict["writers"]], [1, 2])

        start = [{**r, "settle": True, "source_when": [["clock.tick", "eq", 0]]} for r in rules]
        settled = reachable_concurrent(build(entries + start), "done", max_ticks=1)
        self.assertTrue(settled["dependsOnRuleOrder"])
        self.assertIsNone(settled["minProvenTicks"])
        self.assertEqual(settled["startOverwrites"], [{"ref": "var.marker", "recorded": 0, "derived": 2}])
        self.assertEqual(settled["startWriteConflicts"][0]["ref"], "var.marker")
        self.assertEqual([w["wrote"] for w in settled["startWriteConflicts"][0]["writers"]], [1, 2])


if __name__ == "__main__":
    unittest.main()
