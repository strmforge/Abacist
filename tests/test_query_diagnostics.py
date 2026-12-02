"""Goal-directed missing inputs, observed blockers and earliest-route evidence."""
import unittest

from abacist import build
from abacist.queries import reachable, reachable_concurrent
from test_ledger import claim


QUERIES = (reachable, reachable_concurrent)
DONE = {"kind": "goal", "id": "done", "when": [["var.done", "eq", True]]}
LINK = [
    {"kind": "entity", "id": "src", "type": "service"},
    {"kind": "entity", "id": "dst", "type": "service"},
    {"kind": "relation", "id": "link", "type": "feeds", "source": "src", "target": "dst"},
]


class TestQueryDiagnostics(unittest.TestCase):
    def test_missing_inputs_follow_bound_rules_actions_and_hard_constraints(self):
        world = build([
            *LINK, DONE,
            {"kind": "action", "id": "request", "pre": [["var.token", "eq_ref", "var.expected"]],
             "effects": [["var.requested", "set", True]]},
            {"kind": "rule", "id": "prepare", "relation_type": "feeds",
             "source_when": [["var.requested", "eq", True]],
             "effects": [["entity.{dst}.ready", "set_ref", "var.approval"]]},
            {"kind": "rule", "id": "finish", "relation_type": "feeds",
             "target_when": [["entity.{dst}.ready", "eq", True]],
             "source_when": [["entity.{src}.ready", "eq", True]],
             "effects": [["var.done", "set", True]]},
            {"kind": "rule", "id": "unbound", "relation_type": "other",
             "effects": [["var.expected", "set", True]]},
            {"kind": "constraint", "id": "safe", "when": [["var.safe", "eq", True]]},
            {"kind": "action", "id": "install", "pre": [["var.machine_available", "eq", True]],
             "effects": [["var.installed", "set", True]]},
            {"kind": "goal", "id": "audited", "when": [["var.audit_received", "eq", True]]},
            claim("token_a", "var.token", 1), claim("token_b", "var.token", 2, "reported"),
        ])
        for query in QUERIES:
            with self.subTest(query=query.__name__):
                answer = query(world, "done")
                needed = {f["ref"]: f for f in answer["missingFacts"]}
                self.assertEqual(set(needed), {"var.token", "var.expected", "var.approval",
                                               "entity.src.ready", "var.safe"})
                self.assertEqual(needed["var.approval"]["neededBy"], ["rule:prepare@link"])
                self.assertEqual(needed["var.token"]["neededBy"], ["action:request"])
                self.assertEqual([c["id"] for c in needed["var.token"]["contested"]], ["token_a", "token_b"])
                self.assertEqual(needed["var.safe"]["neededBy"], ["constraint:safe"])
                self.assertEqual({f["ref"] for f in answer["otherMissingFacts"]},
                                 {"var.machine_available", "var.audit_received"})
                blocker, = answer["preconditionBlockers"]["conditions"]
                facts = blocker["examples"][0]["facts"]
                self.assertEqual([(f["ref"], f["evidence"]) for f in facts], [("var.token", "contested")])

    def test_blockers_report_known_and_unknown_with_evidence_and_skip_available_actions(self):
        world = build([
            DONE,
            claim("c_permission", "var.allowed", False, "reported", "operator declined"),
            {"kind": "action", "id": "perform", "pre": [["var.allowed", "eq", True], ["var.ticket", "eq", True]],
             "effects": [["var.done", "set", True]]},
            {"kind": "action", "id": "open", "effects": [["var.open", "set", True]]},
            {"kind": "action", "id": "prepare", "pre": [["var.open", "eq", True]],
             "effects": [["var.partial", "set", True]]},
            {"kind": "constraint", "id": "final", "when": [["var.partial", "eq", True]]},
        ])
        for query in QUERIES:
            with self.subTest(query=query.__name__):
                answer = query(world, "done")
                block = answer["preconditionBlockers"]
                self.assertFalse(block["searchTruncated"])
                self.assertEqual({r["action"] for r in block["conditions"]}, {"perform"})
                by_status = {r["examples"][0]["status"]: r for r in block["conditions"]}
                known = by_status["false"]["examples"][0]["facts"][0]
                self.assertEqual((known["ref"], known["value"], known["evidence"]), ("var.allowed", False, "reported"))
                self.assertEqual(known["sources"], [{"claim": "c_permission", "evidence": "reported",
                                                      "source": "operator declined"}])
                unknown = by_status["unknown"]["examples"][0]["facts"][0]
                self.assertEqual((unknown["ref"], unknown["evidence"]), ("var.ticket", "absent"))

    def test_blocker_samples_distinguish_unknown_and_derived_values(self):
        world = build([
            *LINK, DONE,
            claim("c_gate", "var.gate", False),
            claim("c_cap", "var.capacity", 2, "assumed", "capacity estimate"),
            {"kind": "action", "id": "prepare", "effects": [["var.gate", "set", True]]},
            {"kind": "rule", "id": "adjust", "relation_type": "feeds",
             "source_when": [["var.gate", "eq", True]], "effects": [["var.size", "set", 3]]},
            {"kind": "action", "id": "run", "pre": [["var.gate", "eq", True],
                                                    ["var.size", "lte_ref", "var.capacity"]],
             "effects": [["var.done", "set", True]]},
        ])
        for query in QUERIES:
            with self.subTest(query=query.__name__):
                size, = query(world, "done")["preconditionBlockers"]["conditions"]
                self.assertEqual(size["outcomes"], {"false": 1, "unknown": 1})
                false, unknown = size["examples"]
                self.assertEqual(false["afterTicks"], 1)
                self.assertEqual(false["facts"][0], {"ref": "var.size", "value": 3, "evidence": "derived",
                                                     "producedBy": "rule:adjust@link"})
                self.assertEqual(false["facts"][1]["evidence"], "assumed")
                self.assertEqual([f["ref"] for f in unknown["facts"]], ["var.size"])

    def test_conditions_that_fail_on_different_states_are_not_called_always_false(self):
        world = build([
            DONE, claim("start", "var.step", 0),
            {"kind": "action", "id": "prepare", "effects": [["var.step", "set", 1]]},
            {"kind": "action", "id": "run", "effects": [["var.done", "set", True]],
             "pre": [["var.step", "eq", 0], ["var.step", "eq", 1]]},
        ])
        for query in QUERIES:
            with self.subTest(query=query.__name__):
                rows = query(world, "done")["preconditionBlockers"]["conditions"]
                self.assertEqual(len(rows), 2)
                self.assertEqual([r["outcomes"] for r in rows], [{"false": 1, "true": 1}] * 2)
                generated = rows[0]["examples"][0]["facts"][0]
                self.assertEqual(generated, {"ref": "var.step", "value": 1, "evidence": "derived",
                                             "producedBy": "action:prepare"})

    def test_search_limits_mark_blocker_coverage(self):
        world = build([
            DONE,
            {"kind": "action", "id": "run", "pre": [["var.permission", "eq", True]],
             "effects": [["var.done", "set", True]]},
            *[{"kind": "action", "id": a, "actor": a, "effects": [[f"var.{a}", "set", True]]}
              for a in ("prepare", "check")],
        ])
        cases = ((reachable, {"max_depth": 2, "max_states": 1}, "truncated"),
                 (reachable_concurrent, {"max_ticks": 2, "max_joint_steps": 1}, "jointStepEnumerationTruncated"),
                 (reachable_concurrent, {"max_ticks": 2, "max_states": 1}, "stateBudgetTruncated"))
        for query, limits, flag in cases:
            with self.subTest(limits=limits):
                answer = query(world, "done", **limits)
                self.assertEqual(answer["answer"], "undetermined")
                self.assertTrue(answer["search"][flag])
                self.assertTrue(answer["preconditionBlockers"]["searchTruncated"])
                row, = answer["preconditionBlockers"]["conditions"]
                self.assertEqual(row["action"], "run")
                self.assertEqual(list(row["outcomes"]), ["unknown"])
                self.assertEqual(answer["earliest"], {"reachable": None, "proven": None})

    def test_earliest_witness_and_later_proof_keep_separate_dependencies(self):
        world = build([
            DONE, claim("owner", "var.owner_ready", True, "reported"),
            claim("date", "var.schedule", True, "assumed"),
            {"kind": "action", "id": "run", "pre": [["var.owner_ready", "eq", True]],
             "effects": [["var.done", "set", True]]},
            {"kind": "action", "id": "verify", "pre": [["var.done", "eq", True], ["var.schedule", "eq", True]],
             "effects": [["var.compatible", "set", True]]},
            {"kind": "constraint", "id": "compatible", "when": [["var.compatible", "eq", True]]},
        ])
        for query in QUERIES:
            with self.subTest(query=query.__name__):
                answer = query(world, "done")
                self.assertEqual(answer["answer"], "yes")
                early, proof = (answer["earliest"][key] for key in ("reachable", "proven"))
                self.assertEqual((early["ticks"], proof["ticks"]), (1, 2))
                self.assertEqual(early["reported"], ["var.owner_ready"])
                self.assertEqual(early["assumed"], [])
                self.assertEqual(proof["reported"], ["var.owner_ready"])
                self.assertEqual(proof["assumed"], ["var.schedule"])
                self.assertEqual(proof["planField"], "plan")
                self.assertEqual(answer["basis"], "depends_on_assumptions")
        strict = reachable(world, "done", max_depth=1, require_proven=True)
        self.assertEqual(strict["earliest"]["reachable"]["ticks"], 1)
        self.assertIsNone(strict["earliest"]["proven"])
        self.assertEqual(strict["earliest"]["reachable"]["pendingHardFacts"], ["var.compatible eq True"])
        conditional = reachable(world, "done", max_depth=1)
        self.assertEqual(conditional["answer"], "yes_if_facts")
        self.assertEqual(conditional["preconditionBlockers"]["conditions"][0]["action"], "verify")

    def test_cheapest_displayed_route_can_differ_from_both_serial_minima(self):
        world = build([
            DONE,
            claim("schedule", "var.deadline", True, "assumed"),
            claim("owner", "var.owner_ready", True, "reported"),
            {"kind": "action", "id": "fast", "cost": 3, "pre": [["var.deadline", "eq", True]],
             "effects": [["var.done", "set", True]]},
            {"kind": "action", "id": "prepare", "effects": [["var.prepared", "set", True]]},
            {"kind": "action", "id": "slow", "pre": [["var.prepared", "eq", True], ["var.owner_ready", "eq", True]],
             "effects": [["var.done", "set", True]]},
        ])
        answer = reachable(world, "done")
        self.assertEqual([s["action"] for s in answer["plan"]["steps"]], ["prepare", "slow"])
        self.assertEqual(answer["basis"], "depends_on_reports")
        for key in ("reachable", "proven"):
            early = answer["earliest"][key]
            self.assertEqual((early["ticks"], early["actionsByTick"]), (1, [["fast"]]))
            self.assertEqual(early["assumed"], ["var.deadline"])
            self.assertEqual(early["reported"], [])

    def test_initial_goal_can_lack_proof_until_the_next_step(self):
        world = build([
            DONE, claim("initial", "var.done", True, "reported"), claim("local", "var.local", True, "assumed"),
            {"kind": "action", "id": "check", "pre": [["var.local", "eq", True]],
             "effects": [["var.safe", "set", True]]},
            {"kind": "constraint", "id": "safe", "when": [["var.safe", "eq", True]]},
        ])
        for query in QUERIES:
            with self.subTest(query=query.__name__):
                answer = query(world, "done")
                early, proof = (answer["earliest"][key] for key in ("reachable", "proven"))
                self.assertEqual((early["ticks"], proof["ticks"]), (0, 1))
                self.assertEqual(early["reported"], ["var.done"])
                self.assertEqual(early["assumed"], [])
                self.assertEqual(proof["assumed"], ["var.local"])
