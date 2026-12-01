"""World ledger, store and questions: evidence travels with every answer."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from abacist import (SearchCancelled, StaleRevision, Store, WorldError, build, check_now, missing_facts, reachable,
                     search_guard, simulate, simulate_concurrent, simulate_summary, what_if, without_actor)


def claim(cid, ref, value, evidence="observed", source="test fixture", **kw):
    return {"kind": "claim", "id": cid, "ref": ref, "value": value, "evidence": evidence, "source": source, **kw}


def migration_world(worker_evidence="reported"):
    """Two services read a database; the schema may only move once both can read the new one."""
    return [
        {"kind": "entity", "id": "db", "type": "store"},
        {"kind": "entity", "id": "api", "type": "service"},
        {"kind": "entity", "id": "worker", "type": "service"},
        claim("c-db", "entity.db.schema", 1, source="SELECT max(version) FROM schema_migrations -> 1"),
        claim("c-api", "entity.api.max_schema", 1, source="api/db.py line 12 pins schema 1"),
        claim("c-worker", "entity.worker.max_schema", 1, worker_evidence, source="worker owner said so"),
        {"kind": "action", "id": "deploy_api", "actor": "release", "effects": [["entity.api.max_schema", "set", 2]]},
        {"kind": "action", "id": "deploy_worker", "actor": "release", "effects": [["entity.worker.max_schema", "set", 2]]},
        {"kind": "action", "id": "migrate", "actor": "dba", "pre": [["entity.db.schema", "eq", 1]],
         "effects": [["entity.db.schema", "set", 2]]},
        {"kind": "constraint", "id": "readable", "label": "every service can read the current schema", "scope": "path",
         "when": [["entity.api.max_schema", "gte_ref", "entity.db.schema"],
                  ["entity.worker.max_schema", "gte_ref", "entity.db.schema"]]},
        {"kind": "goal", "id": "migrated", "when": [["entity.db.schema", "eq", 2]]},
    ]


def rule_order_world():
    """Only the route through prepare can ship, and its first step has a write conflict."""
    return [
        {"kind": "entity", "id": "a", "type": "node"},
        {"kind": "entity", "id": "b", "type": "node"},
        {"kind": "relation", "id": "ab", "type": "feeds", "source": "a", "target": "b"},
        claim("c-prepared", "var.prepared", False),
        claim("c-permit", "var.permit", False),
        {"kind": "action", "id": "a_marker", "actor": "helper", "pre": [["clock.tick", "eq", 0]],
         "effects": [["var.marker", "set", True]]},
        {"kind": "action", "id": "z_prepare", "actor": "worker", "pre": [["clock.tick", "eq", 0]],
         "effects": [["var.prepared", "set", True]]},
        {"kind": "action", "id": "ship", "actor": "worker", "pre": [["var.permit", "eq", True]],
         "effects": [["var.shipped", "set", True]]},
        *[{"kind": "rule", "id": id_, "relation_type": "feeds",
           "source_when": [["clock.tick", "eq", 1], ["var.prepared", "eq", True]],
           "effects": [["var.permit", "set", permit]]} for id_, permit in (("a_rule", False), ("z_rule", True))],
        {"kind": "goal", "id": "shipped", "when": [["var.shipped", "eq", True]]},
    ]


class TestQuestions(unittest.TestCase):
    def test_plan_respects_the_invariant_and_names_its_weakest_fact(self) -> None:
        r = reachable(build(migration_world()), "migrated")
        self.assertEqual(r["answer"], "yes")
        steps = [s["action"] for s in r["plan"]["steps"]]
        self.assertEqual(steps[-1], "migrate")
        self.assertEqual(sorted(steps[:2]), ["deploy_api", "deploy_worker"])
        self.assertEqual(r["basis"], "depends_on_reports")
        self.assertEqual(r["dependsOn"][0]["ref"], "entity.worker.max_schema")
        self.assertEqual(r["dependsOn"][0]["evidence"], "reported")

    def test_all_observed_facts_give_an_observed_basis(self) -> None:
        self.assertEqual(reachable(build(migration_world("observed")), "migrated")["basis"], "observed")

    def test_contradicting_sources_leave_the_field_unknown(self) -> None:
        w = migration_world() + [claim("c-worker2", "entity.worker.max_schema", 2, source="deploy log says v2")]
        b = build(w)
        self.assertEqual([c["ref"] for c in b.contested], ["entity.worker.max_schema"])
        self.assertNotIn("max_schema", b.state.entities["worker"].attrs)
        r = reachable(b, "migrated")
        self.assertEqual(r["answer"], "yes_if_facts")
        self.assertTrue(r["plan"]["pendingHardFacts"])
        self.assertEqual(r["contested"][0]["ref"], "entity.worker.max_schema")

    def test_supersedes_resolves_a_contradiction(self) -> None:
        w = migration_world() + [claim("c-worker2", "entity.worker.max_schema", 1, source="worker/db.py line 40",
                                       supersedes=["c-worker"])]
        r = reachable(build(w), "migrated")
        self.assertEqual(r["basis"], "observed")

    def test_missing_fact_that_nothing_produces_is_asked_for(self) -> None:
        w = migration_world() + [
            {"kind": "action", "id": "announce", "pre": [["var.maintenance_window_open", "eq", True]],
             "effects": [["var.announced", "set", True]]},
            {"kind": "goal", "id": "announced", "when": [["var.announced", "eq", True]]},
        ]
        b = build(w)
        mf = missing_facts(b)
        self.assertEqual([m["ref"] for m in mf], ["var.maintenance_window_open"])
        r = reachable(b, "announced")
        self.assertEqual(r["answer"], "not_within_depth")
        self.assertEqual(r["missingFacts"][0]["ref"], "var.maintenance_window_open")

    def test_closed_world_turns_not_recorded_into_a_known_default(self) -> None:
        base = [
            {"kind": "entity", "id": "m1", "type": "module"},
            {"kind": "entity", "id": "m2", "type": "module"},
            claim("c1", "entity.m1.calls_old", False, source="grep -n old_fn m1/ -> no hits"),
            {"kind": "action", "id": "remove_old",
             "pre": [["entity.m1.calls_old", "eq", False], ["entity.m2.calls_old", "eq", False]],
             "effects": [["var.removed", "set", True]]},
            {"kind": "goal", "id": "removed", "when": [["var.removed", "eq", True]]},
        ]
        open_world = reachable(build(base), "removed")
        self.assertEqual(open_world["answer"], "not_within_depth")
        self.assertEqual(open_world["missingFacts"][0]["ref"], "entity.m2.calls_old")
        closed = base + [{"kind": "closed", "id": "k1", "entity_type": "module", "attr": "calls_old",
                          "default": False, "source": "grep -rn old_fn over the whole repository"}]
        r = reachable(build(closed), "removed")
        self.assertEqual(r["answer"], "yes")
        self.assertEqual(r["basis"], "observed")
        m2 = next(f for f in r["dependsOn"] if f["ref"] == "entity.m2.calls_old")
        self.assertEqual(m2["evidence"], "closed")

    def test_reading_an_unrecorded_field_as_absent_is_an_assumption(self) -> None:
        w = [
            {"kind": "entity", "id": "a", "type": "person"},
            {"kind": "entity", "id": "b", "type": "person"},
            claim("c1", "entity.a.knows:plan", "north"),
            {"kind": "schema", "id": "tell", "params": {"s": {"type": "person"}, "l": {"type": "person"}},
             "distinct": [["s", "l"]],
             "pre": [["entity.{s}.knows:plan", "exists"], ["entity.{l}.knows:plan", "missing"]],
             "effects": [["entity.{l}.knows:plan", "set_ref", "entity.{s}.knows:plan"]]},
            {"kind": "goal", "id": "b_knows", "when": [["entity.b.knows:plan", "eq", "north"]]},
        ]
        r = reachable(build(w), "b_knows")
        self.assertEqual(r["answer"], "yes")
        self.assertEqual(r["basis"], "depends_on_assumptions")
        absent = next(f for f in r["dependsOn"] if f["ref"] == "entity.b.knows:plan")
        self.assertEqual(absent["evidence"], "absent")
        closed = w + [{"kind": "closed", "id": "k", "entity_type": "person", "attr": "knows:plan", "default": None,
                       "source": "everyone who was told is listed above"}]
        self.assertEqual(reachable(build(closed), "b_knows")["basis"], "observed")

    def test_what_if_and_without_actor(self) -> None:
        entries = migration_world("observed")
        wi = what_if(entries, [{"ref": "entity.worker.max_schema", "value": 2}], ["migrated"])
        row = wi["goals"][0]
        self.assertEqual(row["after"]["basis"], "hypothetical")
        self.assertEqual((row["before"]["cost"], row["after"]["cost"]), (3.0, 2.0))
        self.assertTrue(row["changed"])
        broken = what_if(entries, [{"ref": "entity.db.schema", "value": 2}], ["migrated"])
        # The goal holds at once, but the start breaks the invariant: the answer is "no", and why.
        self.assertEqual(broken["goals"][0]["after"]["answer"], "no")
        self.assertEqual(broken["goals"][0]["after"]["basis"], "hypothetical")
        self.assertEqual(broken["constraintChanges"], [{"constraint": "readable", "before": "satisfied", "after": "violated"}])
        wa = without_actor(build(entries), "migrated", "dba")
        self.assertFalse(wa["independentOfActor"])
        self.assertEqual(wa["withActor"]["answer"], "yes")

    def test_check_now_reports_status_with_evidence(self) -> None:
        rows = check_now(build(migration_world()))["constraints"]
        self.assertEqual(rows[0]["status"], "satisfied")
        self.assertEqual(rows[0]["basis"], "depends_on_reports")

    def _rule_world(self):
        return [
            {"kind": "entity", "id": "lead", "type": "person"},
            {"kind": "entity", "id": "req", "type": "request"},
            {"kind": "entity", "id": "log", "type": "file"},
            {"kind": "relation", "id": "r1", "source": "lead", "target": "req", "type": "approves"},
            {"kind": "relation", "id": "r2", "source": "lead", "target": "log", "type": "mentions"},
            claim("c-approved", "entity.lead.approved", True, "assumed", "nobody has checked the approval"),
            claim("c-busy", "entity.lead.busy", True, "reported", "a colleague said the lead is busy"),
            {"kind": "rule", "id": "auto_accept", "relation_type": "approves", "settle": True,
             "source_when": [["entity.{src}.approved", "eq", True]], "target_when": [["entity.{dst}.submitted", "eq", True]],
             "effects": [["entity.{dst}.accepted", "set", True]]},
            # A rule that writes something nothing reads: it must not show up as a dependency.
            {"kind": "rule", "id": "note_busy", "relation_type": "mentions",
             "source_when": [["entity.{src}.busy", "eq", True]], "effects": [["entity.{dst}.noted", "set", True]]},
            {"kind": "action", "id": "submit", "effects": [["entity.req.submitted", "set", True]]},
            {"kind": "goal", "id": "accepted", "when": [["entity.req.accepted", "eq", True]]},
            {"kind": "constraint", "id": "accepted_means_approved", "scope": "final", "severity": "soft",
             "when": [["entity.req.accepted", "neq", False]]},
        ]

    def test_facts_read_by_propagation_rules_count_toward_the_basis(self) -> None:
        w = self._rule_world()
        r = reachable(build(w), "accepted", max_depth=1)
        self.assertEqual(r["answer"], "yes")
        self.assertEqual(r["basis"], "depends_on_assumptions")
        refs = [f["ref"] for f in r["dependsOn"]]
        self.assertEqual(refs[0], "entity.lead.approved")
        self.assertNotIn("entity.lead.busy", refs)
        self.assertEqual(r["derived"], [{"ref": "entity.req.accepted", "producedBy": ["auto_accept@r1"]}])
        # Without the assumption the goal is out of reach in one step.
        without = [e for e in w if e["id"] != "c-approved"]
        self.assertEqual(reachable(build(without), "accepted", max_depth=1)["answer"], "not_within_depth")
        # Once the approval is observed, the basis becomes observed.
        seen = w + [claim("c-approved-2", "entity.lead.approved", True, "observed", "approval record #41",
                          supersedes=["c-approved"])]
        self.assertEqual(reachable(build(seen), "accepted", max_depth=1)["basis"], "observed")

    def test_a_rule_held_back_by_a_fact_still_counts(self) -> None:
        w = self._rule_world()
        w[5] = claim("c-approved", "entity.lead.approved", False, "assumed", "probably not approved yet")
        w += [{"kind": "action", "id": "escalate", "effects": [["entity.req.accepted", "set", True]], "cost": 5}]
        r = reachable(build(w), "accepted", max_depth=2)
        self.assertEqual(r["answer"], "yes")
        # The plan uses `escalate`, but whether `auto_accept` would have fired rests on the assumption.
        self.assertIn("entity.lead.approved", [f["ref"] for f in r["dependsOn"]])
        self.assertEqual(r["basis"], "depends_on_assumptions")

    def test_a_rule_test_on_an_unrecorded_field_is_flagged(self) -> None:
        w = self._rule_world()
        # The fallback route works only if auto_accept does NOT fire, i.e. while `vetoed` is not true.
        w += [
            {"kind": "rule", "id": "veto", "relation_type": "approves",
             "source_when": [["entity.{src}.vetoed", "eq", True]], "effects": [["entity.{dst}.blocked", "set", True]]},
            {"kind": "action", "id": "fast_track", "pre": [["entity.req.blocked", "missing"]],
             "effects": [["entity.req.fast", "set", True]]},
            {"kind": "goal", "id": "fast", "when": [["entity.req.fast", "eq", True]]},
        ]
        r = reachable(build(w), "fast", max_depth=1)
        self.assertEqual(r["answer"], "yes")
        vetoed = next(f for f in r["dependsOn"] if f["ref"] == "entity.lead.vetoed")
        self.assertEqual(vetoed["evidence"], "absent")
        self.assertIn("propagation rule", vetoed["note"])
        self.assertEqual(r["basis"], "depends_on_assumptions")
        # Relations are model structure, not facts: they never appear as dependencies.
        self.assertFalse([f for f in r["dependsOn"] if f["ref"].startswith("rel.")])

    def test_check_now_follows_rules(self) -> None:
        rows = check_now(build(self._rule_world()))["constraints"]
        row = next(x for x in rows if x["constraint"] == "accepted_means_approved")
        self.assertEqual(row["basis"], "depends_on_assumptions")
        self.assertIn("entity.lead.approved", [f["ref"] for f in row["facts"]])

    def test_a_rule_that_could_overwrite_a_fact_does_not_hide_it(self) -> None:
        # A rule that never fires (its relation is off, or its condition fails) but could write
        # the approval must not make the recorded, assumed approval disappear from the basis.
        base = self._rule_world()
        base.insert(0, {"kind": "entity", "id": "boss", "type": "person"})
        variants = {
            "inactive relation": [
                {"kind": "relation", "id": "r9", "source": "boss", "target": "lead", "type": "delegates", "active": False},
                {"kind": "rule", "id": "delegate", "relation_type": "delegates",
                 "effects": [["entity.{dst}.approved", "set", True]]}],
            "condition fails": [
                claim("c-away", "entity.boss.away", False, "observed", "boss is in the office today"),
                {"kind": "relation", "id": "r9", "source": "boss", "target": "lead", "type": "delegates"},
                {"kind": "rule", "id": "delegate", "relation_type": "delegates",
                 "source_when": [["entity.{src}.away", "eq", True]], "effects": [["entity.{dst}.approved", "set", True]]}],
        }
        for name, extra in variants.items():
            with self.subTest(name):
                w = build(base + extra)
                r = reachable(w, "accepted", max_depth=1)
                self.assertEqual(r["answer"], "yes")
                self.assertEqual(r["basis"], "depends_on_assumptions")
                self.assertEqual(r["dependsOn"][0]["ref"], "entity.lead.approved")
                row = next(x for x in check_now(w)["constraints"] if x["constraint"] == "accepted_means_approved")
                self.assertIn("entity.lead.approved", [f["ref"] for f in row["facts"]])
                without = [e for e in base + extra if e["id"] != "c-approved"]
                self.assertEqual(reachable(build(without), "accepted", max_depth=1)["answer"], "not_within_depth")

    def test_a_dormant_writer_does_not_excuse_an_unrecorded_field(self) -> None:
        w = self._rule_world() + [
            {"kind": "rule", "id": "veto", "relation_type": "approves",
             "source_when": [["entity.{src}.vetoed", "eq", True]], "effects": [["entity.{dst}.blocked", "set", True]]},
            {"kind": "action", "id": "fast_track", "pre": [["entity.req.blocked", "missing"]],
             "effects": [["entity.req.fast", "set", True]]},
            {"kind": "goal", "id": "fast", "when": [["entity.req.fast", "eq", True]]},
            {"kind": "relation", "id": "r9", "source": "req", "target": "lead", "type": "escalates", "active": False},
            {"kind": "rule", "id": "auto_veto", "relation_type": "escalates",
             "effects": [["entity.{dst}.vetoed", "set", True]]},
        ]
        r = reachable(build(w), "fast", max_depth=1)
        vetoed = next(f for f in r["dependsOn"] if f["ref"] == "entity.lead.vetoed")
        self.assertEqual(vetoed["evidence"], "absent")
        self.assertEqual(r["basis"], "depends_on_assumptions")

    def _chain_world(self):
        return [
            {"kind": "entity", "id": "a", "type": "node"},
            {"kind": "entity", "id": "b", "type": "node"},
            {"kind": "entity", "id": "c", "type": "node"},
            {"kind": "relation", "id": "ab", "source": "a", "target": "b", "type": "feeds"},
            {"kind": "relation", "id": "bc", "source": "b", "target": "c", "type": "feeds"},
            claim("c-a", "entity.a.on", True, "observed", "status page shows a on"),
            {"kind": "rule", "id": "pass_on", "relation_type": "feeds",
             "source_when": [["entity.{src}.on", "eq", True]], "effects": [["entity.{dst}.on", "set", True]]},
            {"kind": "action", "id": "poke", "effects": [["var.poked", "set", True]]},
            {"kind": "goal", "id": "c_on", "when": [["entity.c.on", "eq", True], ["var.poked", "eq", True]]},
        ]

    def test_a_value_one_rule_feeds_another_is_derived_not_assumed(self) -> None:
        r = reachable(build(self._chain_world()), "c_on", max_depth=1)
        self.assertEqual(r["answer"], "yes")
        self.assertEqual(r["basis"], "observed")
        self.assertEqual([f["ref"] for f in r["dependsOn"]], ["entity.a.on"])
        self.assertEqual([d["ref"] for d in r["derived"]], ["entity.b.on", "entity.c.on"])

    def test_an_explicit_absence_test_counts_even_if_a_rule_fills_the_field(self) -> None:
        w = self._chain_world() + [
            {"kind": "rule", "id": "notice_gap", "relation_type": "feeds",
             "target_when": [["entity.{dst}.on", "missing"]], "effects": [["entity.{dst}.gap_seen", "set", True]]},
            {"kind": "goal", "id": "gap", "when": [["entity.b.gap_seen", "eq", True], ["var.poked", "eq", True]]},
        ]
        r = reachable(build(w), "gap", max_depth=1)
        self.assertEqual(r["answer"], "yes")
        b_on = next(f for f in r["dependsOn"] if f["ref"] == "entity.b.on")
        self.assertEqual(b_on["evidence"], "absent")
        self.assertEqual(r["basis"], "depends_on_assumptions")

    def test_conditions_of_a_rule_on_an_inactive_relation_are_not_facts(self) -> None:
        w = self._chain_world() + [
            claim("c-x", "entity.a.trusted", True, "assumed", "nobody checked"),
            {"kind": "relation", "id": "ca", "source": "c", "target": "a", "type": "backs", "active": False},
            {"kind": "rule", "id": "backfill", "relation_type": "backs",
             "target_when": [["entity.{dst}.trusted", "eq", True]], "effects": [["entity.{src}.on", "set", True]]},
        ]
        r = reachable(build(w), "c_on", max_depth=1)
        self.assertEqual(r["basis"], "observed")
        self.assertNotIn("entity.a.trusted", [f["ref"] for f in r["dependsOn"]])

    def _ready_world(self, evidence: str = "observed", settle: bool = True):
        return [
            {"kind": "entity", "id": "a", "type": "x"},
            {"kind": "entity", "id": "b", "type": "x"},
            {"kind": "relation", "id": "ab", "source": "a", "target": "b", "type": "feeds"},
            claim("c1", "entity.a.approved", True, evidence, "approval record"),
            {"kind": "rule", "id": "ready", "relation_type": "feeds", "settle": settle,
             "source_when": [["entity.{src}.approved", "eq", True]], "effects": [["entity.{dst}.ready", "set", True]]},
            {"kind": "action", "id": "deploy", "pre": [["entity.b.ready", "eq", True]],
             "effects": [["entity.b.deployed", "set", True]]},
            {"kind": "action", "id": "noop", "effects": [["var.n", "set", 1]]},
            {"kind": "action", "id": "revoke", "effects": [["entity.a.approved", "set", False]]},
            {"kind": "goal", "id": "deployed", "when": [["entity.b.deployed", "eq", True]]},
            {"kind": "goal", "id": "ready_after_revoke",
             "when": [["entity.b.ready", "eq", True], ["entity.a.approved", "eq", False]]},
        ]

    def test_a_settling_rule_may_not_accumulate(self) -> None:
        w = self._ready_world() + [
            {"kind": "rule", "id": "tally", "relation_type": "feeds", "settle": True,
             "effects": [["var.count", "add", 1]]},
            {"kind": "rule", "id": "odd", "relation_type": "feeds", "settle": "yes",
             "effects": [["var.flag", "set", True]]},
        ]
        store = Store(tempfile.mkdtemp())
        with self.assertRaises(WorldError) as ctx:
            store.append(store.create("t"), w)
        msg = " ".join(ctx.exception.errors)
        self.assertIn("may only assign", msg)
        self.assertIn("settle must be true or false", msg)

    def test_an_accumulating_settle_rule_is_refused_in_every_effect_form(self) -> None:
        # Effects may be written as [ref, op, value] or as objects; the refusal must not depend on it.
        bad = {"kind": "rule", "id": "tally", "relation_type": "feeds", "settle": True,
               "effects": [{"ref": "var.count", "op": "add", "value": 1}]}
        store = Store(tempfile.mkdtemp())
        h = store.append(store.create("t"), self._ready_world())
        with self.assertRaises(WorldError) as ctx:
            store.append(h, [bad])
        self.assertIn("may only assign", " ".join(ctx.exception.errors))
        with self.assertRaises(WorldError):           # a hand-edited ledger fails when built, not later
            build(self._ready_world() + [bad])

    def _overwrite_world(self):
        """A settling rule that disagrees with recorded values of a relation and of an entity."""
        return self._ready_world() + [
            claim("c-ready", "entity.b.ready", False, "observed", "status page says not ready"),
            claim("c-link", "rel.ab.checked", False, "observed", "link audit: not checked"),
            {"kind": "rule", "id": "check_link", "relation_type": "feeds", "settle": True,
             "source_when": [["entity.{src}.approved", "eq", True]], "effects": [["rel.{rel}.checked", "set", True]]},
        ]

    def test_start_overwrites_are_reported_by_every_answer(self) -> None:
        built = build(self._overwrite_world())
        expected = {("entity.b.ready", False, True), ("rel.ab.checked", False, True)}

        def refs(rows):
            return {(r["ref"], r["recorded"], r["derived"]) for r in rows}
        self.assertEqual(refs(reachable(built, "deployed", max_depth=1)["startOverwrites"]), expected)
        self.assertEqual(refs(check_now(built)["startOverwrites"]), expected)
        self.assertEqual(refs(simulate_summary(built, horizon=1)["startOverwrites"]), expected)
        self.assertEqual(refs(simulate_summary(built, horizon=1, concurrent=True)["startOverwrites"]), expected)
        self.assertEqual(refs(without_actor(built, "deployed", "ops", max_depth=1)["startOverwrites"]), expected)
        wi = what_if(self._overwrite_world(), [{"ref": "entity.a.approved", "value": False}], ["deployed"], max_depth=1)
        self.assertEqual(refs(wi["startOverwrites"]["before"]), expected)
        self.assertEqual(wi["startOverwrites"]["after"], [])      # approval withdrawn: the rules no longer fire

    def test_a_small_weight_change_at_the_start_is_seen_everywhere(self) -> None:
        # A settling rule moves a relation weight across a threshold by less than 1e-4.
        w = [
            {"kind": "entity", "id": "a", "type": "node"},
            {"kind": "entity", "id": "b", "type": "node"},
            {"kind": "relation", "id": "ab", "source": "a", "target": "b", "type": "feeds", "weight": 0.12341},
            {"kind": "rule", "id": "a_raise", "relation_type": "feeds", "settle": True,
             "effects": [["rel.{rel}.weight", "set", 0.12344]]},
            {"kind": "rule", "id": "b_flag", "relation_type": "feeds", "settle": True,
             "relation_when": [["rel.{rel}.weight", "gt", 0.12342]], "effects": [["entity.{dst}.flagged", "set", True]]},
            {"kind": "constraint", "id": "heavy", "when": [["rel.ab.weight", "gt", 0.12342]]},
            {"kind": "goal", "id": "flagged", "when": [["entity.b.flagged", "eq", True]]},
        ]
        built = build(w)
        overwrite = {"ref": "rel.ab.weight", "recorded": 0.12341, "derived": 0.12344}
        now = check_now(built)
        self.assertEqual(now["constraints"][0]["status"], "satisfied")
        self.assertIn(overwrite, now["startOverwrites"])
        r = reachable(built, "flagged", max_depth=1)
        self.assertEqual((r["answer"], r["plan"]["steps"]), ("yes", []))     # the dependent rule fired at the start
        self.assertIn(overwrite, r["startOverwrites"])
        self.assertIn(overwrite, simulate_summary(built, horizon=1)["startOverwrites"])

    def test_a_write_conflict_at_the_start_is_reported_by_every_answer(self) -> None:
        # The simulation must count the start conflict even when no later step has one.
        w = self._ready_world() + [
            {"kind": "rule", "id": "r_false", "relation_type": "feeds", "settle": True,
             "source_when": [["clock.tick", "eq", 0]],
             "effects": [["rel.{rel}.checked", "set", False]]},
            {"kind": "rule", "id": "r_true", "relation_type": "feeds", "settle": True,
             "source_when": [["clock.tick", "eq", 0]],
             "effects": [["rel.{rel}.checked", "set", True]]},
        ]
        built = build(w)
        for name, res in (("reachable", reachable(built, "deployed", max_depth=1)),
                          ("check_now", check_now(built)),
                          ("simulate", simulate_summary(built, horizon=1)),
                          ("concurrent", simulate_summary(built, horizon=1, concurrent=True)),
                          ("without", without_actor(built, "deployed", "ops", max_depth=1))):
            with self.subTest(name):
                self.assertEqual([c["ref"] for c in res["startWriteConflicts"]], ["rel.ab.checked"])
                self.assertTrue(res["dependsOnRuleOrder"])
                if name in ("simulate", "concurrent"):
                    self.assertGreater(res["branchCount"], 0)
                    self.assertEqual(res["branchesWithWriteConflicts"], res["branchCount"])
        r = reachable(built, "deployed", max_depth=1)
        self.assertTrue(any("rule ids" in n for n in r["notes"]))
        wi = what_if(w, [{"ref": "entity.a.approved", "value": True}], ["deployed"], max_depth=1)
        self.assertEqual(len(wi["startWriteConflicts"]["before"]), 1)

    def test_start_conflicts_are_judged_on_the_values_written(self) -> None:
        base = self._ready_world() + [claim("c-one", "var.one", 1, "observed", "config")]
        same_value = base + [
            {"kind": "rule", "id": "r_set", "relation_type": "feeds", "settle": True, "effects": [["var.out", "set", 1]]},
            {"kind": "rule", "id": "r_ref", "relation_type": "feeds", "settle": True,
             "effects": [["var.out", "set_ref", "var.one"]]},
        ]
        self.assertNotIn("startWriteConflicts", check_now(build(same_value)))
        # The same copy expression, after each rule set its own source: out is written 1, then 2.
        same_expression = base + [
            {"kind": "rule", "id": "r1", "relation_type": "feeds", "settle": True,
             "effects": [["var.src", "set", 1], ["var.out", "set_ref", "var.src"]]},
            {"kind": "rule", "id": "r2", "relation_type": "feeds", "settle": True,
             "effects": [["var.src", "set", 2], ["var.out", "set_ref", "var.src"]]},
        ]
        refs = {c["ref"] for c in check_now(build(same_expression))["startWriteConflicts"]}
        self.assertEqual(refs, {"var.src", "var.out"})

    def test_an_order_sensitive_max_at_the_start_is_a_conflict_whatever_the_rule_ids(self) -> None:
        # One settling rule raises the source, another takes the maximum of it: which runs first
        # decides out (1 or 2), and with it a constraint out > 1.5.
        for raiser in ("a_raise", "z_raise"):
            w = self._ready_world() + [
                claim("c-src", "var.src", 1, "observed", "config"),
                claim("c-out", "var.out", 0, "observed", "config"),
                {"kind": "rule", "id": raiser, "relation_type": "feeds", "settle": True,
                 "effects": [["var.src", "set", 2]]},
                {"kind": "rule", "id": "m_read", "relation_type": "feeds", "settle": True,
                 "effects": [["var.out", "max_ref", "var.src"]]},
                {"kind": "constraint", "id": "high", "when": [["var.out", "gt", 1.5]]},
            ]
            with self.subTest(raiser=raiser):
                self.assertIn("var.out", [c["ref"] for c in check_now(build(w))["startWriteConflicts"]])

    def test_a_settling_rule_that_contradicts_the_record_is_reported(self) -> None:
        w = self._ready_world() + [
            claim("c-ready", "entity.b.ready", False, "observed", "status page says not ready"),
        ]
        built = build(w)
        r = reachable(built, "deployed", max_depth=1)
        self.assertEqual(r["answer"], "yes")              # the standing rule wins, and that is said
        self.assertEqual(r["startOverwrites"], [{"ref": "entity.b.ready", "recorded": False, "derived": True}])
        self.assertTrue(any("settle" in n for n in r["notes"]))
        self.assertEqual(check_now(built)["startOverwrites"], r["startOverwrites"])
        self.assertNotIn("startOverwrites", reachable(build(self._ready_world()), "deployed", max_depth=1))

    def test_a_reaction_rule_needs_a_step_before_its_value_appears(self) -> None:
        w = build(self._ready_world(settle=False))
        self.assertEqual(reachable(w, "deployed", max_depth=1)["answer"], "not_within_depth")
        two = reachable(w, "deployed", max_depth=2)
        self.assertEqual([s["action"] for s in two["plan"]["steps"]][-1], "deploy")
        self.assertEqual(len(two["plan"]["steps"]), 2)
        sim = simulate_summary(w, horizon=1, goals=["deployed"])
        self.assertEqual(sim["goals"][0]["branches"]["true"], 0)      # the simulator agrees

    def test_the_first_step_sees_what_rules_derive_from_the_start(self) -> None:
        w = build(self._ready_world())
        r = reachable(w, "deployed", max_depth=1)
        self.assertEqual(r["answer"], "yes")
        self.assertEqual([s["action"] for s in r["plan"]["steps"]], ["deploy"])
        self.assertEqual(r["basis"], "observed")
        sim = simulate_summary(w, horizon=1, goals=["deployed"])
        self.assertGreater(sim["goals"][0]["branches"]["true"], 0)

    def test_a_fact_rules_used_at_the_start_counts_after_it_is_overwritten(self) -> None:
        r = reachable(build(self._ready_world("assumed")), "ready_after_revoke", max_depth=1)
        self.assertEqual(r["answer"], "yes")
        self.assertEqual([s["action"] for s in r["plan"]["steps"]], ["revoke"])
        self.assertEqual(r["basis"], "depends_on_assumptions")
        self.assertEqual(r["dependsOn"][0]["ref"], "entity.a.approved")

    def test_budget_cut_is_undetermined(self) -> None:
        r = reachable(build(migration_world()), "migrated", max_states=1)
        self.assertEqual(r["answer"], "undetermined")
        self.assertFalse(r["dependsOnRuleOrder"])

    def test_budget_cut_keeps_observed_order_conflicts(self) -> None:
        entries = rule_order_world()
        built = build(entries)
        answer = reachable(built, "shipped", max_depth=2, max_states=1)
        self.assertEqual(answer["answer"], "undetermined")
        self.assertTrue(answer["search"]["truncated"])
        self.assertEqual(answer["search"]["writeConflictSteps"], 1)
        self.assertTrue(answer["dependsOnRuleOrder"])
        without = without_actor(built, "shipped", "worker", max_depth=2, max_states=1)
        self.assertTrue(without["dependsOnRuleOrder"])
        self.assertFalse(without["withoutActor"]["dependsOnRuleOrder"])
        changed = what_if(entries, [{"ref": "var.marker", "value": False}], ["shipped"], max_depth=2, max_states=1)
        self.assertTrue(changed["dependsOnRuleOrder"])

    def test_plan_conflicts_keep_the_writers_and_verification_status(self) -> None:
        entries = rule_order_world()
        first_rule = next(e for e in entries if e["id"] == "a_rule")
        first_rule["effects"].insert(0, ["var.permit", "set", True])
        built = build(entries)
        for budget, verified in ((20_000, True), (1, False)):
            with self.subTest(verified=verified), patch("abacist.core._ORDER_CHECK_BUDGET", budget):
                answer = reachable(built, "shipped", max_depth=2)
                self.assertEqual(answer["answer"], "yes")
                self.assertTrue(answer["dependsOnRuleOrder"])
                conflict, = answer["planWriteConflicts"]
                self.assertEqual((conflict["step"], conflict["hop"], conflict["ref"]), (1, 1, "var.permit"))
                self.assertIs(conflict["orderVerified"], verified)
                self.assertEqual([(w["ruleId"], w["wrote"]) for w in conflict["writers"]],
                                 [("a_rule", True), ("a_rule", False), ("z_rule", True)])
                changed = what_if(entries, [{"ref": "var.marker", "value": False}], ["shipped"], max_depth=2)
                self.assertEqual(changed["goals"][0]["after"]["planWriteConflicts"], [conflict])

    def test_strict_search_reports_rule_conflicts_and_missing_facts_separately(self) -> None:
        entries = rule_order_world()
        answer = reachable(build(entries), "shipped", max_depth=2, require_proven=True)
        self.assertTrue(answer["dependsOnRuleOrder"])
        self.assertIn("rule_order_dependent", answer["gaps"]["codes"])
        self.assertNotIn("hard_constraint_pending_facts", answer["gaps"]["codes"])

        entries += [{"kind": "constraint", "id": "ticket", "when": [["var.ticket", "eq", True]]}]
        pending = reachable(build(entries), "shipped", max_depth=2, require_proven=True)
        self.assertIn("rule_order_dependent", pending["gaps"]["codes"])
        self.assertIn("hard_constraint_pending_facts", pending["gaps"]["codes"])

    def test_simulation_flags_conflicts_it_observed_before_pruning(self) -> None:
        entries = rule_order_world()
        next(e for e in entries if e["id"] == "a_marker")["actor"] = "worker"
        built = build(entries)
        for concurrent in (False, True):
            with self.subTest(concurrent=concurrent):
                result = simulate_summary(built, horizon=1, concurrent=concurrent, max_branches=1)
                self.assertGreater(result["truncatedBranches"], 0)
                self.assertEqual(result["branchesWithWriteConflicts"], 0)
                self.assertTrue(result["dependsOnRuleOrder"])


class TestSearchGuard(unittest.TestCase):
    """Every phase of a search passes checkpoints, so a cancelled search stops promptly.

    Counted rather than timed: a phase without checkpoints shows up as too few calls.
    """

    @staticmethod
    def _world():
        e = []
        for i in range(4):
            e.append(claim(f"c{i}", f"var.v{i}", 0, "observed", "start"))
            e += [{"kind": "action", "id": f"v{i}_to_{j}", "actor": f"a{i}", "effects": [[f"var.v{i}", "set", j]],
                   "repeatable": True} for j in (1, 2)]
        return build(e)

    @staticmethod
    def _count(fn):
        calls = [0]

        def guard(n):
            calls[0] += 1
        with search_guard(guard):
            out = fn()
        return calls[0], out

    def test_simulations_check_in_once_per_branch_they_return(self) -> None:
        import sys
        from abacist.queries import _now
        w = self._world()
        for name, run in (("simulate", lambda: simulate(_now(w), w.actions, w.rules, w.constraints, horizon=2,
                                                          memoize_states=True)),
                          ("simulate_concurrent", lambda: simulate_concurrent(_now(w), w.actions, w.rules,
                                                                              w.constraints, horizon=2))):
            with self.subTest(name):
                own = [0]

                def guard(n):
                    # Count only checkpoints in the simulation function itself (frame 2 is the
                    # caller of `_checkpoint`), not those in the joint-step enumeration it calls.
                    if sys._getframe(2).f_code.co_name == name:
                        own[0] += 1
                with search_guard(guard):
                    sim = run()
                self.assertGreater(sim["branchCount"], 10)
                self.assertGreaterEqual(own[0], sim["branchCount"])

    def test_the_goal_summary_of_simulate_checks_in_per_branch_and_goal(self) -> None:
        from abacist.queries import _now
        w = self._world()
        goals = [{"id": f"g{i}", "when": [["var.v0", "eq", i % 3]]} for i in range(5)]
        core_calls, sim = self._count(lambda: simulate(_now(w), w.actions, w.rules, w.constraints, horizon=2,
                                                       max_branches=2048, memoize_states=True))
        total, _ = self._count(lambda: simulate_summary(w, horizon=2, goals=goals))
        self.assertGreaterEqual(total - core_calls, sim["branchCount"] * len(goals))

        def stop_after_simulation(n, seen=[0]):  # noqa: B006 - a counter shared across calls
            seen[0] += 1
            if seen[0] > core_calls:
                raise SearchCancelled("cancelled")
        with search_guard(stop_after_simulation):
            with self.assertRaises(SearchCancelled):
                simulate_summary(w, horizon=2, goals=goals)


class TestValidation(unittest.TestCase):
    def test_claims_need_evidence_and_a_source(self) -> None:
        store = Store(tempfile.mkdtemp())
        h = store.create("t")
        with self.assertRaises(WorldError) as ctx:
            store.append(h, [{"kind": "claim", "id": "c", "ref": "var.x", "value": 1, "evidence": "probably", "source": ""}])
        msg = " ".join(ctx.exception.errors)
        self.assertIn("evidence", msg)
        self.assertIn("source", msg)

    def test_a_rejected_batch_changes_nothing(self) -> None:
        store = Store(tempfile.mkdtemp())
        h = store.create("t")
        with self.assertRaises(WorldError):
            store.append(h, [claim("ok", "var.x", 1), {"kind": "goal", "id": "g", "when": []}])
        self.assertEqual(store.load(h)[2], [])


class TestStore(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.store = Store(self.dir)

    def test_handles_revisions_and_stale_writes(self) -> None:
        h0 = self.store.create("Release plan")
        h1 = self.store.append(h0, migration_world()[:3])
        self.assertNotEqual(h0, h1)
        with self.assertRaises(StaleRevision):
            self.store.append(h0, [claim("late", "var.y", 1)])
        h2 = self.store.append(h1, [claim("c", "var.y", 1)])
        self.assertEqual(len(self.store.load(h1)[2]), 3)
        self.assertEqual(len(self.store.load(h2)[2]), 4)
        self.assertEqual(self.store.load(h2.split("@")[0])[1][:16], h2.split("@")[1])

    def test_same_entries_give_the_same_revision_in_another_store(self) -> None:
        other = Store(tempfile.mkdtemp())
        a = self.store.append(self.store.create("x", world_id="same"), migration_world())
        b = other.append(other.create("y", world_id="same"), migration_world())
        self.assertEqual(a, b)

    def test_hand_edited_file_is_detected(self) -> None:
        h = self.store.append(self.store.create("t", world_id="edit-me"), [claim("c", "var.x", 1)])
        p = self.dir / "edit-me.jsonl"
        lines = p.read_text(encoding="utf-8").splitlines()
        row = json.loads(lines[1])
        row["entry"]["value"] = 2
        lines[1] = json.dumps(row)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.store.load(h)


if __name__ == "__main__":
    unittest.main()
