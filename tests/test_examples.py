"""The examples are regression problems: their answers must not drift."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main()


class TestExamples(unittest.TestCase):
    def test_release_migration(self) -> None:
        out = load("release_migration")
        self.assertEqual(out["answer"], "yes")
        self.assertEqual(out["plan"][-1], "migrate")
        self.assertEqual(out["basis"], "depends_on_reports")
        self.assertEqual(out["weakestFact"]["ref"], "entity.worker.max_schema")
        self.assertEqual(out["withConflictingSources"]["answer"], "yes_if_facts")

    def test_story_threads(self) -> None:
        out = load("story_threads")
        self.assertEqual(out["answer"], "yes")
        self.assertEqual(out["basis"], "observed")
        self.assertEqual(len(out["shortestPlan"]), 3)
        self.assertTrue(out["happensWithoutHero"])
        self.assertEqual(out["ifTheCourierBelievedTheWrongRoute"], "not_within_depth")

    def test_decision_unknown(self) -> None:
        out = load("decision_unknown")
        self.assertEqual(out["answerNow"], "yes_if_facts")
        self.assertEqual(out["worthFindingOut"], {"var.regression": True, "var.changelog_reviewed": False})

    @unittest.skipUnless(importlib.util.find_spec("mcp") is not None, "mcp SDK not installed")
    def test_mcp_cli_handoff(self) -> None:
        out = load("mcp_cli_handoff")
        self.assertEqual(out["before"]["answer"], "not_within_depth")
        self.assertEqual(out["after"]["answer"], "yes")
        self.assertEqual(out["after"]["basis"], "observed")
        self.assertEqual(out["after"]["minProvenTicks"], 1)
        self.assertEqual(out["after"]["plan"], ["replay_offline"])
        self.assertEqual(out["decisiveFact"]["ref"], "var.cli_can_replay")


if __name__ == "__main__":
    unittest.main()
