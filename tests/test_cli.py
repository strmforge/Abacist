"""The `abacist` command line: the MCP operations without MCP, printing JSON."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from abacist.cli import main
from abacist.store import Store
from test_concurrent_evidence import parallel_release_world
from test_ledger import migration_world

SRC = str(Path(__file__).resolve().parents[1] / "src")


def cli(*argv: str, stdin: str = "") -> tuple[int, object]:
    out = io.StringIO()
    old = sys.stdin
    sys.stdin = io.StringIO(stdin)
    try:
        with contextlib.redirect_stdout(out):
            code = main(list(argv))
    finally:
        sys.stdin = old
    text = out.getvalue()
    try:
        return code, json.loads(text)
    except json.JSONDecodeError:
        return code, text


def counters(k: int = 12) -> list[dict]:
    e = []
    for v in "xyz":
        e.append({"kind": "claim", "id": f"c{v}", "ref": f"var.{v}", "value": 0, "evidence": "observed", "source": "s"})
        e.append({"kind": "action", "id": f"{v}_up", "pre": [[f"var.{v}", "lt", k]], "effects": [[f"var.{v}", "add", 1]],
                  "repeatable": True})
        e.append({"kind": "action", "id": f"{v}_down", "pre": [[f"var.{v}", "gt", 0]],
                  "effects": [[f"var.{v}", "add", -1]], "repeatable": True})
    e.append({"kind": "goal", "id": "never", "when": [["var.x", "eq", -1]]})
    return e


class TestCli(unittest.TestCase):
    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()

    def new(self, entries: list[dict]) -> str:
        code, made = cli("--root", self.root, "new", "t")
        self.assertEqual(code, 0)
        code, rec = cli("--root", self.root, "record", made["world"], stdin=json.dumps(entries))
        self.assertEqual(code, 0, rec)
        return rec["world"]

    def test_record_and_ask_like_the_mcp_tools(self) -> None:
        h = self.new(migration_world())
        code, ans = cli("--root", self.root, "ask", h, "migrated")
        self.assertEqual(code, 0)
        self.assertEqual((ans["answer"], ans["basis"]), ("yes", "depends_on_reports"))
        self.assertEqual(ans["dependsOn"][0]["ref"], "entity.worker.max_schema")
        code, adhoc = cli("--root", self.root, "ask", h, "--when", '[["entity.db.schema", "eq", 2]]')
        self.assertEqual((code, adhoc["answer"]), (0, "yes"))
        changes = Path(self.root, "changes.json")
        changes.write_text(json.dumps([{"ref": "entity.worker.max_schema", "value": 2}]), encoding="utf-8")
        code, wi = cli("--root", self.root, "what-if", h, "--changes", f"@{changes}", "--goals", '["migrated"]')
        self.assertEqual((code, wi["goals"][0]["after"]["basis"]), (0, "hypothetical"))
        code, chk = cli("--root", self.root, "check", h)
        self.assertEqual(chk["constraints"][0]["status"], "satisfied")
        code, sim = cli("--root", self.root, "simulate", h, "--horizon", "2")
        self.assertTrue(sim["complete"])
        code, shown = cli("--root", self.root, "show", h, "--section", "claims", "--prefix", "entity.worker")
        self.assertEqual([f["ref"] for f in shown["facts"]], ["entity.worker.max_schema"])
        code, listed = cli("--root", self.root, "list")
        self.assertEqual(len(listed["worlds"]), 1)

    def test_refusals_come_back_as_json_with_status_1(self) -> None:
        h = self.new(migration_world())
        stale = h.split("@")[0] + "@e17a6b1901f681e5"
        for argv, stdin, needle in (
            (("record", stale), json.dumps([{"kind": "claim", "id": "x", "ref": "var.x", "value": 1,
                                             "evidence": "observed", "source": "t"}]), "revision"),
            (("record", h), json.dumps([{"kind": "claim", "id": "y", "ref": "var.y", "value": 1,
                                         "evidence": "probably", "source": ""}]), "evidence"),
            (("record", h), "not json", "not valid JSON"),
            (("ask", h, "nosuchgoal"), "", "no goal"),
            (("ask", h), "", "goal id or --when"),
            (("ask-concurrent", h, "migrated", "--max-joint-steps", "0"), "", "max_joint_steps"),
            (("what-if", h, "--changes", "[1]", "--goals", "[]"), "", "each change"),
        ):
            with self.subTest(argv=argv):
                code, out = cli("--root", self.root, *argv, stdin=stdin)
                self.assertEqual(code, 1)
                self.assertIn(needle, out["error"])

    def test_shortened_id_reports_ambiguity(self) -> None:
        store = Store(self.root)
        first = store.create("Release", world_id="release-a1b2c3")
        second = store.create("Release", world_id="release-a1b2c4")
        store.create("Release candidate", world_id="release-candidate-a1b2c3")
        shortened = f"release-a1b2c@{first.split('@')[1]}"
        code, result = cli("--root", self.root, "show", shortened)
        self.assertEqual(code, 1)
        self.assertIn("complete world handle (id@revision)", result["error"])
        self.assertIn("Multiple worlds", result["error"])
        self.assertIn(first, result["error"])
        self.assertIn(second, result["error"])
        self.assertNotIn("release-candidate-", result["error"])

    def test_inline_json_matches_file_and_stdin_from_same_revision(self) -> None:
        world = self.new(migration_world())
        entry = {"kind": "claim", "id": "handoff", "ref": "var.ready", "value": True,
                 "evidence": "observed", "source": '校验输出 "通过"'}
        literal = json.dumps([entry], ensure_ascii=False)
        with tempfile.TemporaryDirectory() as scratch:
            entries_file = Path(scratch, "evidence.json")
            entries_file.write_text(literal, encoding="utf-8")
            results = []
            for name, args, stdin in (
                ("file", (str(entries_file),), ""),
                ("inline", ("--entries-json", literal), ""),
                ("stdin", ("-",), literal),
            ):
                with self.subTest(source=name):
                    root = shutil.copytree(self.root, Path(scratch, name))
                    code, result = cli("--root", str(root), "record", world, *args, stdin=stdin)
                    self.assertEqual(code, 0, result)
                    code, shown = cli("--root", str(root), "show", result["world"], "--section", "entries")
                    self.assertEqual(code, 0)
                    self.assertEqual(shown["entries"][-1], entry)
                    results.append(result)
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[0], results[2])

    def test_record_rejects_multiple_sources(self) -> None:
        world = self.new(migration_world())
        for args in (("entries.json", "--entries-json", "[]"),
                     ("-", "--entries-json", "[]"),
                     ("entries.json", "-"),
                     ("entries.json", "-", "--entries-json", "[]")):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as exc:
                    cli("--root", self.root, "record", world, *args)
                self.assertEqual(exc.exception.code, 2)
                self.assertRegex(stderr.getvalue(), r"not allowed with|unrecognized arguments")
        self.assertEqual(Store(self.root).list()[0]["world"], world)

    def test_record_inline_requires_a_literal_json_list(self) -> None:
        world = self.new(migration_world())
        for text, message in (("@entries.json", "not valid JSON"), ("{}", "list of objects")):
            with self.subTest(text=text):
                code, result = cli("--root", self.root, "record", world, "--entries-json", text)
                self.assertEqual(code, 1)
                self.assertIn(message, result["error"])
        self.assertEqual(Store(self.root).list()[0]["world"], world)

    def test_concurrent_search_distinguishes_the_two_budget_limits(self) -> None:
        h = self.new(parallel_release_world())
        command = ("--root", self.root, "ask-concurrent", h, "deployed", "--max-ticks", "2")
        code, proven = cli(*command)
        self.assertEqual((code, proven["minTicks"], proven["minProvenTicks"]), (0, 1, 2))
        self.assertFalse(proven["search"]["truncated"])
        code, joint_cut = cli(*command, "--max-joint-steps", "1")
        self.assertEqual((code, joint_cut["answer"]), (0, "undetermined"))
        self.assertEqual(joint_cut["reachabilityStatus"], "undetermined_truncated")
        self.assertTrue(joint_cut["search"]["jointStepEnumerationTruncated"])
        self.assertFalse(joint_cut["search"]["stateBudgetTruncated"])
        code, state_cut = cli(*command, "--max-states", "1")
        self.assertEqual((code, state_cut["minTicks"], state_cut["minProvenTicks"]), (0, 1, None))
        self.assertTrue(state_cut["search"]["stateBudgetTruncated"])
        self.assertFalse(state_cut["search"]["jointStepEnumerationTruncated"])

    def test_max_seconds_stops_a_long_search(self) -> None:
        h = self.new(counters())
        t0 = time.monotonic()
        code, out = cli("--root", self.root, "ask", h, "never", "--max-depth", "50", "--max-states", "2000000",
                        "--max-seconds", "0.3")
        self.assertLess(time.monotonic() - t0, 5)
        self.assertEqual(code, 3)
        self.assertTrue(out["stopped"])

    def test_guide_prints_text(self) -> None:
        code, text = cli("guide", "abacist-basics")
        self.assertEqual(code, 0)
        self.assertIn("repeatable", text)

    def test_runs_as_a_program_with_ascii_json(self) -> None:
        env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""))
        made = subprocess.run([sys.executable, "-m", "abacist.cli", "--root", self.root, "new", "t"],
                              capture_output=True, env=env, check=True)
        self.assertTrue(made.stdout.isascii())
        self.assertIn("world", json.loads(made.stdout))
        bad = subprocess.run([sys.executable, "-m", "abacist.cli", "--root", self.root, "ask", "nope@00"],
                             capture_output=True, env=env)
        self.assertEqual(bad.returncode, 1)
        self.assertIn("error", json.loads(bad.stdout))


if __name__ == "__main__":
    unittest.main()
