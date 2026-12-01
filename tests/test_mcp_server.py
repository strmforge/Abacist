"""The MCP server, driven in-process through the official SDK client (skipped without `mcp`)."""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from mcp import Client, StdioServerParameters
except ImportError:  # pragma: no cover - optional dependency
    Client = None

from test_concurrent_evidence import parallel_release_world
from test_ledger import migration_world

if Client is not None:
    from abacist.mcp_server import GetSkillParams, ListSkillsParams, SKILLS_ID, SkillsExtension, create_server, load_skills
    from abacist.store import Store


def run(coro):
    return asyncio.run(coro)


def payload(result) -> dict:
    if result.structured_content is not None:
        sc = result.structured_content
        return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
    return json.loads(result.content[0].text)


@unittest.skipIf(Client is None, "mcp SDK not installed")
class TestServer(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_server(Store(tempfile.mkdtemp()))

    def test_tools_are_listed_with_plain_english_descriptions(self) -> None:
        async def go():
            async with Client(self.server) as c:
                return (await c.list_tools()).tools
        tools = run(go())
        names = {t.name for t in tools}
        self.assertEqual({"world_new", "world_record", "ask_reachable", "ask_concurrent", "ask_what_if", "ask_without",
                          "check_constraints", "simulate", "world_show", "world_list", "abacist_guide", "job_status",
                          "job_cancel"}, names)
        concurrent = next(t for t in tools if t.name == "ask_concurrent")
        self.assertTrue({"max_joint_steps", "wait_seconds"} <= concurrent.input_schema["properties"].keys())
        non_ascii = re.compile("[^" + chr(0) + "-" + chr(127) + "]")
        for t in tools:
            self.assertFalse(non_ascii.search(t.description or ""), t.name)

    def test_record_ask_and_refuse_a_stale_write(self) -> None:
        async def go():
            async with Client(self.server) as c:
                h0 = payload(await c.call_tool("world_new", {"title": "release"}))["world"]
                rec = payload(await c.call_tool("world_record", {"world": h0, "entries": migration_world()}))
                stale = await c.call_tool("world_record", {"world": h0, "entries": [
                    {"kind": "claim", "id": "x", "ref": "var.x", "value": 1, "evidence": "observed", "source": "t"}]})
                ans = payload(await c.call_tool("ask_reachable", {"world": rec["world"], "goal": "migrated"}))
                wo = payload(await c.call_tool("ask_without", {"world": rec["world"], "goal": "migrated", "actor": "dba"}))
                return rec, stale, ans, wo
        rec, stale, ans, wo = run(go())
        self.assertEqual(rec["contested"], [])
        self.assertTrue(stale.is_error)
        self.assertIn("revision", stale.content[0].text)
        self.assertEqual(ans["answer"], "yes")
        self.assertEqual(ans["basis"], "depends_on_reports")
        self.assertEqual(ans["world"], rec["world"])
        self.assertFalse(wo["independentOfActor"])

    def test_bad_entries_come_back_as_tool_errors(self) -> None:
        async def go():
            async with Client(self.server) as c:
                h0 = payload(await c.call_tool("world_new", {"title": "t"}))["world"]
                return await c.call_tool("world_record", {"world": h0, "entries": [
                    {"kind": "claim", "id": "x", "ref": "var.x", "value": 1, "evidence": "maybe", "source": ""}]})
        res = run(go())
        self.assertTrue(res.is_error)
        self.assertIn("evidence", res.content[0].text)

    def test_skills_are_served_as_resources_and_by_the_guide_tool(self) -> None:
        async def go():
            async with Client(self.server) as c:
                res = (await c.list_resources()).resources
                text = (await c.read_resource("skill://abacist-basics/SKILL.md")).contents[0].text
                index = (await c.call_tool("abacist_guide", {"topic": "index"})).content[0].text
                caps = c.server_capabilities
                return res, text, index, caps
        res, text, index, caps = run(go())
        uris = {str(r.uri) for r in res}
        self.assertIn("skill://abacist-basics/SKILL.md", uris)
        self.assertTrue(text.startswith("---\nname: abacist-basics"))
        self.assertIn("abacist-code-changes", index)
        self.assertIn(SKILLS_ID, (caps.extensions or {}))


@unittest.skipIf(Client is None, "mcp SDK not installed")
class TestStdio(unittest.TestCase):
    def test_concurrent_tool_matches_cli_on_the_same_revision(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            source_env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
            server = StdioServerParameters(command=sys.executable, args=["-B", "-m", "abacist.mcp_server", "--root", root],
                                           env=source_env)

            async def go():
                async with Client(server, read_timeout_seconds=10) as c:
                    h0 = payload(await c.call_tool("world_new", {"title": "parallel release"}))["world"]
                    rec = payload(await c.call_tool("world_record", {"world": h0, "entries": parallel_release_world()}))
                    return payload(await c.call_tool("ask_concurrent", {"world": rec["world"], "goal": "deployed",
                                                                        "max_ticks": 2, "max_joint_steps": 3}))

            mcp_answer = run(go())
            cli = subprocess.run([sys.executable, "-B", "-m", "abacist.cli", "--root", root,
                                  "ask-concurrent", mcp_answer["world"], "deployed", "--max-ticks", "2",
                                  "--max-joint-steps", "3"], capture_output=True, check=True, timeout=10,
                                 env={**os.environ, **source_env})
        self.assertEqual(json.loads(cli.stdout), mcp_answer)
        self.assertEqual((mcp_answer["minTicks"], mcp_answer["minProvenTicks"]), (1, 2))


@unittest.skipIf(Client is None, "mcp SDK not installed")
class TestSkillsExtension(unittest.TestCase):
    def test_listing_matches_the_spec_shape(self) -> None:
        ext = SkillsExtension(load_skills())
        listing = run(ext._list(None, ListSkillsParams()))
        self.assertEqual(listing["resultType"], "complete")
        self.assertIn("ttlMs", listing)
        names = []
        for s in listing["skills"]:
            name = s["frontmatter"]["name"]
            names.append(name)
            self.assertRegex(name, r"^[a-z0-9]+(-[a-z0-9]+)*$")
            self.assertLessEqual(len(name), 64)
            self.assertLessEqual(len(s["frontmatter"]["description"]), 1024)
            self.assertEqual(s["uri"], f"skill://{name}/SKILL.md")
            self.assertIn(s["uri"], [r["uri"] for r in s["resources"]])
            for r in s["resources"]:
                self.assertRegex(r["digest"], r"^sha256:[0-9a-f]{64}$")
        self.assertEqual(sorted(names), ["abacist-basics", "abacist-code-changes", "abacist-decisions",
                                         "abacist-story-threads"])
        got = run(ext._get(None, GetSkillParams(uri="skill://abacist-decisions/SKILL.md")))
        self.assertEqual(got["skill"]["frontmatter"]["name"], "abacist-decisions")
        with self.assertRaises(Exception):
            run(ext._get(None, GetSkillParams(uri="skill://nope/SKILL.md")))


if __name__ == "__main__":
    unittest.main()
