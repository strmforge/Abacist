"""The MCP server, driven in-process through the official SDK client (skipped without `mcp`)."""
from __future__ import annotations

import asyncio
import hashlib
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


class TestMcpLaunchers(unittest.TestCase):
    def test_missing_sdk_prints_the_install_command(self) -> None:
        without_sdk = "import runpy, sys; sys.modules['mcp'] = sys.modules['mcp_types'] = None; "
        for entry in ("from abacist._mcp_cli import main; main()",
                      "runpy.run_module('abacist.mcp_server', run_name='__main__')"):
            with self.subTest(entry=entry):
                result = subprocess.run([sys.executable, "-B", "-c", without_sdk + entry],
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, "")
                self.assertIn('pip install "abacist[mcp]"', result.stderr)
                self.assertNotIn("Traceback", result.stderr)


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
                          "job_cancel", "world_check_anchors"}, names)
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
    def test_anchor_checks_match_cli_on_the_same_revision(self) -> None:
        source_env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
        env = {**os.environ, **source_env}
        with tempfile.TemporaryDirectory() as tmp:
            base, root = Path(tmp) / "sources", Path(tmp) / "worlds"
            base.mkdir()
            (base / "note.txt").write_bytes(b"header\r\nready\r\n")
            digest = hashlib.sha256(b"ready\n").hexdigest()
            server = StdioServerParameters(command=sys.executable, args=["-B", "-m", "abacist.mcp_server",
                                                                        "--root", str(root), "--anchor-root", str(base)],
                                           env=source_env)
            command = [sys.executable, "-B", "-m", "abacist.cli", "--root", str(root), "check-anchors"]
            entries = [{"kind": "claim", "id": "c1", "ref": "var.ready", "value": True, "evidence": "observed",
                        "source": "readiness log", "anchors": [{"path": "note.txt", "lines": [2, 2], "sha256": digest},
                                                              {"path": "missing.txt"}]}]

            async def go():
                async with Client(server, read_timeout_seconds=10) as c:
                    empty = payload(await c.call_tool("world_new", {"title": "source checks"}))["world"]
                    handle = payload(await c.call_tool("world_record", {"world": empty, "entries": entries}))["world"]
                    listed = (await c.list_tools()).tools
                    self.assertEqual(len(listed), 14)
                    mcp = await c.call_tool("world_check_anchors", {"world": handle, "base_dir": str(base)})
                    self.assertFalse(mcp.is_error)
                    cli = subprocess.run([*command, handle, "--base-dir", str(base)], env=env, capture_output=True,
                                         check=True, timeout=10)
                    self.assertEqual(json.loads(cli.stdout), mcp.structured_content)
                    self.assertEqual(mcp.structured_content, {"world": handle, "checks": [
                        {"claim": "c1", "path": "note.txt", "lines": [2, 2], "status": "unchanged", "actualSha256": digest},
                        {"claim": "c1", "path": "missing.txt", "status": "missing"},
                    ]})
                    missing_base = str(base / "missing")
                    mcp = await c.call_tool("world_check_anchors", {"world": handle, "base_dir": missing_base})
                    cli = subprocess.run([*command, handle, "--base-dir", missing_base], env=env, capture_output=True,
                                         timeout=10)
                    self.assertTrue(mcp.is_error)
                    self.assertEqual(cli.returncode, 1)
                    self.assertEqual(json.loads(cli.stdout)["error"], "base_dir must name an existing directory")
                    self.assertIn("inside an allowed --anchor-root", mcp.content[0].text)

            run(go())

    def test_anchor_checks_require_and_enforce_resolved_roots(self) -> None:
        source_env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            root = folder / "worlds"
            first = folder / "sources"
            nested = first / "nested"
            second = folder / "second"
            outside = folder / "sources-other"
            for directory in (nested, second, outside):
                directory.mkdir(parents=True)
                (directory / "note.txt").write_bytes(b"ready\n")

            second_alias = folder / "second-alias"
            escape = first / "linked"
            for alias, target in ((second_alias, second), (escape, outside)):
                if os.name == "nt":
                    from _winapi import CreateJunction
                    CreateJunction(str(target), str(alias))
                else:
                    alias.symlink_to(target, target_is_directory=True)
            self.assertTrue((escape / "note.txt").is_file())

            args = ["-B", "-m", "abacist.mcp_server", "--root", str(root)]
            default = StdioServerParameters(command=sys.executable, args=args, env=source_env)
            configured = StdioServerParameters(command=sys.executable, env=source_env,
                                               args=[*args, "--anchor-root", str(first),
                                                     "--anchor-root", str(second_alias)])
            digest = hashlib.sha256(b"ready\n").hexdigest()
            entry = {"kind": "claim", "id": "c1", "ref": "var.ready", "value": True, "evidence": "observed",
                     "source": "readiness log", "anchors": [{"path": "note.txt", "sha256": digest}]}

            async def go():
                async with Client(default, read_timeout_seconds=10) as c:
                    empty = payload(await c.call_tool("world_new", {"title": "root policy"}))["world"]
                    world = payload(await c.call_tool("world_record", {"world": empty, "entries": [entry]}))["world"]
                    disabled = await c.call_tool("world_check_anchors", {"world": world, "base_dir": str(nested)})
                    self.assertTrue(disabled.is_error)
                    self.assertIn("MCP anchor checks are disabled", disabled.content[0].text)
                    self.assertIn("Ask the server operator", disabled.content[0].text)
                    self.assertIn("abacist-mcp --anchor-root <directory>", disabled.content[0].text)

                async with Client(configured, read_timeout_seconds=10) as c:
                    for directory in (nested, second, second_alias):
                        with self.subTest(allowed=directory.name):
                            result = await c.call_tool("world_check_anchors", {"world": world, "base_dir": str(directory)})
                            self.assertFalse(result.is_error)
                            self.assertEqual(payload(result), {"world": world, "checks": [
                                {"claim": "c1", "path": "note.txt", "status": "unchanged", "actualSha256": digest},
                            ]})
                    denied_messages = set()
                    for directory in (outside, outside / "missing", first / ".." / outside.name, escape):
                        with self.subTest(denied=directory):
                            result = await c.call_tool("world_check_anchors", {"world": world, "base_dir": str(directory)})
                            self.assertTrue(result.is_error)
                            denied_messages.add(result.content[0].text)
                    self.assertEqual(len(denied_messages), 1)
                    denial = denied_messages.pop()
                    self.assertIn("inside an allowed --anchor-root", denial)
                    self.assertIn("ask the server operator", denial)
                    self.assertIn("abacist-mcp --anchor-root <directory>", denial)

            run(go())

    def test_stdio_rejects_an_invalid_anchor_root_at_startup(self) -> None:
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            file = folder / "note.txt"
            file.touch()
            for invalid in (file, folder / "missing"):
                with self.subTest(root=invalid.name):
                    result = subprocess.run([sys.executable, "-B", "-m", "abacist.mcp_server",
                                             "--root", str(folder / "worlds"), "--anchor-root", str(invalid)],
                                            env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("--anchor-root must name an existing directory", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_incomplete_handles_match_cli_errors_and_preserve_history(self) -> None:
        source_env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
        cli_env = {**os.environ, **source_env}
        with tempfile.TemporaryDirectory() as root:
            server = StdioServerParameters(command=sys.executable, args=["-B", "-m", "abacist.mcp_server",
                                                                        "--root", root], env=source_env)
            command = [sys.executable, "-B", "-m", "abacist.cli", "--root", root]
            entries = migration_world()
            follow_up = [{"kind": "claim", "id": "new_fact", "ref": "var.ready", "value": True,
                          "evidence": "observed", "source": "readback"}]
            literal = json.dumps(follow_up)
            show = {"section": "entries"}

            async def go():
                async with Client(server, read_timeout_seconds=10) as c:
                    empty = payload(await c.call_tool("world_new", {"title": "release"}))["world"]
                    current = payload(await c.call_tool("world_record", {"world": empty, "entries": entries}))["world"]
                    wid, rev = current.split("@")
                    shortened_id = wid.rsplit("-", 1)[0]
                    for bad in (f"{shortened_id}@{rev}", wid, f"{wid}@{rev[:-4]}", empty[:-4]):
                        for name, args, cli_args in (
                            ("world_show", show, ("show", bad, "--section", "entries")),
                            ("world_record", {"entries": follow_up}, ("record", bad, "--entries-json", literal)),
                            ("ask_concurrent", {"goal": "migrated"}, ("ask-concurrent", bad, "migrated")),
                        ):
                            with self.subTest(handle=bad, tool=name):
                                mcp_error = await c.call_tool(name, {"world": bad, **args})
                                cli_error = subprocess.run([*command, *cli_args], capture_output=True,
                                                           timeout=10, env=cli_env)
                                self.assertEqual(cli_error.returncode, 1)
                                self.assertTrue(mcp_error.is_error)
                                message = json.loads(cli_error.stdout)["error"]
                                self.assertEqual(mcp_error.content[0].text, message)
                                self.assertIn("complete world handle (id@revision)", message)
                                self.assertIn("world field verbatim from the previous response", message)
                                self.assertIn(current, message)

                    for handle, expected in ((empty, []), (current, entries)):
                        mcp_show = payload(await c.call_tool("world_show", {"world": handle, **show}))
                        cli_show = subprocess.run([*command, "show", handle, "--section", "entries"],
                                                  capture_output=True, check=True, timeout=10, env=cli_env)
                        self.assertEqual(mcp_show, {"world": handle, "entries": expected})
                        self.assertEqual(json.loads(cli_show.stdout), mcp_show)
                    listed = payload(await c.call_tool("world_list", {}))
                    self.assertEqual([row["world"] for row in listed["worlds"]], [current])

            run(go())

    def test_concurrent_tool_matches_cli_on_the_same_revision(self) -> None:
        limit = 16_384
        with tempfile.TemporaryDirectory() as root:
            source_env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
            server = StdioServerParameters(command=sys.executable, args=["-B", "-m", "abacist.mcp_server", "--root", root],
                                           env=source_env)

            async def go():
                async with Client(server, read_timeout_seconds=10) as c:
                    h0 = payload(await c.call_tool("world_new", {"title": "parallel release"}))["world"]
                    rec = payload(await c.call_tool("world_record", {"world": h0, "entries": parallel_release_world()}))
                    args = {"world": rec["world"], "goal": "deployed", "max_ticks": 2}
                    accepted = await c.call_tool("ask_concurrent", {**args, "max_joint_steps": limit})
                    rejected = await c.call_tool("ask_concurrent", {**args, "max_joint_steps": limit + 1})
                    return payload(accepted), rejected

            mcp_answer, mcp_error = run(go())
            command = [sys.executable, "-B", "-m", "abacist.cli", "--root", root,
                       "ask-concurrent", mcp_answer["world"], "deployed", "--max-ticks", "2", "--max-joint-steps"]
            env = {**os.environ, **source_env}
            cli = subprocess.run([*command, str(limit)], capture_output=True, check=True, timeout=10, env=env)
            cli_error = subprocess.run([*command, str(limit + 1)], capture_output=True, timeout=10, env=env)
        self.assertEqual(json.loads(cli.stdout), mcp_answer)
        self.assertEqual((mcp_answer["minTicks"], mcp_answer["minProvenTicks"]), (1, 2))
        self.assertEqual(mcp_answer["search"]["maxJointSteps"], limit)
        self.assertEqual(cli_error.returncode, 1)
        self.assertTrue(mcp_error.is_error)
        error = "max_joint_steps must be between 1 and 16,384"
        self.assertEqual(json.loads(cli_error.stdout)["error"], error)
        self.assertIn(error, mcp_error.content[0].text)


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
