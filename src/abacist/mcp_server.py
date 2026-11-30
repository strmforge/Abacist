"""Abacist as an MCP server (optional dependency: pip install "abacist[mcp]").

The protocol is stateless (MCP 2026-07-28): a world lives in a file store and every tool
takes a world handle "<id>@<revision>". Writes return the new handle; a write against an old
revision is refused, so two agents cannot silently overwrite each other.

The server also ships its usage guides as skills (MCP Skills extension,
"io.modelcontextprotocol/skills"): hosts that support skills load only each guide's name and
description up front. Hosts that do not can read the same text with the `abacist_guide` tool.

Searches that run longer than a couple of seconds are handed back as tasks (MCP Tasks
extension, "io.modelcontextprotocol/tasks") to clients that declare it; see `mcp_tasks`.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import mcp_types
from mcp.server.extension import Extension, MethodBinding, ResourceBinding
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resources import TextResource
from mcp.shared.exceptions import MCPError

from . import __version__
from .core import SearchCancelled
from .mcp_tasks import TasksExtension
from .queries import check_now, reachable, simulate_summary, what_if, without_actor
from .store import StaleRevision, Store, UnknownWorld
from .world import EVIDENCE, Built, WorldError, build

SEARCH_TOOLS = {"ask_reachable", "ask_without", "ask_what_if", "simulate"}

SKILLS_DIR = Path(__file__).resolve().parent / "skills"
SKILLS_ID = "io.modelcontextprotocol/skills"
INVALID_PARAMS = -32602

INSTRUCTIONS = """Abacist keeps a ledger of facts, each with its evidence ("observed", "reported",
"assumed") and source, plus the actions, constraints and goals of a situation. It answers
what is reachable and how, what facts are missing, and what each answer rests on. It never
guesses: a field nobody recorded is unknown, and two sources that disagree are reported, not
resolved. Read the abacist-basics guide before first use."""


# ---------------------------------------------------------------- skills extension
def _frontmatter(text: str) -> dict[str, Any]:
    if not text.startswith("---\n"):
        raise ValueError("SKILL.md must start with YAML frontmatter")
    head = text[4:text.index("\n---", 4)]
    out: dict[str, Any] = {}
    for line in head.splitlines():
        if line.strip() and not line.startswith((" ", "#")):
            key, _, value = line.partition(":")
            out[key.strip()] = value.strip().strip('"')
    if not out.get("name") or not out.get("description"):
        raise ValueError("SKILL.md frontmatter needs name and description")
    return out


class Skill:
    def __init__(self, root: Path):
        self.name = root.name
        self.files: dict[str, bytes] = {
            p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
        }
        self.frontmatter = _frontmatter(self.files["SKILL.md"].decode("utf-8"))
        if self.frontmatter["name"] != self.name:
            raise ValueError(f"skill directory {self.name!r} does not match its name {self.frontmatter['name']!r}")
        self.uri = f"skill://{self.name}/SKILL.md"

    def entry(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "frontmatter": self.frontmatter,
            "resources": [{"uri": f"skill://{self.name}/{rel}", "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
                           "size": len(data)} for rel, data in self.files.items()],
        }


def load_skills(root: Path = SKILLS_DIR) -> dict[str, Skill]:
    return {p.name: Skill(p) for p in sorted(root.iterdir()) if (p / "SKILL.md").is_file()}


class ListSkillsParams(mcp_types.RequestParams):
    cursor: str | None = None


class GetSkillParams(mcp_types.RequestParams):
    uri: str


class SkillsExtension(Extension):
    identifier = SKILLS_ID

    def __init__(self, skills: dict[str, Skill]):
        self.skills = skills

    def resources(self) -> list[ResourceBinding]:
        out = []
        for s in self.skills.values():
            for rel, data in s.files.items():
                mime = "text/markdown" if rel.endswith(".md") else "text/plain"
                out.append(ResourceBinding(TextResource(uri=f"skill://{s.name}/{rel}", name=f"{s.name}/{rel}",
                                                        mime_type=mime, text=data.decode("utf-8"))))
        return out

    def methods(self) -> list[MethodBinding]:
        return [MethodBinding("skills/list", ListSkillsParams, self._list),
                MethodBinding("skills/get", GetSkillParams, self._get)]

    async def _list(self, ctx: Any, params: ListSkillsParams) -> dict[str, Any]:
        return {"resultType": "complete", "skills": [s.entry() for s in self.skills.values()],
                "ttlMs": 300_000, "cacheScope": "public"}

    async def _get(self, ctx: Any, params: GetSkillParams) -> dict[str, Any]:
        for s in self.skills.values():
            if s.uri == params.uri:
                return {"resultType": "complete", "skill": s.entry(), "ttlMs": 300_000, "cacheScope": "public"}
        raise MCPError(INVALID_PARAMS, f"not a skill served here: {params.uri}")


# ---------------------------------------------------------------- server
def create_server(store: Store | None = None, *, task_after: float = 2.0, task_ttl_ms: int = 3_600_000) -> MCPServer:
    """Build the server. Search calls still running after `task_after` seconds become tasks
    for clients that declare the tasks extension; a task lives `task_ttl_ms` from creation."""
    store = store or Store()
    skills = load_skills()
    tasks = TasksExtension(SEARCH_TOOLS, task_after=task_after, ttl_ms=task_ttl_ms)

    @contextlib.asynccontextmanager
    async def lifespan(_: Any) -> AsyncIterator[dict[str, Any]]:
        try:
            yield {}
        finally:
            tasks.stop_all()          # running searches stop at their next checkpoint

    server = MCPServer("abacist", title="Abacist", version=__version__, instructions=INSTRUCTIONS,
                       extensions=[SkillsExtension(skills), tasks], lifespan=lifespan)

    def open_world(world: str) -> tuple[str, list[dict[str, Any]], Built]:
        try:
            wid, rev, entries, _ = store.load(world)
            return f"{wid}@{rev[:16]}", entries, build(entries)
        except (UnknownWorld, ValueError, WorldError) as exc:
            raise ToolError(str(exc)) from exc

    def search(fn: Callable[..., dict[str, Any]], *args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return fn(*args, **kwargs)
        except (KeyError, WorldError) as exc:
            raise ToolError(str(exc)) from exc
        except SearchCancelled as exc:
            raise ToolError(f"search stopped: {exc}") from exc

    def bounded(max_depth: int, max_states: int) -> dict[str, int]:
        if not 1 <= max_depth <= 50:
            raise ToolError("max_depth must be between 1 and 50")
        if not 1 <= max_states <= 2_000_000:
            raise ToolError("max_states must be between 1 and 2,000,000")
        return {"max_depth": max_depth, "max_states": max_states}

    @server.tool(description="List the worlds in this store with their current handles.")
    def world_list() -> dict[str, Any]:
        return {"worlds": store.list()}

    @server.tool(description="Create an empty world and return its handle '<id>@<revision>'.")
    def world_new(title: str) -> dict[str, Any]:
        return {"world": store.create(title)}

    @server.tool(description=(
        "Append entries to a world. Pass the handle you last received; if the world changed since, "
        "the write is refused and nothing is stored. Entry kinds: entity, relation, claim, closed, action, "
        "schema, constraint, rule, goal, retract (see the abacist-basics guide). Every claim needs evidence "
        f"({', '.join(EVIDENCE)}) and a source. Returns the new handle, plus warnings and contested fields."))
    def world_record(world: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
        try:
            new = store.append(world, entries)
        except StaleRevision as exc:
            raise ToolError(str(exc)) from exc
        except (WorldError, UnknownWorld, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        _, entries_now, built = open_world(new)
        return {"world": new, "entries": len(entries_now), "warnings": built.warnings, "contested": built.contested}

    @server.tool(description=(
        "Show a world: section 'summary' (counts, goals, actions, contested fields), 'claims' (facts with "
        "evidence and sources, optionally filtered by ref_prefix) or 'entries' (the raw ledger)."))
    def world_show(world: str, section: str = "summary", ref_prefix: str = "") -> dict[str, Any]:
        handle, entries, built = open_world(world)
        if section == "entries":
            return {"world": handle, "entries": entries}
        if section == "claims":
            rows = [{"ref": r, **{k: v for k, v in s.items() if v not in (None, [])}}
                    for r, s in sorted(built.support.items()) if r.startswith(ref_prefix)]
            return {"world": handle, "facts": rows, "contested": built.contested}
        if section != "summary":
            raise ToolError("section must be 'summary', 'claims' or 'entries'")
        by_evidence: dict[str, int] = {}
        for s in built.support.values():
            by_evidence[s["evidence"]] = by_evidence.get(s["evidence"], 0) + 1
        return {
            "world": handle,
            "entries": len(entries),
            "entities": {t: sorted(e.id for e in built.state.entities.values() if e.kind == t)
                         for t in sorted({e.kind for e in built.state.entities.values()})},
            "factsByEvidence": by_evidence,
            "contested": built.contested,
            "goals": {g.id: g.label for g in built.goals.values()},
            "actions": len(built.actions),
            "actors": sorted({a.actor for a in built.actions}),
            "constraints": [c.id for c in built.constraints],
            "warnings": built.warnings,
        }

    @server.tool(description=(
        "Can a goal be reached from the recorded facts, and how? `goal` is a goal id or "
        "{'when': [[ref, op, value], ...]}. The answer is yes / yes_if_facts / not_within_depth / no / "
        "undetermined, with the plan, the facts it rests on (weakest first) and its basis "
        "(observed / depends_on_reports / depends_on_assumptions / hypothetical). Missing and contested "
        "facts are listed: they are the questions to answer next."))
    def ask_reachable(world: str, goal: str | dict[str, Any], max_depth: int = 6, max_states: int = 20_000,
                      require_proven: bool = False, without_actors: list[str] | None = None) -> dict[str, Any]:
        handle, _, built = open_world(world)
        out = search(reachable, built, goal, require_proven=require_proven, without_actors=without_actors or [],
                     **bounded(max_depth, max_states))
        return {"world": handle, **out}

    @server.tool(description=(
        "Does the goal still come about if one actor does nothing? Re-plans with that actor's actions "
        "removed and reports both answers."))
    def ask_without(world: str, goal: str | dict[str, Any], actor: str, max_depth: int = 6,
                    max_states: int = 20_000) -> dict[str, Any]:
        handle, _, built = open_world(world)
        out = search(without_actor, built, goal, actor, **bounded(max_depth, max_states))
        return {"world": handle, **out}

    @server.tool(description=(
        "What if some fields had other values? `changes` is [{'ref': ..., 'value': ...}]. Re-answers the "
        "goals and reports which answers and constraints change. Nothing is recorded."))
    def ask_what_if(world: str, changes: list[dict[str, Any]], goals: list[str | dict[str, Any]],
                    max_depth: int = 6, max_states: int = 20_000) -> dict[str, Any]:
        handle, entries, _ = open_world(world)
        for c in changes:
            if not isinstance(c, dict) or not isinstance(c.get("ref"), str) or "value" not in c:
                raise ToolError("each change needs a string 'ref' and a 'value'")
        out = search(what_if, entries, changes, goals, **bounded(max_depth, max_states))
        return {"world": handle, **out}

    @server.tool(description=(
        "Which constraints hold now, which are broken, and which cannot be judged because facts are "
        "missing or contested; each with the facts it rests on."))
    def check_constraints(world: str) -> dict[str, Any]:
        handle, _, built = open_world(world)
        return {"world": handle, **check_now(built)}

    @server.tool(description=(
        "Run every legal course of events for `horizon` steps (equal states merged) and count, per goal, "
        "the end states where it holds, fails, or cannot be judged. `concurrent=true` lets different actors "
        "act in the same step. Reports whether the run was complete or truncated."))
    def simulate(world: str, horizon: int = 3, concurrent: bool = False, without_actors: list[str] | None = None,
                 max_branches: int = 2048, goals: list[str | dict[str, Any]] | None = None) -> dict[str, Any]:
        handle, _, built = open_world(world)
        if not 1 <= horizon <= 30 or not 1 <= max_branches <= 200_000:
            raise ToolError("horizon must be 1..30 and max_branches 1..200,000")
        out = search(simulate_summary, built, horizon=horizon, concurrent=concurrent,
                     without_actors=without_actors or [], max_branches=max_branches, goals=goals)
        return {"world": handle, **out}

    @server.tool(description=(
        "Read a usage guide (for hosts without MCP skills support). topic 'index' lists the guides."))
    def abacist_guide(topic: str = "index") -> str:
        if topic == "index":
            return "\n".join(f"- {s.name}: {s.frontmatter['description']}" for s in skills.values())
        if topic not in skills:
            raise ToolError(f"no guide {topic!r}; available: {', '.join(skills)}")
        return skills[topic].files["SKILL.md"].decode("utf-8")

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="abacist-mcp", description="Run Abacist as an MCP server over stdio.")
    parser.add_argument("--root", help="directory holding world files (default: $ABACIST_HOME or ~/.abacist/worlds)")
    parser.add_argument("--task-after", type=float, default=2.0, metavar="SECONDS",
                        help="hand a search back as an MCP task after this long, if the client supports tasks "
                             "(default: 2)")
    args = parser.parse_args(argv)
    if args.task_after < 0:
        parser.error("--task-after must not be negative")
    create_server(Store(args.root), task_after=args.task_after).run("stdio")


if __name__ == "__main__":
    main()
