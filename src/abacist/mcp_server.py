"""Abacist as an MCP server (optional dependency: pip install "abacist[mcp]").

The protocol is stateless (MCP 2026-07-28, older versions through the SDK): a world lives in a
file store and every tool takes a world handle "<id>@<revision>". Writes return the new handle;
a write against an old revision is refused, so two agents cannot silently overwrite each other.

Everything works with plain tools, on any MCP client:
- usage guides through the `abacist_guide` tool;
- long searches as background jobs: a search tool still running after `wait_seconds` returns a
  job id, and `job_status` / `job_cancel` follow it up.

Clients that support the MCP Skills extension ("io.modelcontextprotocol/skills") also get the
guides as skills, and clients that declare the MCP Tasks extension ("io.modelcontextprotocol/
tasks") on a call get a slow search back as a task instead (see `mcp_tasks`).
"""
from __future__ import annotations

if __name__ == "__main__":
    from ._mcp_cli import main as launch

    raise SystemExit(launch())

import argparse
import contextlib
import hashlib
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any

import mcp_types
from mcp.server.extension import Extension, MethodBinding, ResourceBinding
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resources import TextResource
from mcp.shared.exceptions import MCPError

from . import __version__
from .anchors import resolve_anchor_directory
from .core import SearchCancelled
from .mcp_tasks import Jobs, TasksExtension
from .service import MAX_JOINT_STEPS, SKILLS_DIR, Service, Skill, UsageError, load_skills
from .store import Store
from .world import EVIDENCE

__all__ = ["GetSkillParams", "ListSkillsParams", "SKILLS_DIR", "SKILLS_ID", "SEARCH_TOOLS", "Skill",
           "SkillsExtension", "create_server", "load_skills", "main"]

SEARCH_TOOLS = {"ask_reachable", "ask_concurrent", "ask_without", "ask_what_if", "simulate"}
SKILLS_ID = "io.modelcontextprotocol/skills"
INVALID_PARAMS = -32602

INSTRUCTIONS = """Abacist keeps a ledger of facts, each with its evidence ("observed", "reported",
"assumed") and source, plus the actions, constraints and goals of a situation. It answers
what is reachable and how, what facts are missing, and what each answer rests on. It never
guesses: a field nobody recorded is unknown, and two sources that disagree are reported, not
resolved. Read the abacist-basics guide (abacist_guide) before first use. A search that runs
long returns a job id instead of its answer: follow it with job_status, stop it with job_cancel."""

WAIT_DOC = (" `wait_seconds` (default 20, 0 to 3600): if the search is still running after that long, the "
            "call returns {'job': <id>, 'status': 'working'} instead; follow it with job_status.")


# ---------------------------------------------------------------- skills extension
def skill_entry(s: Skill) -> dict[str, Any]:
    return {
        "uri": s.uri,
        "frontmatter": s.frontmatter,
        "resources": [{"uri": f"skill://{s.name}/{rel}", "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
                       "size": len(data)} for rel, data in s.files.items()],
    }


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
        return {"resultType": "complete", "skills": [skill_entry(s) for s in self.skills.values()],
                "ttlMs": 300_000, "cacheScope": "public"}

    async def _get(self, ctx: Any, params: GetSkillParams) -> dict[str, Any]:
        for s in self.skills.values():
            if s.uri == params.uri:
                return {"resultType": "complete", "skill": skill_entry(s), "ttlMs": 300_000, "cacheScope": "public"}
        raise MCPError(INVALID_PARAMS, f"not a skill served here: {params.uri}")


# ---------------------------------------------------------------- server
def _usage_error_result(exc: UsageError) -> mcp_types.CallToolResult:
    # An explicit tool error preserves the same diagnostic as the CLI.
    return mcp_types.CallToolResult(is_error=True, content=[mcp_types.TextContent(type="text", text=str(exc))])


def _tool_errors(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except UsageError as exc:
        return _usage_error_result(exc)


def create_server(store: Store | None = None, *, task_after: float = 2.0, task_ttl_ms: int = 3_600_000,
                  max_running: int = 4, max_waiting: int = 32,
                  anchor_roots: Sequence[str | Path] = ()) -> MCPServer:
    """Build the server.

    A search still running after `task_after` seconds becomes an MCP task for clients that
    declare the tasks extension on the call; for other clients it becomes a plain job after
    the call's `wait_seconds`. Jobs and tasks live `task_ttl_ms` from creation. At most
    `max_running` searches compute at once and `max_waiting` more wait in line; beyond that
    a search is refused as busy. Anchor checks require a directory inside one of
    the configured `anchor_roots`.
    """
    allowed_anchor_roots = tuple(resolve_anchor_directory(root, argument="--anchor-root") for root in anchor_roots)
    svc = Service(store or Store())
    jobs = Jobs(ttl_ms=task_ttl_ms, max_running=max_running, max_waiting=max_waiting)
    tasks = TasksExtension(jobs, SEARCH_TOOLS, task_after=task_after)

    @contextlib.asynccontextmanager
    async def lifespan(_: Any) -> AsyncIterator[dict[str, Any]]:
        try:
            yield {}
        finally:
            jobs.stop_all()           # running searches stop at their next checkpoint

    server = MCPServer("abacist", title="Abacist", version=__version__, instructions=INSTRUCTIONS,
                       extensions=[SkillsExtension(svc.skills), tasks], lifespan=lifespan)

    async def search(tool: str, compute: Callable[[], dict[str, Any]], wait_seconds: float) -> Any:
        if not 0 <= wait_seconds <= 3600:
            raise ToolError("wait_seconds must be between 0 and 3600")
        try:
            return await jobs.run_plain(tool, compute, wait_seconds)
        except UsageError as exc:
            return _usage_error_result(exc)
        except SearchCancelled as exc:
            raise ToolError(f"search stopped: {exc}") from exc

    @server.tool(description="List the worlds in this store with their current handles.")
    def world_list() -> dict[str, Any]:
        return svc.world_list()

    @server.tool(description="Create an empty world and return its handle '<id>@<revision>'.")
    def world_new(title: str) -> dict[str, Any]:
        return svc.world_new(title)

    @server.tool(description=(
        "Append entries to a world. Pass the handle you last received; if the world changed since, "
        "the write is refused and nothing is stored. Entry kinds: entity, relation, claim, closed, action, "
        "schema, constraint, rule, goal, retract (see the abacist-basics guide). Every claim needs evidence "
        f"({', '.join(EVIDENCE)}) and a source. Claims may include source anchors, which are stored without "
        "reading any source file. Returns the new handle, plus warnings and contested fields."))
    def world_record(world: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
        return _tool_errors(lambda: svc.world_record(world, entries))

    @server.tool(description=(
        "Show a world: section 'summary' (counts, goals, actions, contested fields), 'claims' (facts with "
        "evidence and sources, optionally filtered by ref_prefix) or 'entries' (the raw ledger)."))
    def world_show(world: str, section: str = "summary", ref_prefix: str = "") -> dict[str, Any]:
        return _tool_errors(lambda: svc.world_show(world, section, ref_prefix))

    @server.tool(description=(
        "Check the recorded source anchors in one world revision. Pass the full world handle and an existing "
        "base_dir inside a directory allowed by the server operator with --anchor-root. Only files inside "
        "that base_dir are read. Reports each anchor's "
        "status and computed hash for readable selections without returning source text or changing the ledger."))
    def world_check_anchors(world: str, base_dir: str) -> dict[str, Any]:
        def check() -> dict[str, Any]:
            if not allowed_anchor_roots:
                raise UsageError(
                    "MCP anchor checks are disabled. Ask the server operator to add an allowed directory "
                    "with abacist-mcp --anchor-root <directory>. The option can be repeated."
                )
            return svc.world_check_anchors(world, base_dir, allowed_roots=allowed_anchor_roots)

        return _tool_errors(check)

    @server.tool(description=(
        "Can a goal be reached from the recorded facts, and how? `goal` is a goal id or "
        "{'when': [[ref, op, value], ...]}. The answer is yes / yes_if_facts / not_within_depth / no / "
        "undetermined, with the plan, the facts it rests on (weakest first) and its basis "
        "(observed / depends_on_reports / depends_on_assumptions / hypothetical). See missingFacts "
        "for goal-related gaps, preconditionBlockers for observed blockers, and earliest for the "
        "first goal and proven witnesses with their reported and assumed facts." + WAIT_DOC))
    async def ask_reachable(world: str, goal: str | dict[str, Any], max_depth: int = 6, max_states: int = 20_000,
                            require_proven: bool = False, without_actors: list[str] | None = None,
                            wait_seconds: float = 20) -> dict[str, Any]:
        return await search("ask_reachable", lambda: svc.ask_reachable(
            world, goal, max_depth, max_states, require_proven, without_actors), wait_seconds)

    @server.tool(description=(
        "Find the earliest tick at which a goal can be reached when different actors can act together. "
        "`goal` is a goal id or {'when': [[ref, op, value], ...]}. Reports the earliest goal witness, "
        "the earliest proven plan, and any faster plan still needing checks. See earliest for "
        "each witness's reported and assumed facts, and preconditionBlockers for observed blockers. "
        f"`max_joint_steps` limits legal combinations per state (1 to {MAX_JOINT_STEPS:,}). "
        "Truncated searches report minima among routes found." + WAIT_DOC))
    async def ask_concurrent(world: str, goal: str | dict[str, Any], max_ticks: int = 6, max_states: int = 20_000,
                             max_joint_steps: int = 4096, without_actors: list[str] | None = None,
                             wait_seconds: float = 20) -> dict[str, Any]:
        return await search("ask_concurrent", lambda: svc.ask_concurrent(
            world, goal, max_ticks, max_states, max_joint_steps, without_actors), wait_seconds)

    @server.tool(description=(
        "Does the goal still come about if one actor does nothing? Re-plans with that actor's actions "
        "removed and reports both answers." + WAIT_DOC))
    async def ask_without(world: str, goal: str | dict[str, Any], actor: str, max_depth: int = 6,
                          max_states: int = 20_000, wait_seconds: float = 20) -> dict[str, Any]:
        return await search("ask_without", lambda: svc.ask_without(world, goal, actor, max_depth, max_states),
                            wait_seconds)

    @server.tool(description=(
        "What if some fields had other values? `changes` is [{'ref': ..., 'value': ...}]. Re-answers the "
        "goals and reports which answers and constraints change. Nothing is recorded." + WAIT_DOC))
    async def ask_what_if(world: str, changes: list[dict[str, Any]], goals: list[str | dict[str, Any]],
                          max_depth: int = 6, max_states: int = 20_000, wait_seconds: float = 20) -> dict[str, Any]:
        return await search("ask_what_if", lambda: svc.ask_what_if(world, changes, goals, max_depth, max_states),
                            wait_seconds)

    @server.tool(description=(
        "Which constraints hold now, which are broken, and which cannot be judged because facts are "
        "missing or contested; each with the facts it rests on."))
    def check_constraints(world: str) -> dict[str, Any]:
        return _tool_errors(lambda: svc.check_constraints(world))

    @server.tool(description=(
        "Run every legal course of events for `horizon` steps (equal states merged) and count, per goal, "
        "the end states where it holds, fails, or cannot be judged. `concurrent=true` lets different actors "
        "act in the same step. Reports whether the run was complete or truncated." + WAIT_DOC))
    async def simulate(world: str, horizon: int = 3, concurrent: bool = False,
                       without_actors: list[str] | None = None, max_branches: int = 2048,
                       goals: list[str | dict[str, Any]] | None = None, wait_seconds: float = 20) -> dict[str, Any]:
        return await search("simulate", lambda: svc.simulate(
            world, horizon, concurrent, without_actors, max_branches, goals), wait_seconds)

    @server.tool(description=(
        "Follow a background search: a search tool that returned {'job': <id>} keeps running. Returns its "
        "status (queued / working / completed / failed / cancelled) and progress; when completed, 'result' "
        "holds the answer exactly as the search tool would have returned it. A queued job waits for one of "
        "the few searches this server runs at once. Jobs end when this server stops."))
    async def job_status(job: str) -> dict[str, Any]:
        found = jobs.get(job, "job")
        if found is None:
            raise ToolError(f"no job {job!r}: it never existed here, expired an hour after it started, "
                            "or the server was restarted")
        return found.view_job(jobs.position(found))

    @server.tool(description=(
        "Stop a background search, running or queued. It stops at its next step; job_status then shows "
        "'cancelled'. A job that already ended is left as it is."))
    async def job_cancel(job: str) -> dict[str, Any]:
        found = jobs.get(job, "job")
        if found is None:
            raise ToolError(f"no job {job!r}")
        if found.status == "working":
            found.stop("cancelled")
        return found.view_job(jobs.position(found))

    @server.tool(description=(
        "Read a usage guide (for hosts without MCP skills support). topic 'index' lists the guides."))
    def abacist_guide(topic: str = "index") -> str:
        return _tool_errors(lambda: svc.guide(topic))

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="abacist-mcp", description="Run Abacist as an MCP server over stdio.")
    parser.add_argument("--root", help="directory holding world files (default: $ABACIST_HOME or ~/.abacist/worlds)")
    parser.add_argument("--anchor-root", action="append", default=[], metavar="DIR",
                        help="allow MCP anchor checks inside this directory (repeatable; disabled by default)")
    parser.add_argument("--task-after", type=float, default=2.0, metavar="SECONDS",
                        help="hand a search back as an MCP task after this long, if the client supports tasks "
                             "(default: 2)")
    parser.add_argument("--max-running", type=int, default=4, metavar="N",
                        help="searches computed at once (default: 4)")
    parser.add_argument("--max-waiting", type=int, default=32, metavar="N",
                        help="searches that may wait in line for a slot; more are refused as busy (default: 32)")
    args = parser.parse_args(argv)
    if args.task_after < 0:
        parser.error("--task-after must not be negative")
    if args.max_running < 1 or args.max_waiting < 0:
        parser.error("--max-running must be at least 1 and --max-waiting at least 0")
    try:
        server = create_server(Store(args.root), task_after=args.task_after, max_running=args.max_running,
                               max_waiting=args.max_waiting, anchor_roots=args.anchor_root)
    except ValueError as exc:
        parser.error(str(exc))
    server.run("stdio")
