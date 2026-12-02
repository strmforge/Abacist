"""`abacist`: the same operations as the MCP tools, from the command line, with JSON output.

For agents that can run commands but cannot connect to an MCP server. Every command prints one
JSON object (or, for `guide`, the guide text) on standard output:

    abacist new "release"                         -> {"world": "release-1a2b3c@..."}
    abacist record <handle> entries.json          (or "-" to read the entries from stdin)
    abacist record <handle> --entries-json '[...]'
    abacist check-anchors <handle> --base-dir <directory>
    abacist ask <handle> migrated
    abacist ask <handle> --when '[["entity.db.schema", "eq", 2]]'
    abacist ask-concurrent <handle> migrated --max-ticks 3
    abacist what-if <handle> --changes @changes.json --goals '["migrated"]'

Most JSON options accept literal JSON or "@file". --entries-json takes a literal JSON list.
The exit status is 0 on success, 1 when the request is refused (the JSON has "error"),
3 when --max-seconds stops a search (the JSON has "error" and "stopped" set to true),
or 2 for a malformed command line.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .core import SearchCancelled, search_guard
from .service import MAX_JOINT_STEPS, Service, UsageError
from .store import Store


def _json_arg(text: str, what: str, *, allow_file: bool = True) -> Any:
    if allow_file and text.startswith("@"):
        try:
            text = Path(text[1:]).read_text(encoding="utf-8")
        except OSError as exc:
            raise UsageError(f"{what}: cannot read {text[1:]!r}: {exc.strerror}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise UsageError(f"{what}: not valid JSON ({exc.msg} at line {exc.lineno} column {exc.colno})") from exc


def _goal(args: argparse.Namespace) -> str | dict[str, Any]:
    if (args.goal is None) == (args.when is None):
        raise UsageError("give either a goal id or --when (not both)")
    return args.goal if args.goal is not None else {"when": _json_arg(args.when, "--when")}


def _deadline(seconds: float | None) -> Any:
    if seconds is None:
        return lambda n: None
    end = time.monotonic() + seconds

    def guard(n: int) -> None:
        if time.monotonic() > end:
            raise SearchCancelled(f"stopped after {seconds:g} s (--max-seconds)")
    return guard


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="abacist", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", help="directory holding world files (default: $ABACIST_HOME or ~/.abacist/worlds)")
    p.add_argument("--version", action="version", version=f"abacist {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")

    sub.add_parser("list", help="list worlds with their current handles")
    s = sub.add_parser("new", help="create an empty world")
    s.add_argument("title")
    s = sub.add_parser("record", help="append entries (a JSON list) to a world")
    s.add_argument("world", help="handle '<id>@<revision>' you last received")
    entry_source = s.add_mutually_exclusive_group()
    entry_source.add_argument("entries", nargs="?", help="JSON file with the entries, or '-' for stdin (default)")
    entry_source.add_argument("--entries-json", help="JSON list of entries supplied directly")
    s = sub.add_parser("show", help="show a world")
    s.add_argument("world")
    s.add_argument("--section", default="summary", choices=["summary", "claims", "entries"])
    s.add_argument("--prefix", default="", help="with --section claims: only refs starting with this")
    s = sub.add_parser("check-anchors", help="verify recorded source anchors without changing the world")
    s.add_argument("world", help="complete handle '<id>@<revision>' to verify")
    s.add_argument("--base-dir", required=True, help="only read source files inside this directory")

    def search_opts(s: argparse.ArgumentParser, goal: bool = True, *, depth_arg: str = "--max-depth") -> None:
        if goal:
            s.add_argument("goal", nargs="?", help="goal id (or use --when)")
            s.add_argument("--when", help="ad-hoc goal: JSON list of [ref, op, value], or @file")
        s.add_argument(depth_arg, type=int, default=6)
        s.add_argument("--max-states", type=int, default=20_000)
        s.add_argument("--max-seconds", type=float, help="stop the search after this many seconds")

    s = sub.add_parser("ask", help="can a goal be reached, how, and on what evidence")
    s.add_argument("world")
    search_opts(s)
    s.add_argument("--require-proven", action="store_true")
    s.add_argument("--without", nargs="*", default=[], metavar="ACTOR", help="leave these actors out")
    s = sub.add_parser("ask-concurrent", help="find the earliest goal and proven plans with simultaneous actions")
    s.add_argument("world")
    search_opts(s, depth_arg="--max-ticks")
    s.add_argument("--max-joint-steps", type=int, default=4096,
                   help=f"limit legal combinations per state (1 to {MAX_JOINT_STEPS:,})")
    s.add_argument("--without", nargs="*", default=[], metavar="ACTOR", help="leave these actors out")
    s = sub.add_parser("without", help="does the goal still happen if one actor does nothing")
    s.add_argument("world")
    s.add_argument("actor")
    search_opts(s)
    s = sub.add_parser("what-if", help="re-answer goals with some fields changed (nothing is recorded)")
    s.add_argument("world")
    s.add_argument("--changes", required=True, help="JSON list of {ref, value}, or @file")
    s.add_argument("--goals", required=True, help="JSON list of goal ids or {when: ...}, or @file")
    search_opts(s, goal=False)
    s = sub.add_parser("check", help="which constraints hold now")
    s.add_argument("world")
    s = sub.add_parser("simulate", help="run every course of events for a few steps")
    s.add_argument("world")
    s.add_argument("--horizon", type=int, default=3)
    s.add_argument("--concurrent", action="store_true")
    s.add_argument("--goals", help="JSON list of goal ids or {when: ...}, or @file (default: all goals)")
    s.add_argument("--max-branches", type=int, default=2048)
    s.add_argument("--without", nargs="*", default=[], metavar="ACTOR")
    s.add_argument("--max-seconds", type=float, help="stop the run after this many seconds")
    s = sub.add_parser("guide", help="print a usage guide ('index' lists them)")
    s.add_argument("topic", nargs="?", default="index")
    return p


def run(args: argparse.Namespace, svc: Service) -> Any:
    c = args.command
    if c == "list":
        return svc.world_list()
    if c == "new":
        return svc.world_new(args.title)
    if c == "record":
        if args.entries_json is not None:
            entries = _json_arg(args.entries_json, "--entries-json", allow_file=False)
        elif args.entries in (None, "-"):
            entries = _json_arg(sys.stdin.read(), "entries", allow_file=False)
        else:
            entries = _json_arg("@" + args.entries, "entries")
        return svc.world_record(args.world, entries)
    if c == "show":
        return svc.world_show(args.world, args.section, args.prefix)
    if c == "check-anchors":
        return svc.world_check_anchors(args.world, args.base_dir)
    if c == "check":
        return svc.check_constraints(args.world)
    if c == "guide":
        return svc.guide(args.topic)
    with search_guard(_deadline(args.max_seconds)):
        if c == "ask":
            return svc.ask_reachable(args.world, _goal(args), args.max_depth, args.max_states,
                                     args.require_proven, args.without)
        if c == "ask-concurrent":
            return svc.ask_concurrent(args.world, _goal(args), args.max_ticks, args.max_states,
                                      args.max_joint_steps, args.without)
        if c == "without":
            return svc.ask_without(args.world, _goal(args), args.actor, args.max_depth, args.max_states)
        if c == "what-if":
            return svc.ask_what_if(args.world, _json_arg(args.changes, "--changes"), _json_arg(args.goals, "--goals"),
                                   args.max_depth, args.max_states)
        if c == "simulate":
            goals = _json_arg(args.goals, "--goals") if args.goals is not None else None
            return svc.simulate(args.world, args.horizon, args.concurrent, args.without, args.max_branches, goals)
    raise UsageError(f"unknown command {c!r}")


def _emit(obj: Any) -> None:
    # ASCII-only JSON: readable by any program on any console code page.
    sys.stdout.write(obj if isinstance(obj, str) else json.dumps(obj, indent=2))
    sys.stdout.write("\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        _emit(run(args, Service(Store(args.root))))
        return 0
    except SearchCancelled as exc:
        _emit({"error": f"search stopped: {exc}", "stopped": True})
        return 3
    except UsageError as exc:
        _emit({"error": str(exc)})
        return 1


if __name__ == "__main__":
    sys.exit(main())
