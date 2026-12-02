"""The operations behind every interface (MCP tools, command line), with no MCP dependency.

Each operation takes plain values and returns a JSON-ready dict. Bad input raises
`UsageError`; a search stopped through `core.search_guard` raises `core.SearchCancelled`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .anchors import check_anchors
from .queries import check_now, reachable, reachable_concurrent, simulate_summary, what_if, without_actor
from .store import StaleRevision, Store, UnknownWorld
from .world import Built, WorldError, build

SKILLS_DIR = Path(__file__).resolve().parent / "skills"
MAX_JOINT_STEPS = 16_384


class UsageError(Exception):
    """The caller asked for something that cannot be done as asked; the message says why."""


# ---------------------------------------------------------------- guides
def frontmatter(text: str) -> dict[str, Any]:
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
    """One usage guide: a directory with SKILL.md (and possibly more files)."""

    def __init__(self, root: Path):
        self.name = root.name
        self.files: dict[str, bytes] = {
            p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
        }
        self.frontmatter = frontmatter(self.files["SKILL.md"].decode("utf-8"))
        if self.frontmatter["name"] != self.name:
            raise ValueError(f"skill directory {self.name!r} does not match its name {self.frontmatter['name']!r}")
        self.uri = f"skill://{self.name}/SKILL.md"


def load_skills(root: Path = SKILLS_DIR) -> dict[str, Skill]:
    return {p.name: Skill(p) for p in sorted(root.iterdir()) if (p / "SKILL.md").is_file()}


# ---------------------------------------------------------------- operations
class Service:
    def __init__(self, store: Store | None = None, skills: dict[str, Skill] | None = None):
        self.store = store or Store()
        self.skills = skills if skills is not None else load_skills()

    def _load_world(self, world: str) -> tuple[str, list[dict[str, Any]]]:
        try:
            self.store.require_full_handle(world)
            wid, rev, entries, _ = self.store.load(world)
            return self.store.handle(wid, rev), entries
        except (UnknownWorld, ValueError) as exc:
            raise UsageError(str(exc)) from exc

    def open_world(self, world: str) -> tuple[str, list[dict[str, Any]], Built]:
        handle, entries = self._load_world(world)
        try:
            return handle, entries, build(entries)
        except ValueError as exc:
            raise UsageError(str(exc)) from exc

    @staticmethod
    def bounded(max_depth: int, max_states: int) -> dict[str, int]:
        if not 1 <= max_depth <= 50:
            raise UsageError("max_depth must be between 1 and 50")
        if not 1 <= max_states <= 2_000_000:
            raise UsageError("max_states must be between 1 and 2,000,000")
        return {"max_depth": max_depth, "max_states": max_states}

    @staticmethod
    def _answer(fn: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return fn(*args, **kwargs)
        except (KeyError, WorldError) as exc:
            raise UsageError(str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)) from exc

    # -- ledger
    def world_list(self) -> dict[str, Any]:
        return {"worlds": self.store.list()}

    def world_new(self, title: str) -> dict[str, Any]:
        return {"world": self.store.create(title)}

    def world_record(self, world: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
            raise UsageError("entries must be a list of objects")
        try:
            self.store.require_full_handle(world)
            new = self.store.append(world, entries)
        except (StaleRevision, WorldError, UnknownWorld, ValueError) as exc:
            raise UsageError(str(exc)) from exc
        _, entries_now, built = self.open_world(new)
        return {"world": new, "entries": len(entries_now), "warnings": built.warnings, "contested": built.contested}

    def world_show(self, world: str, section: str = "summary", ref_prefix: str = "") -> dict[str, Any]:
        handle, entries, built = self.open_world(world)
        if section == "entries":
            return {"world": handle, "entries": entries}
        if section == "claims":
            rows = [{"ref": r, **{k: v for k, v in s.items() if v not in (None, [])}}
                    for r, s in sorted(built.support.items()) if r.startswith(ref_prefix)]
            return {"world": handle, "facts": rows, "contested": built.contested}
        if section != "summary":
            raise UsageError("section must be 'summary', 'claims' or 'entries'")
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

    def world_check_anchors(self, world: str, base_dir: str, *,
                            allowed_roots: tuple[Path, ...] | None = None) -> dict[str, Any]:
        handle, entries = self._load_world(world)
        try:
            checks = check_anchors(entries, base_dir, allowed_roots=allowed_roots)
        except ValueError as exc:
            raise UsageError(str(exc)) from exc
        return {"world": handle, "checks": checks}

    # -- questions
    def ask_reachable(self, world: str, goal: str | dict[str, Any], max_depth: int = 6, max_states: int = 20_000,
                      require_proven: bool = False, without_actors: list[str] | None = None) -> dict[str, Any]:
        handle, _, built = self.open_world(world)
        out = self._answer(reachable, built, goal, require_proven=require_proven,
                           without_actors=without_actors or [], **self.bounded(max_depth, max_states))
        return {"world": handle, **out}

    def ask_concurrent(self, world: str, goal: str | dict[str, Any], max_ticks: int = 6, max_states: int = 20_000,
                       max_joint_steps: int = 4096, without_actors: list[str] | None = None) -> dict[str, Any]:
        if not 0 <= max_ticks <= 50:
            raise UsageError("max_ticks must be between 0 and 50")
        if not 1 <= max_states <= 2_000_000:
            raise UsageError("max_states must be between 1 and 2,000,000")
        if not 1 <= max_joint_steps <= MAX_JOINT_STEPS:
            raise UsageError(f"max_joint_steps must be between 1 and {MAX_JOINT_STEPS:,}")
        handle, _, built = self.open_world(world)
        out = self._answer(reachable_concurrent, built, goal, max_ticks=max_ticks, max_states=max_states,
                           max_joint_steps=max_joint_steps, without_actors=without_actors or [])
        return {"world": handle, **out}

    def ask_without(self, world: str, goal: str | dict[str, Any], actor: str, max_depth: int = 6,
                    max_states: int = 20_000) -> dict[str, Any]:
        handle, _, built = self.open_world(world)
        out = self._answer(without_actor, built, goal, actor, **self.bounded(max_depth, max_states))
        return {"world": handle, **out}

    def ask_what_if(self, world: str, changes: list[dict[str, Any]], goals: list[str | dict[str, Any]],
                    max_depth: int = 6, max_states: int = 20_000) -> dict[str, Any]:
        handle, entries, _ = self.open_world(world)
        for c in changes:
            if not isinstance(c, dict) or not isinstance(c.get("ref"), str) or "value" not in c:
                raise UsageError("each change needs a string 'ref' and a 'value'")
        out = self._answer(what_if, entries, changes, goals, **self.bounded(max_depth, max_states))
        return {"world": handle, **out}

    def check_constraints(self, world: str) -> dict[str, Any]:
        handle, _, built = self.open_world(world)
        return {"world": handle, **check_now(built)}

    def simulate(self, world: str, horizon: int = 3, concurrent: bool = False,
                 without_actors: list[str] | None = None, max_branches: int = 2048,
                 goals: list[str | dict[str, Any]] | None = None) -> dict[str, Any]:
        handle, _, built = self.open_world(world)
        if not 1 <= horizon <= 30 or not 1 <= max_branches <= 200_000:
            raise UsageError("horizon must be 1..30 and max_branches 1..200,000")
        out = self._answer(simulate_summary, built, horizon=horizon, concurrent=concurrent,
                           without_actors=without_actors or [], max_branches=max_branches, goals=goals)
        return {"world": handle, **out}

    # -- guides
    def guide(self, topic: str = "index") -> str:
        if topic == "index":
            return "\n".join(f"- {s.name}: {s.frontmatter['description']}" for s in self.skills.values())
        if topic not in self.skills:
            raise UsageError(f"no guide {topic!r}; available: {', '.join(self.skills)}")
        return self.skills[topic].files["SKILL.md"].decode("utf-8")
