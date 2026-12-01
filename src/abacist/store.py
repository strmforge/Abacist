"""File-backed worlds addressed by handles of the form "<world_id>@<revision>".

Each world is one JSON-lines file: a header line, then one entry per line, each stored with
the revision it produced. Revisions chain (see `world.chain_revision`), so any earlier
revision of a world can be rebuilt from a prefix of its file and every answer can be
recomputed later from the same handle.

Writes are optimistic: the caller passes the revision it last saw, and the write is refused
with `StaleRevision` if the world has moved on since. Nothing is ever overwritten in place.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any

from .world import WorldError, canonical, revisions, validate_entries

_WORLD_ID = re.compile(r"^[a-z0-9][a-z0-9\-]{0,63}$")
_REVISION = re.compile(r"[0-9a-f]{8,64}")
_HANDLE_REVISION_LENGTH = 16
FORMAT = "abacist-world/1"


class StaleRevision(Exception):
    def __init__(self, world_id: str, expected: str, current: str):
        super().__init__(f"world {world_id} is at revision {current[:12]}, not {expected[:12]}; "
                         "read it again and redo the change on the current revision")
        self.world_id, self.expected, self.current = world_id, expected, current


class UnknownWorld(KeyError):
    pass


def default_root() -> Path:
    env = os.environ.get("ABACIST_HOME")
    return Path(env) if env else Path.home() / ".abacist" / "worlds"


def parse_handle(handle: str) -> tuple[str, str | None]:
    """"id@rev" -> (id, rev); "id" -> (id, None). A revision may be abbreviated (>= 8 hex)."""
    wid, _, rev = handle.strip().partition("@")
    if not _WORLD_ID.match(wid):
        raise UnknownWorld(f"not a world id: {wid!r}")
    if rev and not _REVISION.fullmatch(rev):
        raise ValueError(f"not a revision: {rev!r}")
    return wid, (rev or None)


class Store:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root else default_root()
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ files
    def _path(self, wid: str) -> Path:
        return self.root / f"{wid}.jsonl"

    def _read(self, wid: str) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
        p = self._path(wid)
        if not p.exists():
            raise UnknownWorld(f"no world {wid!r} in {self.root}")
        lines = p.read_text(encoding="utf-8").splitlines()
        header = json.loads(lines[0])
        if header.get("format") != FORMAT:
            raise ValueError(f"{p} is not an Abacist world file")
        entries, stored = [], []
        for ln in lines[1:]:
            if ln.strip():
                row = json.loads(ln)
                entries.append(row["entry"])
                stored.append(row["revision"])
        revs = revisions(entries)
        if revs[1:] != stored:
            raise ValueError(f"{p}: stored revisions do not match the entries (file was edited by hand?)")
        return header, entries, revs

    def _write_atomic(self, wid: str, header: dict[str, Any], entries: list[dict[str, Any]]) -> None:
        revs = revisions(entries)
        body = [json.dumps(header, ensure_ascii=False, sort_keys=True)]
        body += [json.dumps({"revision": r, "entry": e}, ensure_ascii=False, sort_keys=True)
                 for r, e in zip(revs[1:], entries)]
        fd, tmp = tempfile.mkstemp(dir=self.root, prefix=f".{wid}.", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(body) + "\n")
        os.replace(tmp, self._path(wid))

    # ------------------------------------------------------------ API
    def create(self, title: str, world_id: str | None = None) -> str:
        if world_id is None:
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "world"
            world_id = f"{slug}-{secrets.token_hex(3)}"
        if not _WORLD_ID.match(world_id):
            raise ValueError(f"world id must match {_WORLD_ID.pattern}")
        if self._path(world_id).exists():
            raise ValueError(f"world {world_id!r} already exists")
        self._write_atomic(world_id, {"format": FORMAT, "id": world_id, "title": title}, [])
        return self.handle(world_id)

    def handle(self, wid: str, rev: str | None = None) -> str:
        if rev is None:
            rev = self._read(wid)[2][-1]
        return f"{wid}@{rev[:_HANDLE_REVISION_LENGTH]}"

    def require_full_handle(self, handle: str) -> None:
        """Refuse shortened handles for CLI and MCP without choosing a revision."""
        wid, _, rev = handle.strip().partition("@")
        message = ("A complete world handle (id@revision) is required. "
                   "Copy the world field verbatim from the previous response.")
        if not _WORLD_ID.fullmatch(wid):
            raise ValueError(message)

        if self._path(wid).is_file():
            if len(rev) >= _HANDLE_REVISION_LENGTH and _REVISION.fullmatch(rev):
                return
            candidates = [self.handle(wid)]
        else:
            candidates = []
            for path in sorted(self.root.glob(f"{wid}*.jsonl")):
                candidate = path.stem
                slug, _, suffix = candidate.rpartition("-")
                if (path.is_file() and candidate.startswith(wid) and re.fullmatch(r"[0-9a-f]{6}", suffix)
                        and (wid == slug or wid.startswith(f"{slug}-"))):
                    candidates.append(self.handle(candidate))

        if len(candidates) == 1:
            raise ValueError(f"{message} The current world handle is {candidates[0]}.")
        if candidates:
            raise ValueError(f"{message} Multiple worlds match the shortened ID. "
                             f"The current handles are {', '.join(candidates)}.")
        raise ValueError(f"{message} No world matches ID {wid!r}.")

    def list(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.root.glob("*.jsonl")):
            try:
                header, entries, revs = self._read(p.stem)
            except (ValueError, KeyError, json.JSONDecodeError):
                continue
            out.append({"world": self.handle(p.stem, revs[-1]), "title": header.get("title", ""),
                        "entries": len(entries)})
        return out

    def load(self, handle: str) -> tuple[str, str, list[dict[str, Any]], dict[str, Any]]:
        """Return (world_id, full revision, entries at that revision, header)."""
        wid, rev = parse_handle(handle)
        header, entries, revs = self._read(wid)
        if rev is None:
            return wid, revs[-1], entries, header
        for n, r in enumerate(revs):
            if r.startswith(rev):
                return wid, r, entries[:n], header
        raise UnknownWorld(f"world {wid!r} has no revision {rev!r}")

    def append(self, handle: str, new_entries: list[dict[str, Any]]) -> str:
        """Append entries to the world at `handle`'s revision; return the new handle."""
        wid, rev = parse_handle(handle)
        if rev is None:
            raise ValueError("writes need a revision: pass the handle returned by the last read or write")
        if not new_entries:
            raise WorldError(["nothing to record"])
        with self._lock(wid):
            header, entries, revs = self._read(wid)
            if not revs[-1].startswith(rev):
                raise StaleRevision(wid, rev, revs[-1])
            errors = validate_entries(entries, new_entries)
            if errors:
                raise WorldError(errors)
            # Normalise through JSON so stored entries hash the same way after reading back.
            normalised = [json.loads(canonical(e)) for e in new_entries]
            self._write_atomic(wid, header, entries + normalised)
        return self.handle(wid, revisions(entries + normalised)[-1])

    @contextlib.contextmanager
    def _lock(self, wid: str, timeout: float = 10.0):
        lock = self.root / f".{wid}.lock"
        deadline = time.monotonic() + timeout
        while True:
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"world {wid!r} is locked by another writer ({lock})")
                time.sleep(0.05)
        try:
            yield
        finally:
            os.close(fd)
            os.unlink(lock)
