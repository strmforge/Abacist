"""Locations in UTF-8 sources, verified only on explicit request."""
from __future__ import annotations

import hashlib
import os
import re
import stat
from pathlib import Path
from typing import Any

MAX_SOURCE_BYTES = 4 * 1024 * 1024
_LOCATION_FIELDS = ("path", "lines", "section")
_ANCHOR_FIELDS = frozenset((*_LOCATION_FIELDS, "sha256"))
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


def anchor_errors(anchors: Any, where: str) -> list[str]:
    if not isinstance(anchors, list):
        return [f"{where}: must be a list of anchor objects"]
    errors: list[str] = []
    for i, anchor in enumerate(anchors):
        location = f"{where}[{i}]"
        if not isinstance(anchor, dict):
            errors.append(f"{location}: must be an anchor object")
            continue
        if anchor.keys() - _ANCHOR_FIELDS:
            errors.append(f"{location}: allowed fields are path, lines, section and sha256")
        path = anchor.get("path")
        if not isinstance(path, str) or not path.strip() or "\0" in path:
            errors.append(f"{location}.path: must be a non-empty path string without NUL characters")
        if "lines" in anchor:
            lines = anchor["lines"]
            if (not isinstance(lines, list) or len(lines) != 2
                    or any(type(n) is not int for n in lines) or not 1 <= lines[0] <= lines[1]):
                errors.append(f"{location}.lines: must be [first, last] with 1 <= first <= last")
        if "section" in anchor and not isinstance(anchor["section"], str):
            errors.append(f"{location}.section: must be a string")
        if "sha256" in anchor:
            digest = anchor["sha256"]
            if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                errors.append(f"{location}.sha256: must be exactly 64 hexadecimal characters")
    return errors


def anchor_location(anchor: dict[str, Any]) -> dict[str, Any]:
    return {key: anchor[key] for key in _LOCATION_FIELDS if key in anchor}


def _select_lines(text: str, first: int, last: int) -> str | None:
    start = end = 0
    for number in range(1, last + 1):
        if end == len(text):
            return None
        if number == first:
            start = end
        newline = text.find("\n", end)
        end = len(text) if newline == -1 else newline + 1
    return text[start:end]


def _open_unix(path: Path) -> int:
    # Walk the resolved path without following any newly substituted symlinks.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(path.anchor, flags)
    try:
        for name in path.parts[1:-1]:
            child = os.open(name, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        return os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)


def _windows_path(path: str) -> Path:
    if path[:8].upper() == "\\\\?\\UNC\\":
        path = "\\\\" + path[8:]
    elif path.startswith("\\\\?\\"):
        path = path[4:]
    return Path(path)


def _within_directory(path: Path, directory: Path) -> bool:
    # Canonical names can be case-sensitive even on Windows.
    return path.parts[:len(directory.parts)] == directory.parts


def resolve_anchor_directory(directory: str | Path, *, argument: str = "base_dir",
                             allowed_roots: tuple[Path, ...] | None = None) -> Path:
    """Resolve a source directory once, optionally requiring a configured root."""
    message = f"{argument} must name an existing directory"
    if allowed_roots is not None:
        message += (
            " inside an allowed --anchor-root. Choose an allowed directory or ask the server operator "
            "to add one with abacist-mcp --anchor-root <directory>."
        )
    try:
        if not str(directory).strip():
            raise ValueError
        resolved = Path(directory).resolve(strict=True)
        base = _windows_path(str(resolved)) if os.name == "nt" else resolved
        if allowed_roots is not None and not any(_within_directory(base, root) for root in allowed_roots):
            raise ValueError
        if not base.is_dir():
            raise ValueError
        return base
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(message) from exc


def _opened_windows_path(fd: int) -> Path:
    # Verify where the opened file actually lives before reading from its handle.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    final_path = ctypes.WinDLL("kernel32", use_last_error=True).GetFinalPathNameByHandleW
    final_path.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD)
    final_path.restype = wintypes.DWORD
    handle = msvcrt.get_osfhandle(fd)
    capacity = final_path(handle, None, 0, 0)
    if not capacity:
        raise ctypes.WinError(ctypes.get_last_error())
    buffer = ctypes.create_unicode_buffer(capacity)
    length = final_path(handle, buffer, capacity, 0)
    if not length or length >= capacity:
        raise OSError("could not resolve the opened anchor file")
    return _windows_path(buffer.value)


def _read_source(base: Path, path: str) -> tuple[str, bytes | None]:
    try:
        candidate = base / path
        if os.name == "nt":
            plain = _windows_path(str(candidate))
            if plain.anchor.casefold() != base.anchor.casefold():
                return "outside_base", None
            # A drive prefix is allowed, but a stream name is not a source file.
            if any(":" in name for name in plain.parts[1:]):
                return "not_a_file", None
        target = candidate.resolve()
        resolved = _windows_path(str(target)) if os.name == "nt" else target
        if not _within_directory(resolved, base):
            return "outside_base", None
        if not stat.S_ISREG(target.stat().st_mode):
            return "not_a_file", None
        source = target.open("rb") if os.name == "nt" else os.fdopen(_open_unix(target), "rb")
        with source:
            if os.name == "nt":
                opened = _opened_windows_path(source.fileno())
                if not _within_directory(opened, base):
                    return "outside_base", None
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                return "not_a_file", None
            if info.st_size > MAX_SOURCE_BYTES:
                return "too_large", None
            data = source.read(MAX_SOURCE_BYTES + 1)
            if len(data) > MAX_SOURCE_BYTES:
                return "too_large", None
            return "", data
    except (FileNotFoundError, NotADirectoryError):
        return "missing", None
    except (OSError, RuntimeError, ValueError):
        return "unreadable", None


def _check(base: Path, anchor: dict[str, Any]) -> dict[str, str]:
    status, data = _read_source(base, anchor["path"])
    if data is None:
        return {"status": status}
    try:
        text = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError:
        return {"status": "invalid_utf8"}
    if "lines" in anchor:
        selected = _select_lines(text, *anchor["lines"])
        if selected is None:
            return {"status": "lines_out_of_range"}
        text = selected
    actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
    expected = anchor.get("sha256")
    if expected is None:
        status = "no_hash"
    else:
        status = "unchanged" if actual == expected.lower() else "changed"
    return {"status": status, "actualSha256": actual}


def check_anchors(entries: list[dict[str, Any]], base_dir: str, *,
                  allowed_roots: tuple[Path, ...] | None = None) -> list[dict[str, Any]]:
    """Read only the files selected by anchors within the explicitly supplied directory."""
    base = resolve_anchor_directory(base_dir, allowed_roots=allowed_roots)

    claims = [entry for entry in entries if entry["kind"] == "claim" and "anchors" in entry]
    errors = [error for claim in claims for error in anchor_errors(claim["anchors"], f"claim {claim['id']}.anchors")]
    if errors:
        raise ValueError("; ".join(errors))
    return [{"claim": claim["id"], **anchor_location(anchor), **_check(base, anchor)}
            for claim in claims for anchor in claim["anchors"]]
