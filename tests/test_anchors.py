"""Source locations are ledger metadata until explicitly checked against local files."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from abacist.anchors import MAX_SOURCE_BYTES
from abacist.service import Service, UsageError
from abacist.store import Store


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def claim(anchors: list[dict], **changes) -> dict:
    return {"kind": "claim", "id": "c_ready", "ref": "var.ready", "value": True,
            "evidence": "observed", "source": "readiness note", "anchors": anchors, **changes}


class TestAnchors(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / "sources"
        self.base.mkdir()
        self.service = Service(Store(self.root / "worlds"))
        self.empty = self.service.world_new("source locations")["world"]

    def record(self, *entries: dict, world: str | None = None) -> str:
        return self.service.world_record(world or self.empty, list(entries))["world"]

    def check(self, world: str) -> list[dict]:
        return self.service.world_check_anchors(world, str(self.base))["checks"]

    def test_record_preserves_path_and_hash_without_reading_sources(self) -> None:
        anchor = {"path": "../notes/./source with spaces.txt", "lines": [1, 2], "section": "Candidate",
                  "sha256": digest("unavailable\n").upper()}
        entry = claim([anchor])
        with patch("abacist.anchors._read_source", side_effect=AssertionError("record accessed a source")):
            world = self.record(entry)
            entries = self.service.world_show(world, "entries")["entries"]
        self.assertEqual(entries, [entry])

    def test_malformed_anchors_are_rejected_without_advancing_revision(self) -> None:
        bad_anchors = (
            (None, "must be a list"),
            ({"path": "note.txt"}, "must be a list"),
            ([0], "must be an anchor object"),
            ([{"section": "Note"}], ".path:"),
            ([{"path": " \t"}], ".path:"),
            ([{"path": "a\0b"}], ".path:"),
            ([{"path": "note.txt", "lines": [2, 1]}], ".lines:"),
            ([{"path": "note.txt", "lines": [0, 2]}], ".lines:"),
            ([{"path": "note.txt", "lines": [1, 2, 3]}], ".lines:"),
            ([{"path": "note.txt", "lines": [True, 2]}], ".lines:"),
            ([{"path": "note.txt", "lines": [1.0, 2]}], ".lines:"),
            ([{"path": "note.txt", "section": None}], ".section:"),
            ([{"path": "note.txt", "sha256": "ab"}], ".sha256:"),
            ([{"path": "note.txt", "sha256": "z" * 64}], ".sha256:"),
            ([{"path": "note.txt", "text": "extra"}], "allowed fields"),
        )
        for anchors, error in bad_anchors:
            with self.subTest(anchors=anchors), self.assertRaisesRegex(UsageError, error):
                self.record(claim(anchors))
        self.assertEqual(self.service.world_list()["worlds"][0]["world"], self.empty)

    def test_check_reports_each_anchor_and_reads_pinned_history(self) -> None:
        (self.base / "note.txt").write_bytes(b"ready\n")
        recorded = self.record(claim([
            {"path": "note.txt", "sha256": digest("ready\n")},
            {"path": "note.txt", "sha256": digest("old\n")},
            {"path": "not-here.txt", "sha256": digest("")},
            {"path": "note.txt", "lines": [1, 2]},
            {"path": "note.txt", "section": "Readiness"},
        ]))
        current = self.record(claim([{"path": "new.txt"}], id="c_new", supersedes=["c_ready"]), world=recorded)
        ledger, = self.service.store.root.glob("*.jsonl")
        before = ledger.read_bytes()
        self.assertEqual(self.check(self.empty), [])
        checks = self.check(recorded)
        self.assertEqual(checks, [
            {"claim": "c_ready", "path": "note.txt", "status": "unchanged", "actualSha256": digest("ready\n")},
            {"claim": "c_ready", "path": "note.txt", "status": "changed", "actualSha256": digest("ready\n")},
            {"claim": "c_ready", "path": "not-here.txt", "status": "missing"},
            {"claim": "c_ready", "path": "note.txt", "lines": [1, 2], "status": "lines_out_of_range"},
            {"claim": "c_ready", "path": "note.txt", "section": "Readiness", "status": "no_hash",
             "actualSha256": digest("ready\n")},
        ])
        self.assertEqual(self.check(current), checks + [{"claim": "c_new", "path": "new.txt", "status": "missing"}])
        self.assertEqual(ledger.read_bytes(), before)

    def test_hashes_agree_across_line_endings_and_preserve_selected_terminators(self) -> None:
        text = "caf\u00e9\n\n\u732b\u2028text\nlast"
        endings = {"lf.txt": "\n", "crlf.txt": "\r\n", "cr.txt": "\r"}
        for name, newline in endings.items():
            (self.base / name).write_bytes(text.replace("\n", newline).encode("utf-8"))
        (self.base / "empty.txt").touch()
        anchors = [{"path": name, "sha256": digest(text).upper()} for name in endings]
        anchors += [{"path": name, "lines": [2, 3], "sha256": digest("\n\u732b\u2028text\n")} for name in endings]
        anchors += [{"path": "lf.txt", "lines": [4, 4], "sha256": digest("last")},
                    {"path": "empty.txt", "sha256": digest("")}, {"path": "empty.txt", "lines": [1, 1]}]
        checks = self.check(self.record(claim(anchors)))
        self.assertEqual([row["status"] for row in checks], ["unchanged"] * 8 + ["lines_out_of_range"])
        self.assertEqual({row["actualSha256"] for row in checks[:3]}, {digest(text)})

    def test_escape_paths_are_refused_and_an_absolute_inside_path_is_allowed(self) -> None:
        outside = self.root / "sources-other"
        outside.mkdir()
        (outside / "note.txt").write_bytes(b"outside")
        inside = self.base / "note.txt"
        inside.write_bytes(b"inside")
        world = self.record(claim([
            {"path": "../sources-other/note.txt"}, {"path": str(outside / "note.txt")},
            {"path": str(inside), "sha256": digest("inside")},
        ]))
        self.assertEqual([row["status"] for row in self.check(world)], ["outside_base", "outside_base", "unchanged"])

    def test_link_to_a_directory_outside_base_is_refused(self) -> None:
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "note.txt").write_bytes(b"outside")
        link = self.base / "linked"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            if os.name != "nt" or exc.winerror != 1314:
                raise
            # Directory junctions exercise Windows reparse points without symlink privileges.
            from _winapi import CreateJunction
            CreateJunction(str(outside), str(link))
        world = self.record(claim([{"path": "linked/note.txt"}]))
        self.assertTrue((link / "note.txt").is_file())
        self.assertEqual(self.check(world), [{"claim": "c_ready", "path": "linked/note.txt", "status": "outside_base"}])

    def test_size_limit_and_invalid_sources_have_specific_statuses(self) -> None:
        with (self.base / "large.txt").open("wb") as f:
            f.truncate(MAX_SOURCE_BYTES + 1)
        (self.base / "binary.txt").write_bytes(b"\xff")
        (self.base / "directory").mkdir()
        world = self.record(claim([{"path": name} for name in ("large.txt", "binary.txt", "directory")]))
        self.assertEqual([row["status"] for row in self.check(world)], ["too_large", "invalid_utf8", "not_a_file"])

    def test_depends_on_keeps_locations_with_their_claims(self) -> None:
        location = {"path": "notes.txt", "lines": [2, 4], "section": "Readiness"}
        anchor = {**location, "sha256": digest("text\n")}
        unanchored = claim([], id="c_legacy", evidence="reported")
        del unanchored["anchors"]
        goal = {"kind": "goal", "id": "ready", "when": [["var.ready", "eq", True]]}
        world = self.record(claim([anchor]), unanchored, goal)
        for answer in (self.service.ask_reachable(world, "ready"), self.service.ask_concurrent(world, "ready")):
            sources = answer["dependsOn"][0]["sources"]
            self.assertEqual(sources, [
                {"claim": "c_ready", "evidence": "observed", "source": "readiness note", "anchors": [location]},
                {"claim": "c_legacy", "evidence": "reported", "source": "readiness note"},
            ])
            self.assertNotIn(anchor["sha256"], json.dumps(answer))

    def test_contested_claims_keep_their_own_anchor_locations(self) -> None:
        other = claim([{"path": "another-note.txt"}], id="c_other", value=False)
        constraint = {"kind": "constraint", "id": "ready", "when": [["var.ready", "eq", True]]}
        world = self.record(claim([{"path": "note.txt", "sha256": digest("ready\n")}]), other, constraint)
        answer = self.service.check_constraints(world)
        fact, = answer["constraints"][0]["facts"]
        self.assertEqual(fact["evidence"], "contested")
        self.assertEqual([row["anchors"] for row in fact["claims"]],
                         [[{"path": "note.txt"}], [{"path": "another-note.txt"}]])
