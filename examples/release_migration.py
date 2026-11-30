"""A schema migration that must never leave a running service unable to read the database.

Shows: a plan that respects a path invariant, an answer whose basis names its weakest fact,
and what happens when two sources disagree.

Run: python examples/release_migration.py
"""
from __future__ import annotations

import json

from abacist import build, reachable


def claim(cid, ref, value, evidence, source, **kw):
    return {"kind": "claim", "id": cid, "ref": ref, "value": value, "evidence": evidence, "source": source, **kw}


ENTRIES = [
    {"kind": "entity", "id": "db", "type": "store"},
    {"kind": "entity", "id": "api", "type": "service"},
    {"kind": "entity", "id": "worker", "type": "service"},
    claim("c-db", "entity.db.schema", 1, "observed", "SELECT max(version) FROM schema_migrations -> 1"),
    claim("c-api", "entity.api.max_schema", 1, "observed", "api/db.py:12 pins SCHEMA = 1"),
    claim("c-worker", "entity.worker.max_schema", 1, "reported", "the worker's owner said it reads schema 1"),
    {"kind": "action", "id": "deploy_api", "label": "deploy api build that reads schema 1 and 2", "actor": "release",
     "effects": [["entity.api.max_schema", "set", 2]]},
    {"kind": "action", "id": "deploy_worker", "label": "deploy worker build that reads schema 1 and 2",
     "actor": "release", "effects": [["entity.worker.max_schema", "set", 2]]},
    {"kind": "action", "id": "migrate", "label": "run migration 2 (irreversible)", "actor": "dba",
     "pre": [["entity.db.schema", "eq", 1]], "effects": [["entity.db.schema", "set", 2]]},
    {"kind": "constraint", "id": "readable", "label": "every service can read the current schema", "scope": "path",
     "when": [["entity.api.max_schema", "gte_ref", "entity.db.schema"],
              ["entity.worker.max_schema", "gte_ref", "entity.db.schema"]]},
    {"kind": "goal", "id": "migrated", "label": "database on schema 2", "when": [["entity.db.schema", "eq", 2]]},
]


def main() -> dict:
    ok = reachable(build(ENTRIES), "migrated")
    disputed = ENTRIES + [claim("c-worker-log", "entity.worker.max_schema", 2, "observed",
                                "deploy log 14:02: worker build 2 rolled out")]
    contested = reachable(build(disputed), "migrated")
    return {
        "answer": ok["answer"],
        "plan": [s["action"] for s in ok["plan"]["steps"]],
        "basis": ok["basis"],
        "weakestFact": ok["dependsOn"][0],
        "withConflictingSources": {"answer": contested["answer"], "contested": contested.get("contested"),
                                   "pendingHardFacts": contested["plan"]["pendingHardFacts"]},
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
