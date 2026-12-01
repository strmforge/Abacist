"""Replay an offline-audit decision handed from MCP to the Abacist command line.

The capability observations came from the same probe on two public revisions.
The audit itself is a model. This replay uses a temporary world directory and no model.
Run: python examples/mcp_cli_handoff.py  (install the mcp extra first)
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

from mcp import Client, StdioServerParameters


GOAL = "complete_audit"
CAPABILITY = "var.cli_can_replay"

INITIAL_ENTRIES = [
    {
        "kind": "claim", "id": "old_cli", "ref": CAPABILITY, "value": False,
        "evidence": "observed",
        "source": "ffaed0a: abacist ask-concurrent rejected the command as an invalid choice (exit 2)",
    },
    {
        "kind": "claim", "id": "audit_open", "ref": "var.audit_complete", "value": False,
        "evidence": "observed", "source": "initial state of the offline audit exercise",
    },
    {
        "kind": "action", "id": "replay_offline", "actor": "runner",
        "pre": [[CAPABILITY, "eq", True]], "effects": [["var.audit_complete", "set", True]],
    },
    {"kind": "goal", "id": GOAL, "when": [["var.audit_complete", "eq", True]]},
]

FOLLOW_UP = {
    "kind": "claim", "id": "new_cli", "ref": CAPABILITY, "value": True,
    "evidence": "observed", "supersedes": ["old_cli"],
    "source": "8486060: abacist ask-concurrent on the same probe exited 0 and found a proven one-tick plan",
}


def cli(root: str, *args: str, entries: list[dict] | None = None) -> dict:
    result = subprocess.run(
        [sys.executable, "-B", "-m", "abacist.cli", "--root", root, *args],
        input=json.dumps(entries) if entries is not None else None,
        capture_output=True, encoding="utf-8", check=True, timeout=20,
    )
    return json.loads(result.stdout)


async def mcp_call(client: Client, name: str, arguments: dict) -> dict:
    result = await client.call_tool(name, arguments)
    if result.is_error:
        raise RuntimeError(result.content)
    if result.structured_content is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


async def handoff(root: str) -> dict:
    server = StdioServerParameters(
        command=sys.executable, args=["-B", "-m", "abacist.mcp_server", "--root", root],
        env={"PYTHONPATH": os.environ["PYTHONPATH"]} if "PYTHONPATH" in os.environ else None,
    )

    query = {"goal": GOAL, "max_ticks": 1}
    async with Client(server, read_timeout_seconds=20) as client:
        created = await mcp_call(client, "world_new", {"title": "Offline audit"})
        recorded = await mcp_call(client, "world_record", {"world": created["world"], "entries": INITIAL_ENTRIES})
        old = recorded["world"]
        before = await mcp_call(client, "ask_concurrent", {"world": old, **query})

    # Hand off the world version and the new observation to a client with shell access.
    claims = cli(root, "show", old, "--section", "claims", "--prefix", CAPABILITY)
    assert claims["facts"][0]["value"] is False
    updated = cli(root, "record", old, "-", entries=[FOLLOW_UP])
    new = updated["world"]
    after = cli(root, "ask-concurrent", new, GOAL, "--max-ticks", "1")

    async with Client(server, read_timeout_seconds=20) as client:
        mcp_after = await mcp_call(client, "ask_concurrent", {"world": new, **query})
    assert before == cli(root, "ask-concurrent", old, GOAL, "--max-ticks", "1")
    assert after == mcp_after
    assert not updated["warnings"] and not updated["contested"]
    assert old.split("@")[0] == new.split("@")[0] and old != new
    assert before["answer"] == "not_within_depth"
    assert after["answer"] == "yes" and after["basis"] == "observed"
    assert after["minProvenTicks"] == 1
    assert not before["search"]["truncated"] and not after["search"]["truncated"]
    actions = [action["action"] for tick in after["plan"]["steps"] for action in tick["actions"]]
    evidence = next(fact for fact in after["dependsOn"] if fact["ref"] == CAPABILITY)
    return {
        "before": {"world": old, "answer": before["answer"]},
        "after": {
            "world": new, "answer": after["answer"], "basis": after["basis"],
            "minProvenTicks": after["minProvenTicks"], "plan": actions,
        },
        "decisiveFact": evidence,
    }


def main() -> dict:
    with TemporaryDirectory() as root:
        return asyncio.run(handoff(root))


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
