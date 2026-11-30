# Abacist

A deterministic reasoning ledger for AI agents, usable as a Python library or an MCP server.

Language models are good at proposing what might happen and poor at keeping track of what
is actually known. Abacist does the second part. You record facts together with their
evidence, describe what can be done and what must stay true, and ask:

- Can this goal be reached from what is known? By which steps?
- What does that answer rest on, and how solid is each fact?
- Which facts are missing, and which sources contradict each other?
- Does it still happen if one actor does nothing? What if a fact were different?

It never guesses. A field nobody recorded is *unknown*, not false. Two sources that disagree
are reported, not silently resolved. Every answer names its weakest fact.

The name comes from the abacists, who calculated on counting boards step by step, in plain
sight, so anyone could check the work.

## Install

```bash
pip install abacist          # library only, no dependencies
pip install "abacist[mcp]"   # adds the MCP server (uses the official MCP Python SDK)
```

Python 3.10 or later. Until the first release, install from a clone with `pip install -e ".[mcp]"`.

## A small example

```python
from abacist import build, reachable

entries = [
    {"kind": "entity", "id": "db", "type": "store"},
    {"kind": "entity", "id": "api", "type": "service"},
    {"kind": "claim", "id": "c1", "ref": "entity.db.schema", "value": 1,
     "evidence": "observed", "source": "SELECT max(version) FROM schema_migrations -> 1"},
    {"kind": "claim", "id": "c2", "ref": "entity.api.max_schema", "value": 1,
     "evidence": "reported", "source": "the api owner said so"},
    {"kind": "action", "id": "deploy_api", "effects": [["entity.api.max_schema", "set", 2]]},
    {"kind": "action", "id": "migrate", "effects": [["entity.db.schema", "set", 2]]},
    {"kind": "constraint", "id": "readable", "scope": "path",
     "when": [["entity.api.max_schema", "gte_ref", "entity.db.schema"]]},
    {"kind": "goal", "id": "migrated", "when": [["entity.db.schema", "eq", 2]]},
]

r = reachable(build(entries), "migrated")
r["answer"]                              # "yes"
[s["action"] for s in r["plan"]["steps"]]  # ["deploy_api", "migrate"]
r["basis"]                               # "depends_on_reports"
r["dependsOn"][0]["ref"]                 # "entity.api.max_schema" - the weakest fact
```

More in [`examples/`](examples): a release migration, story threads with who-knows-what, and
a decision with unknown facts.

## Answers

| answer | meaning |
|---|---|
| `yes` | a plan exists and every hard constraint on it can be evaluated |
| `yes_if_facts` | a plan exists, but facts its hard constraints need are not recorded |
| `not_within_depth` | no plan within the search depth; deeper plans were not searched |
| `no` | the starting state already breaks a hard invariant |
| `undetermined` | the search budget ran out; nothing is known either way |

| basis | meaning |
|---|---|
| `observed` | every fact used was seen directly, or is a declared closed-world default |
| `depends_on_reports` | at least one fact is only reported |
| `depends_on_assumptions` | at least one fact is assumed, or an unrecorded field was read as absent (by a precondition or by a propagation rule) |
| `hypothetical` | the answer uses a what-if value |

Propagation rules are applied to the recorded state before the first step and again after
every step. Facts they read that can affect the plan, the goal or a hard constraint count
toward the basis whether or not the rule fired, and a recorded fact counts even when some
rule could overwrite it. A field nobody recorded is flagged when a rule tests it, unless
something fills it later on the path; an `exists` or `missing` test always counts. A rule
whose relation stayed inactive was never tested, so only that relation's `active` field
matters. Values the rules actually produced are listed under `derived`.

## The ledger

A world is an ordered list of entries: `entity`, `relation`, `claim`, `closed`, `action`,
`schema`, `constraint`, `rule`, `goal`, `retract`. Each claim carries `evidence`
(`observed`, `reported`, `assumed`) and a `source`. A `closed` entry declares that a search
was complete, so missing values of that field mean a stated default rather than "unknown".

Worlds are stored as JSON-lines files. Revisions are a hash chain over the entries, so a
handle `id@revision` names exactly one state of the ledger, the same entries give the same
revision anywhere, and every answer can be recomputed later. Writes name the revision they
were based on and are refused if the world has moved on.

See [`src/abacist/world.py`](src/abacist/world.py) for the full entry format.

## MCP server

```bash
abacist-mcp --root ./worlds
```

It speaks MCP over stdio (protocol 2026-07-28, with fallback for older clients through the
SDK) and exposes ten tools: `world_new`, `world_list`, `world_record`, `world_show`,
`ask_reachable`, `ask_without`, `ask_what_if`, `check_constraints`, `simulate`,
`abacist_guide`.

Usage guides ship as skills through the MCP Skills extension
(`io.modelcontextprotocol/skills`): `abacist-basics`, `abacist-code-changes`,
`abacist-story-threads`, `abacist-decisions`. Hosts that support skills load only their names
and descriptions until needed; other hosts can read them with `abacist_guide`.

Searches can take a while. With the MCP Tasks extension (`io.modelcontextprotocol/tasks`),
a search tool call (`ask_reachable`, `ask_without`, `ask_what_if`, `simulate`) that is still
running after two seconds (`--task-after`) is handed back as a task, if the client declared
the extension on that call; the client polls `tasks/get` and can stop the search with
`tasks/cancel`. Shorter calls, and calls from clients without the extension, are answered
directly. Tasks are kept in memory by the server process: they live an hour from creation
and end with the server. A cancelled or expired search stops at its next step rather than
running on in the background.

Example client configuration (adjust to your host):

```json
{"mcpServers": {"abacist": {"command": "abacist-mcp", "args": ["--root", "/path/to/worlds"]}}}
```

## Limits

- Abacist checks consistency, not modelling. A wrongly written action gives a wrong answer
  that is consistent with it.
- Search is exhaustive within a budget. It suits a handful of actors and a few steps at a
  time; large models come back `undetermined`.
- It has no probabilities. Costs are what you give it.
- Tasks do not survive a server restart, and a task never asks for input while it runs.

## Development

```bash
python -m unittest discover -s tests     # with PYTHONPATH=src, or after pip install -e .
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
