---
name: abacist-code-changes
description: Use Abacist for multi-step releases, migrations, and software changes involving several agents or dependencies. Skip for a one-step edit to one file or an answer you can verify in a single read.
---

# Code changes with Abacist

Use search, tests, type checks, and logs to establish facts. Abacist keeps what they showed
and checks plans against it. Read abacist-basics first.

## What to model

- Entities: services, modules, files, configs, tables, environments, agents.
- Claims: what a tool showed. The source is the command and the relevant output line:
  `"source": "rg -n 'def load_config' -> src/app/config.py:41"`.
  If you only believe something ("this function is unused"), record it as `assumed`, or go
  and check first.
- Closed world: only after a search over the whole scope, e.g. "no other callers" after a
  repository-wide search. State the search in `source`.
- Actions: the steps you might take (migrate, deploy, flip a flag, delete). Mark steps that
  cannot be undone in the label.
- Path invariants (`"scope": "path"`): what must stay true at every step - "every running
  service can read the current schema", "the build passes", "no request path returns 500".
- Migration prerequisites: if both services must confirm compatibility before migration,
  require both checks in the migration action's `pre`.

  ```json
  {"kind": "action", "id": "migrate", "actor": "dba",
   "pre": [["var.api_compatible", "eq", true], ["var.worker_compatible", "eq", true]],
   "effects": [["var.migrated", "set", true]]}
  ```

  Each tick evaluates `pre` on its starting state. The checks may run together in an earlier
  tick. With only a final constraint requiring both checks, the checks and the migration can
  run on the same tick.

Anchor a claim to the relevant lines of a saved tool result.

```json
{"kind": "claim", "id": "c_api_ready", "ref": "entity.api.ready", "value": true,
 "evidence": "observed", "source": "The readiness probe passed for the candidate build.",
 "anchors": [{"path": "checks/readiness.log", "lines": [2, 4], "section": "Candidate probe"}]}
```

Pass the directory containing `checks` to the anchor check. Record the returned `actualSha256`
to check later whether those lines changed.

## Questions that pay off

- Order of a migration: `ask_reachable` with the target state as goal and the invariants as
  path constraints. The plan is an order that never breaks them, or the gaps say why none exists.
- Is it safe to delete X: goal "X deleted" with an invariant over its callers. If the answer
  rests on `absent` or `assumed` facts, the caller list was never checked.
- Two agents at once: give each agent's steps its `actor`. Use `ask_concurrent` to find
  the earliest proven tick, or `simulate` with `concurrent=true` to explore branches.
  Steps that write what the other reads cannot share a tick.
- Impact of a change: `ask_what_if` with the changed field; read `constraintChanges`.

## Keep it small

A handful of components and steps is the right size. Abacist searches exhaustively, so large
models hit the state budget and come back `undetermined`. Model the part you are about to
change, not the whole system.
