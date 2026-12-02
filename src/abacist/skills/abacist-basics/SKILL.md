---
name: abacist-basics
description: Use Abacist to record evidence, model actions and constraints, and ask what is reachable. Read before the first Abacist call. Skip for one-step edits, one-person work with settled facts, or questions a single read answers.
---

# Abacist basics

Abacist exposes 14 MCP tools. You put facts and rules in; it answers what can happen,
what is missing, and what each answer rests on. It never fills a gap for you.

## When to skip Abacist

Work directly when one step in one file resolves the task, a single person can do it and
the relevant facts are settled, or reading the source once gives you the answer.

Build a ledger when several people or work streams move in parallel, steps must happen in
order, reported or assumed facts could change a decision, the work will pass to another
agent or session, or the plan needs repeated revisions. Budget time to check and model
the facts before running the tools.

## 1. Open or create a world

- Use `world_list` to find current handles or `world_new(title)` to create a world.
- When handing a world to another agent, pass the response's `world` field verbatim.
  It contains the complete `id@revision`, including the ID suffix and the full revision.
  If a handle is incomplete, recover the original `world` field from the previous response.
  The error can show a current handle for reference.
- Read a historical revision with its complete handle. To write, use the handle you last
  read. If it is stale, use `world_list` or `abacist list` to find the current handle,
  inspect it, and reconsider the proposed change.

## 2. Record what you know, with where it came from

One `world_record` call takes a list of entries:

```json
[
  {"kind": "entity", "id": "api", "type": "service"},
  {"kind": "claim", "id": "c1", "ref": "entity.api.version", "value": 3,
   "evidence": "observed", "source": "GET /health returned version 3"}
]
```

- `evidence` is `observed` (you saw it: a tool output, a file line, a measurement),
  `reported` (someone said so) or `assumed` (taken as given). Do not mark something
  `observed` unless you actually saw it in this work.
- `source` says exactly where: the command and its output, the file and line, who said it.
- To correct a fact, add a new claim with `"supersedes": ["c1"]`, or a `retract` entry.
  Never record a second, different value without superseding: the two will be reported as
  contested and the field becomes unknown.
- References: `var.<name>`, `entity.<id>.<attr>`, `rel.<id>.active|weight|<attr>`.
- Every entry's `id` uses ASCII letters, digits, `_`, `-` and `:` only, starts with a letter,
  digit or `_`, and has at most 128 characters. No dots: dots separate the parts of a
  reference (`c_db_1`, not `db.c1`).

### Source anchors

Use a claim's optional `anchors` list to point back to the exact source. Each anchor has a
`path`, optional inclusive `lines` `[first, last]` starting at 1, an optional `section`
label, and an optional 64-digit hexadecimal `sha256`. The ledger stores the path as given
and checks only the format at record time. Prefer paths relative to the source directory
so the same ledger works on another machine. `dependsOn` includes anchor locations with their
source claims. The raw ledger entries retain the hashes.

To verify, call `world_check_anchors(world, base_dir)` or run
`abacist check-anchors <handle> --base-dir ./sources`. Pass a complete world handle. The check
reports each recorded anchor at that revision, including historical claims in that revision.
It reads only regular files whose resolved paths stay inside `base_dir`, up to 4 MiB per file,
and leaves the ledger intact.

MCP anchor checks are disabled by default. If the tool rejects your directory, ask the
server operator to allow it with `abacist-mcp --anchor-root <directory>`. The operator can
repeat `--anchor-root`. The MCP `base_dir` must resolve to an allowed root or a subdirectory.

The check decodes the file as UTF-8, changes CRLF and lone CR to LF (`\n`), and hashes the
UTF-8 bytes of the selected lines or the whole file. A selected line includes its LF if it had
a line ending. A trailing LF adds no extra line. The UTF-8 BOM, if present, is part of the text.
`section` is a label for the reader.
Results include `unchanged`, `changed`, `missing`, `lines_out_of_range` and `no_hash`.
An escaping path returns `outside_base`. Other read failures use `not_a_file`, `too_large`,
`invalid_utf8` or `unreadable`. A readable selection reports `actualSha256`, even if you
have yet to record a hash.

### From the command line

Choose one source for `abacist record`. Give a JSON file, use `-` or omit the source
to read stdin, or pass a literal JSON list with `--entries-json`.
The following commands replace claim `c1` about `var.ready`. Use the exact `world`
field from your own response and the entries you want to record.

In Git Bash or PowerShell 7, pass the JSON in a single-quoted argument.

```bash
abacist record 'release-rehearsal-a1b2c3@94e00df5b5e4856c' --entries-json '[{"kind":"claim","id":"c2","ref":"var.ready","value":true,"evidence":"observed","source":"check output \"passed\"","supersedes":["c1"]}]'
```

In Windows PowerShell 5.1, use `--%` before the JSON option to pass the quotes through.

```powershell
abacist record 'release-rehearsal-a1b2c3@94e00df5b5e4856c' --% --entries-json "[{\"kind\":\"claim\",\"id\":\"c2\",\"ref\":\"var.ready\",\"value\":true,\"evidence\":\"observed\",\"source\":\"check output \\\"passed\\\"\",\"supersedes\":[\"c1\"]}]"
```

### Unknown is not false

A field nobody recorded is unknown. If you checked everything and the answer is "none", say
so with a `closed` entry and the search you did:

```json
{"kind": "closed", "id": "k1", "entity_type": "module", "attr": "calls_old_api",
 "default": false, "source": "searched the whole repository for old_api(: no other hits"}
```

## 3. Describe what can be done and what must stay true

- `action`: `{"id", "actor", "pre": [[ref, op, value]], "effects": [[ref, op, value]], "cost",
  "repeatable"}`. Predicate ops: eq neq gt gte lt lte in exists missing, and `*_ref` forms
  comparing two refs. Effect ops: set add set_ref add_ref max_ref.
- `repeatable` defaults to `false`: an action is used at most once in a plan. Set it to `true`
  for things that can happen again (a step on a counter, another payment, a retry).
- `schema`: one action for every combination of parameters, e.g. anyone of type person can
  tell anyone else; placeholders `{name}` are filled in.
- `constraint` with `"scope": "path"`: must hold in every state (an invariant).
  With `"scope": "final"` (default): judged on the end state only. Put requirements
  that must hold before an action in that action's `pre`. In concurrent planning,
  all `pre` checks use the state at the start of the tick.
- `goal`: `{"id", "when": [...]}`.
- `rule`: `{"id", "relation_type", "source_when", "target_when", "effects"}` fires along every
  relation of that type (`{src}`, `{dst}` are bound), once after every step. By default it is a
  reaction: it does not run on the recorded state, so an action can still come first ("if
  the guard is missing when trouble starts, the system fails"). Add `"settle": true` for a
  standing derivation that is already true of the recorded facts ("an approved request is
  ready"); such a rule may only assign values (set, set_ref, max_ref), never add. Answers list
  `startOverwrites` (a settle rule changed a recorded value) and `startWriteConflicts` (the
  result depends on which settle rule runs first): resolve those before relying on the answer.
  `planWriteConflicts` gives the same details for conflicts after a plan step.
  `"orderVerified": false` means the order check reached its budget. A boolean `true`
  and a number `1` count as different values. When `dependsOnRuleOrder` is true,
  another rule numbering could change the answer. The flag keeps conflicts already found
  if a search without a plan runs out of budget.

## 4. Ask

- `ask_reachable(world, goal)`: answer, plan, `dependsOn` (weakest fact first), `basis`,
  `missingFacts`, `otherMissingFacts`, `contested`. `dependsOn` includes facts that
  propagation rules test. Values those rules produced are listed under `derived`.
- `ask_concurrent(world, goal)` reports earliest reachable `minTicks` and earliest proven
  `minProvenTicks` when different actors can act in the same tick. Read the actions grouped
  by tick in `plan.steps`, and check `fasterUnprovenPlan` for a faster route that still needs
  facts or conflict resolution. A proven plan may rely on reported facts in `dependsOn`.
  `max_joint_steps` caps legal combinations per state (1 to 16,384, default 4,096).
  If `search.truncated` is true, the two tick counts apply only to routes found.
  See `search.stateBudgetTruncated` and
  `search.jointStepEnumerationTruncated` for which limits were reached.
- `ask_without(world, goal, actor)`: does it still happen if this actor does nothing?
- `ask_what_if(world, changes, goals)`: what changes if some facts were different.
- `check_constraints(world)`: what holds now.
- `simulate(world, horizon)`: every course of events for a few steps.

For either reachability query:

- Check `missingFacts` for gaps in the goal, hard constraints and dependencies of actions
  or rules feeding them. `otherMissingFacts` lists the remaining gaps. A missing fact
  relevant to one route may be unnecessary on another.
- Use `preconditionBlockers.conditions` on a negative or conditional answer. A listed action
  was never legal in an examined state where it was still available. Read each condition's
  `outcomes` and examples for the actual values, sources and evidence. Some conditions
  can be true on their own while the action as a whole remains blocked. If `searchTruncated`
  is true, describe only the part searched. `omittedConditions` counts further rows
  beyond the displayed conditions. Check any `pendingHardFacts` on the plan as well.
- Read `earliest.reachable` and `earliest.proven` separately. Each gives the ticks, a route
  (`planField` or `actionsByTick`), and the `reported` and `assumed` references it uses.
  A proven route can rely on either kind of fact. A `null` tier means no witness was found
  within the search. With `search.truncated`, qualify any reported tick count accordingly.

### Long searches

A search still running after `wait_seconds` (default 20) answers
`{"job": <id>, "status": "working"}` instead and keeps running. Call `job_status(job)` every
few seconds until the status is `completed` (the answer is under `result`), `failed` or
`cancelled`; `job_cancel(job)` stops it, and `job_status` then shows that it stopped. Pass
`wait_seconds: 0` to start a long search in the background at once. Hosts that support MCP
tasks may handle this for you. Jobs end when the Abacist server stops.

The server runs only a few searches at once. A job may first be `queued` (with its
`queuePosition`); it starts by itself when a slot frees. If the server answers "busy", every
slot and the queue are taken: wait a little and try again, or cancel a search you no longer
need.

Without MCP, the `abacist` command does the same work (`abacist --help`): for example
`abacist record <world> entries.json`, `abacist ask <world> <goal>`, or
`abacist ask-concurrent <world> <goal> --max-ticks 3 --max-joint-steps 4096`. It prints JSON,
and `--max-seconds` limits a foreground search.

## 5. Report honestly

- `yes` with basis `observed`: you may state it as established, citing the plan.
- `yes` with `depends_on_reports` or `depends_on_assumptions`: state the condition. Name the
  weakest facts from `dependsOn`.
- `yes_if_facts`: not established. List `pendingHardFacts` as open questions.
- `not_within_depth`: no plan within the searched depth. For `undetermined`, explain whether
  a budget cut the search short or rule-order conflicts left reachability unresolved.
- Start with `missingFacts` and the `contested` facts relevant to the question. Look them
  up with your own tools or ask the user. Record what you found with its source and ask again.

Abacist checks consistency, not modelling. If an action or rule is written wrongly, the answer
follows the mistake. Keep models small and look at the plan before relying on it.
