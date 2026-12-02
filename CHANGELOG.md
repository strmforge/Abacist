# Changelog

## 0.2.0 (2026-12-02)

- Reachability answers now put goal-related gaps in `missingFacts` and the remaining gaps
  in `otherMissingFacts`. Consumers that need the former broad list should read both fields.
  The scan follows concrete rule bindings and includes missing inputs used by reference
  effects.
- Negative and conditional reachability answers report `preconditionBlockers` from the
  states the search examined. Entries identify the action, condition, observed outcomes
  and example values with their evidence. Truncated searches mark the limited coverage.
- Serial and concurrent queries add `earliest.reachable` and `earliest.proven`. Each
  identifies its witness and lists its `reported` and `assumed` dependencies next to the
  tick count. Serial queries now look past conditional witnesses for an earliest proof.
- Claims can carry source `anchors` with a path, optional line range and section, and an
  optional SHA-256. In `dependsOn`, source claims include their anchor locations. Use
  `abacist check-anchors` or the MCP tool `world_check_anchors` to check source files against
  a pinned world revision without changing the ledger.
- MCP anchor checks are disabled by default. The server operator can repeat
  `abacist-mcp --anchor-root DIR` to allow checks in specific directories. The resolved
  `base_dir` for a check must be at or below an allowed root.
- The usage guides and README explain when the cost of setting up a ledger is worthwhile
  and when to do the work directly.

## 0.1.0 (2026-12-02)

### Ledger behavior

- By default, propagation skips the recorded start (tick 0). Add `"settle": true`
  to run a standing rule at the start. Settling effects must assign values. Rules
  still run after each step. Planning, simulation and constraint checks use the
  same starting state.
- The engine reports a write conflict when changing the execution order of rule firings
  in the same round changes a field's value. Conflicts include the values actually written.
  `orderVerified: false` marks a group whose order check exhausted its budget.
  Equality follows JSON values. Relation weights are compared without rounding.

### Answers

- `startOverwrites` lists recorded values replaced by a settling rule.
  `startWriteConflicts` lists conflicts during settlement. `dependsOnRuleOrder` identifies
  results that can depend on rule ordering. `planWriteConflicts` includes the step, hop,
  writes and verification flag for the shown plan. Simulations count affected branches in
  `branchesWithWriteConflicts`. Search results count affected steps in `writeConflictSteps`.
  Both reachability queries return `undetermined` when the search found no plan and
  encountered rule-order conflicts.
  Python counterfactuals also report the flag in `goalDelta`, and Python plans can report
  `unknown_rule_order` when conflicts leave hard-constraint proof uncertain.
- Concurrent planning keeps searching past an early conditional witness for a proven
  route. `minTicks` and `minProvenTicks` distinguish the two minima. The Python API adds
  `provenPlans`, `firstInvariantViolationDepth` and `reachable_relaxed_constraints` for
  witnesses that depend on allowing known hard violations. The state and joint-step budgets
  have separate flags, `stateBudgetTruncated` and `jointStepEnumerationTruncated`.
- The thirteenth MCP tool, `ask_concurrent`, and `abacist ask-concurrent` expose concurrent
  planning with a shared answer. `provenReachable` and `reachabilityStatus` describe proof
  under the recorded model. The `plan` groups actions by tick. `fasterUnprovenPlan` includes
  the gaps and evidence for a faster conditional route when one is found.

### Interfaces

- The `abacist` CLI reads and writes the same ledgers as MCP and emits JSON answers.
  `--max-seconds` stops a foreground search cooperatively.
- MCP and the CLI require a complete `id@revision` for reads and writes. When an
  incomplete handle identifies a world, the error includes its current complete handle.
  For handoffs, pass the original `world` field verbatim.
- `abacist record --entries-json` takes a literal JSON list as an alternative to
  a file or standard input. The same entries at the same revision produce the same handle.
- MCP and CLI concurrent queries accept `max_joint_steps` from 1 to 16,384 per state,
  with a default of 4,096.
- Long MCP searches can return a job id after `wait_seconds`. Use `job_status` to retrieve
  the answer and `job_cancel` to stop the search. Servers also support native MCP tasks
  when the client requests them. Jobs and tasks end with the server process.

### Packaging

- Both MCP launchers print the installation command when the MCP extra is missing.
- The source distribution includes the changelog, examples, and test helpers.

## 0.1.0.dev0

Initial public source version with the Python planning and simulation engine, a revisioned
ledger, MCP tools for recording and querying worlds, and usage guides.
