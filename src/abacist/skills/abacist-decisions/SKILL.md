---
name: abacist-decisions
description: Use Abacist when a decision depends on facts you do not have yet - to see which unknowns actually change the decision, and which are not worth finding out.
---

# Decisions under missing facts

Read abacist-basics first.

## Model

- Options are actions (with costs). Requirements are hard constraints.
- Known facts are claims with sources. Unknowns are simply not recorded: Abacist lists them
  under `missingFacts` when an option depends on them.

## Method

1. `ask_reachable` for the goal. If the answer rests on `assumed` facts or lists
   `missingFacts`, the decision is open.
2. For each unknown, run `ask_what_if` once per plausible value.
3. If the chosen plan and its cost are the same for every value, the unknown does not matter
   for this decision: decide now and say so.
4. If they differ, that unknown is worth finding out first. Find it out, record it with its
   source, and ask again.
5. Report the decision together with the facts it rests on (`dependsOn`) and their evidence.

## Limits

Abacist compares plans by the costs you give it; it has no probabilities. When the values of
an unknown are not equally likely, say which ones you weighed and why.
