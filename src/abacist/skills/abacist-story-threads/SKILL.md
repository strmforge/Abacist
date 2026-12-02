---
name: abacist-story-threads
description: Use Abacist to track who knows what, parallel story threads, and continuity across scenes. Skip when a single read settles the question or the task is a straightforward edit to one scene.
---

# Story threads with Abacist

Read abacist-basics first. Abacist will not invent plot. You or the author propose what
characters do; Abacist checks what follows from it.

## What to model

- Entities: characters (`type: person`), places, objects.
- Established facts: claims whose source is the chapter or note that established them,
  e.g. `"source": "chapter 3, the letter scene"`. Plans not yet written are `assumed`.
- Knowledge: one attribute per character and fact, `entity.<who>.knows:<fact>`. A `tell`
  schema (speaker, listener, fact) moves knowledge; a lie sets a different value.
  Declare `closed` for `knows:<fact>` when the list of who was told is complete, so that
  "does not know" is a fact rather than a gap.
- Actions per character, with an `actor`, preconditions (what they must know, have, or where
  they must be) and effects.
- Path invariants for continuity: "one person cannot be in two places", "a character cannot
  act on a fact before learning it".

Anchor facts about who saw or learned something to the passage that establishes it.

```json
{"kind": "claim", "id": "c_letter_read", "ref": "entity.courier.knows_letter", "value": true,
 "evidence": "observed", "source": "The courier reads the letter in the departure scene.",
 "anchors": [{"path": "draft/chapter-03.md", "lines": [24, 27], "section": "Departure"}]}
```

Use the directory containing `draft` as the base when checking a revised manuscript.
Save the returned `actualSha256` when you want to compare this passage after later edits.

## Questions that pay off

- Does this thread move without the protagonist? `ask_without(goal, actor=<protagonist>)`.
- When can the reveal happen at the earliest, and who must tell whom first? `ask_reachable`.
- What happens if someone lies or keeps silent? `ask_what_if` on the knowledge field.
- Several characters acting in the same stretch of time: `simulate` with `concurrent=true`.
- Before writing a scene: `check_constraints` with the scene's state, so a character does not
  use knowledge they do not have yet.

## Limits

Abacist checks the threads you write down; it does not notice a thread you never modelled.
Interest, emotion and pacing are outside it.
