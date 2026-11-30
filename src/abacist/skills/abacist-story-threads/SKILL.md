---
name: abacist-story-threads
description: Use Abacist when planning fiction or any story with several characters - who knows what, which threads move without the protagonist, where plans collide, and whether a scene contradicts what was already established.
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
