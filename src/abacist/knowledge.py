"""Who knows what: a knowledge layer stored in ordinary `WorldState` fields.

Each agent's belief about a fact lives in the agent entity's attributes:
    entity.<agent>.knows:<fact>       believed value
    entity.<agent>.heard_from:<fact>  source (another agent id, or a tag such as "observed")
    entity.<agent>.learned_at:<fact>  clock tick when the belief was last set
The fact's actual value, when the story has one, lives in `var.truth:<fact>`.

Not knowing is explicit here: a missing belief means "this agent does not know", which
`does_not_know` tests as true. It is not the engine's "unknown/missing evidence" state.
Whether a belief is right is a separate question answered by `knowledge_table`.

All helpers return plain predicates and effects, so they work inside `Action`s,
`ActionSchema`s, `simulate`, `plan` and the concurrent operators without any core change.
Agent ids must not contain "."; fact ids may contain anything except whitespace.
"""
from __future__ import annotations

from typing import Any

from .schemas import ActionSchema, ParamDomain
from .core import StateEffect, StatePredicate, WorldState

_BELIEF = "knows:"
_SOURCE = "heard_from:"
_TIME = "learned_at:"


def _check_ids(agent: str | None, fact: str) -> None:
    if agent is not None and "." in agent:
        raise ValueError(f"Agent id must not contain '.': {agent!r}")
    if not fact or any(ch.isspace() for ch in fact):
        raise ValueError(f"Fact id must be non-empty and contain no whitespace: {fact!r}")


def belief_ref(agent: str, fact: str) -> str:
    _check_ids(agent, fact)
    return f"entity.{agent}.{_BELIEF}{fact}"


def source_ref(agent: str, fact: str) -> str:
    _check_ids(agent, fact)
    return f"entity.{agent}.{_SOURCE}{fact}"


def learned_at_ref(agent: str, fact: str) -> str:
    _check_ids(agent, fact)
    return f"entity.{agent}.{_TIME}{fact}"


def truth_ref(fact: str) -> str:
    _check_ids(None, fact)
    return f"var.truth:{fact}"


# ------------------------------------------------------------------ predicates
def knows(agent: str, fact: str) -> StatePredicate:
    """The agent holds some belief about the fact (right or wrong)."""
    return StatePredicate(belief_ref(agent, fact), "exists")


def does_not_know(agent: str, fact: str) -> StatePredicate:
    return StatePredicate(belief_ref(agent, fact), "missing")


def believes(agent: str, fact: str, value: Any = True) -> StatePredicate:
    return StatePredicate(belief_ref(agent, fact), "eq", value)


def believes_truth(agent: str, fact: str) -> StatePredicate:
    """The agent's belief equals the fact's actual value (unknown if the truth is not modelled)."""
    return StatePredicate(belief_ref(agent, fact), "eq_ref", truth_ref(fact))


# ------------------------------------------------------------------ effects
def learn_effects(agent: str, fact: str, value: Any, source: str = "observed") -> list[StateEffect]:
    return [
        StateEffect(belief_ref(agent, fact), "set", value),
        StateEffect(source_ref(agent, fact), "set", source),
        StateEffect(learned_at_ref(agent, fact), "set_ref", "clock.tick"),
    ]


def tell_effects(speaker: str, listener: str, fact: str) -> list[StateEffect]:
    """The listener takes over the speaker's belief, right or wrong."""
    return [
        StateEffect(belief_ref(listener, fact), "set_ref", belief_ref(speaker, fact)),
        StateEffect(source_ref(listener, fact), "set", speaker),
        StateEffect(learned_at_ref(listener, fact), "set_ref", "clock.tick"),
    ]


def lie_effects(speaker: str, listener: str, fact: str, told_value: Any) -> list[StateEffect]:
    """The listener is told a specific value, whatever the speaker believes."""
    return [
        StateEffect(belief_ref(listener, fact), "set", told_value),
        StateEffect(source_ref(listener, fact), "set", speaker),
        StateEffect(learned_at_ref(listener, fact), "set_ref", "clock.tick"),
    ]


def forget_effects(agent: str, fact: str) -> list[StateEffect]:
    return [
        StateEffect(belief_ref(agent, fact), "set", None),
        StateEffect(source_ref(agent, fact), "set", None),
        StateEffect(learned_at_ref(agent, fact), "set", None),
    ]


def tell_schema(
    schema_id: str = "tell",
    *,
    speaker_kind: str,
    listener_kind: str | None = None,
    facts: tuple[str, ...],
    cost: float = 1.0,
    repeatable: bool = False,
) -> ActionSchema:
    """`speaker` tells `listener` what they believe about `fact`, if the listener does not know yet."""
    for f in facts:
        _check_ids(None, f)
    return ActionSchema(
        id=schema_id,
        label="{speaker} tells {listener}: {fact}",
        params={
            "speaker": ParamDomain(kind=speaker_kind),
            "listener": ParamDomain(kind=listener_kind or speaker_kind),
            "fact": ParamDomain(values=tuple(facts)),
        },
        actor="{speaker}",
        preconditions=[
            StatePredicate("entity.{speaker}." + _BELIEF + "{fact}", "exists"),
            StatePredicate("entity.{listener}." + _BELIEF + "{fact}", "missing"),
        ],
        effects=[
            StateEffect("entity.{listener}." + _BELIEF + "{fact}", "set_ref", "entity.{speaker}." + _BELIEF + "{fact}"),
            StateEffect("entity.{listener}." + _SOURCE + "{fact}", "set", "{speaker}"),
            StateEffect("entity.{listener}." + _TIME + "{fact}", "set_ref", "clock.tick"),
        ],
        cost=cost,
        repeatable=repeatable,
        distinct=(("speaker", "listener"),),
    )


# ------------------------------------------------------------------ setup and reading
def seed_knowledge(
    state: WorldState,
    beliefs: dict[str, dict[str, Any]],
    *,
    truth: dict[str, Any] | None = None,
    source: str = "initial",
) -> WorldState:
    """Return a copy of `state` with initial beliefs (agent -> fact -> value) and truths."""
    out = state.clone()
    for agent, facts in beliefs.items():
        if agent not in out.entities:
            raise KeyError(f"Unknown agent entity: {agent!r}")
        for fact, value in facts.items():
            _check_ids(agent, fact)
            attrs = out.entities[agent].attrs
            attrs[_BELIEF + fact] = value
            attrs[_SOURCE + fact] = source
            attrs[_TIME + fact] = out.clock.tick
    for fact, value in (truth or {}).items():
        _check_ids(None, fact)
        out.vars["truth:" + fact] = value
    return out


def knowledge_table(state: WorldState, agents: list[str] | None = None, facts: list[str] | None = None) -> list[dict[str, Any]]:
    """One row per (agent, fact): belief, truth and whether the belief is right.

    status: "correct" | "mistaken" (belief differs from the modelled truth) |
            "truth_not_modelled" (agent believes something, the truth is not in the state) |
            "does_not_know".
    """
    known_facts = set()
    for ent in state.entities.values():
        for k in ent.attrs:
            if k.startswith(_BELIEF):
                known_facts.add(k[len(_BELIEF):])
    for k in state.vars:
        if k.startswith("truth:"):
            known_facts.add(k[len("truth:"):])
    fact_list = sorted(facts if facts is not None else known_facts)
    if agents is None:
        agent_list = sorted(eid for eid, e in state.entities.items()
                            if any(k.startswith(_BELIEF) for k in e.attrs))
    else:
        agent_list = list(agents)
    rows = []
    for agent in agent_list:
        attrs = state.entities[agent].attrs if agent in state.entities else {}
        for fact in fact_list:
            belief = attrs.get(_BELIEF + fact)
            has_truth = ("truth:" + fact) in state.vars
            truth = state.vars.get("truth:" + fact)
            if belief is None:
                status = "does_not_know"
            elif not has_truth:
                status = "truth_not_modelled"
            else:
                status = "correct" if belief == truth else "mistaken"
            rows.append({
                "agent": agent,
                "fact": fact,
                "belief": belief,
                "truth": truth if has_truth else None,
                "status": status,
                "heardFrom": attrs.get(_SOURCE + fact),
                "learnedAt": attrs.get(_TIME + fact),
            })
    return rows


def who_knows(state: WorldState, fact: str) -> list[str]:
    return [r["agent"] for r in knowledge_table(state, facts=[fact]) if r["status"] != "does_not_know"]


def misbeliefs(state: WorldState) -> list[dict[str, Any]]:
    return [r for r in knowledge_table(state) if r["status"] == "mistaken"]


def knowledge_changes(before: WorldState, after: WorldState) -> list[dict[str, Any]]:
    """Beliefs that appeared, changed or disappeared between two states."""
    b = {(r["agent"], r["fact"]): r for r in knowledge_table(before)}
    a = {(r["agent"], r["fact"]): r for r in knowledge_table(after)}
    out = []
    for key in sorted(set(a) | set(b)):
        rb, ra = b.get(key), a.get(key)
        vb = rb["belief"] if rb else None
        va = ra["belief"] if ra else None
        if vb != va:
            out.append({
                "agent": key[0], "fact": key[1], "before": vb, "after": va,
                "heardFrom": ra["heardFrom"] if ra else None,
                "statusAfter": ra["status"] if ra else "does_not_know",
            })
    return out
