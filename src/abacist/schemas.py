"""Parameterised action schemas, grounded into ordinary `core.Action` objects.

A schema states an action once for every combination of its parameters, e.g.
"anyone who knows where the store is can open it" instead of one hand-written action per
person. Grounding substitutes `{param}` placeholders in the actor, label, predicate and
effect references, and in predicate/effect values that are strings. The result is a plain
list of `Action`s, so `simulate`, `plan` and the concurrent operators use them unchanged.

Parameter domains are resolved against a `WorldState`:
  - `ParamDomain(kind="person")`  -> ids of entities whose `kind` is "person";
  - `ParamDomain(values=(...))`  -> an explicit list (facts, places, amounts, ...);
  - `ParamDomain(entity_ids=(...))` -> explicit entity ids.
Grounding is pure and deterministic: parameters are expanded in declaration order and values
in sorted order. Ids look like `open_store[keeper=a;store=s1]`, so they never contain commas.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

from .core import Action, StateEffect, StatePredicate, WorldState


@dataclass(frozen=True)
class ParamDomain:
    kind: str | None = None
    values: tuple[Any, ...] | None = None
    entity_ids: tuple[str, ...] | None = None

    def resolve(self, state: WorldState) -> list[Any]:
        given = [x is not None for x in (self.kind, self.values, self.entity_ids)]
        if sum(given) != 1:
            raise ValueError("ParamDomain needs exactly one of kind / values / entity_ids")
        if self.kind is not None:
            return sorted(eid for eid, e in state.entities.items() if e.kind == self.kind)
        if self.entity_ids is not None:
            missing = [eid for eid in self.entity_ids if eid not in state.entities]
            if missing:
                raise KeyError(f"Unknown entity ids in parameter domain: {missing}")
            return sorted(self.entity_ids)
        return sorted(self.values, key=lambda v: (type(v).__name__, str(v)))


@dataclass
class ActionSchema:
    id: str
    label: str
    params: dict[str, ParamDomain]
    actor: str = "system"
    preconditions: list[StatePredicate] = field(default_factory=list)
    effects: list[StateEffect] = field(default_factory=list)
    cost: float = 1.0
    repeatable: bool = False
    tags: tuple[str, ...] = ()
    # Groups of parameters that must take pairwise different values (e.g. speaker != listener).
    distinct: tuple[tuple[str, ...], ...] = ()


def _fill(template: Any, binding: dict[str, Any]) -> Any:
    if not isinstance(template, str):
        return template
    if template.startswith("{") and template.endswith("}") and template[1:-1] in binding:
        # A value that is exactly one placeholder keeps the bound value's type.
        return binding[template[1:-1]]
    out = template
    for name, val in binding.items():
        out = out.replace("{" + name + "}", str(val))
    return out


def _check_placeholders(schema: ActionSchema) -> None:
    import re
    names = set(schema.params)
    texts = [schema.actor, schema.label]
    for p in schema.preconditions:
        texts += [p.ref, p.value if isinstance(p.value, str) else ""]
    for e in schema.effects:
        texts += [e.ref, e.value if isinstance(e.value, str) else ""]
    used = set()
    for txt in texts:
        used |= set(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", txt))
    unknown = used - names - {"src", "dst", "rel"}
    if unknown:
        raise ValueError(f"Schema {schema.id!r} uses undeclared parameters: {sorted(unknown)}")
    for group in schema.distinct:
        bad = [g for g in group if g not in names]
        if bad:
            raise ValueError(f"Schema {schema.id!r} distinct group names undeclared parameters: {bad}")


def ground_schema(schema: ActionSchema, state: WorldState, *, max_groundings: int = 10_000) -> dict[str, Any]:
    """Ground one schema against `state`. Returns actions plus an audit of the expansion."""
    _check_placeholders(schema)
    names = list(schema.params)
    domains = [schema.params[n].resolve(state) for n in names]
    space = 1
    for d in domains:
        space *= len(d)
    actions: list[Action] = []
    skipped_distinct = 0
    truncated = False
    for combo in itertools.product(*domains):
        binding = dict(zip(names, combo))
        if any(len({binding[g] for g in group}) < len(group) for group in schema.distinct):
            skipped_distinct += 1
            continue
        if len(actions) >= max_groundings:
            truncated = True
            break
        suffix = ";".join(f"{n}={binding[n]}" for n in names)
        actions.append(Action(
            id=f"{schema.id}[{suffix}]",
            label=str(_fill(schema.label, binding)),
            actor=str(_fill(schema.actor, binding)),
            preconditions=[StatePredicate(str(_fill(p.ref, binding)), p.op, _fill(p.value, binding))
                           for p in schema.preconditions],
            effects=[StateEffect(str(_fill(e.ref, binding)), e.op, _fill(e.value, binding))
                     for e in schema.effects],
            cost=schema.cost,
            repeatable=schema.repeatable,
            tags=tuple(schema.tags) + (f"schema:{schema.id}",),
        ))
    return {
        "schemaId": schema.id,
        "parameterSpaceSize": space,
        "skippedByDistinct": skipped_distinct,
        "groundedCount": len(actions),
        "truncated": truncated,
        "actions": actions,
    }


def ground_all(schemas: list[ActionSchema], state: WorldState, *, max_groundings: int = 10_000) -> dict[str, Any]:
    """Ground several schemas; action ids must stay unique across schemas."""
    actions: list[Action] = []
    audits = []
    for schema in sorted(schemas, key=lambda s: s.id):
        res = ground_schema(schema, state, max_groundings=max_groundings)
        audits.append({k: v for k, v in res.items() if k != "actions"})
        actions.extend(res["actions"])
    ids = [a.id for a in actions]
    if len(ids) != len(set(ids)):
        raise ValueError("Grounded action ids collide; give schemas distinct ids")
    return {"actions": actions, "audits": audits, "truncated": any(a["truncated"] for a in audits)}
