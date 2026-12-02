"""Abacist core: a small, deterministic state-transition engine.

Data structures:
    Entity, Relation, Clock, WorldState   -- the state
    StatePredicate                        -- three-valued test: "true" / "false" / "unknown"
    StateEffect, Action                   -- legal transitions with preconditions and effects
    Constraint                            -- hard/soft condition; scope "final" (judged on the end
                                             state) or "path" (must hold in every state)
    Observation, Goal, PropagationRule

Operators:
    check, propagate, enumerate_actions, simulate, counterfactual, plan, explain

Missing state is never guessed. A predicate over a missing field evaluates to "unknown", and
results report which conclusions depend on it. Nothing in this package calls a language model.
"""
from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import hashlib
import itertools
import json
import math
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Callable


# ---------------------------------------------------------------- search guard
class SearchCancelled(Exception):
    """Raised inside a search when its guard asks it to stop (see `search_guard`)."""


_GUARD: contextvars.ContextVar[Callable[[int], None] | None] = contextvars.ContextVar("abacist_search_guard",
                                                                                     default=None)


@contextlib.contextmanager
def search_guard(guard: Callable[[int], None]) -> Iterator[None]:
    """Run searches in this context under `guard`.

    Every search loop calls `guard(n)` once per unit of work (a state expanded, a branch
    grown, a joint step tried). The guard may count the work and raise `SearchCancelled`
    to stop the search. Context variables follow the work into worker threads started with
    `contextvars.copy_context()` (as anyio and `asyncio.to_thread` do).
    """
    token = _GUARD.set(guard)
    try:
        yield
    finally:
        _GUARD.reset(token)


def _checkpoint(n: int = 1) -> None:
    guard = _GUARD.get()
    if guard is not None:
        guard(n)


def _canonical_json_default(obj: Any) -> Any:
    """JSON fallback for values the json module cannot encode natively.

    Sets and frozensets have no stable iteration order (it depends on insertion history
    and on the per-process string hash seed), so `str(set)` is not a canonical form.
    They are encoded as a tagged, sorted list of their canonically encoded elements.
    Values that json encodes natively never reach this function, so signatures of
    states without set-valued fields are byte-identical to the previous encoding.
    """
    if isinstance(obj, (set, frozenset)):
        return {
            "__set__": sorted(
                json.dumps(x, sort_keys=True, ensure_ascii=False, default=_canonical_json_default)
                for x in obj
            )
        }
    return str(obj)


# ---------------------------------------------------------------------------
# 1. Frozen Core Predicates & Effects (addressing vars, entities, or relations)
# ---------------------------------------------------------------------------

def _resolve_ref(state: "WorldState", ref: str) -> tuple[bool, Any]:
    """Resolve a universal dotted reference against WorldState.

    Supported formats:
      - `var.<name>` or `<name>`           -> state.vars[name]
      - `entity.<id>.<attr>`               -> state.entities[id].attrs[attr]
      - `rel.<id>.active`                  -> state.relations[id].active
      - `rel.<id>.weight`                  -> state.relations[id].weight
      - `rel.<id>.<attr>`                  -> state.relations[id].attrs[attr]
      - `clock.tick`                       -> state.clock.tick
      - `clock.<cycle_name>`               -> state.clock.phase(cycle_name)
    """
    if ref.startswith("entity."):
        parts = ref.split(".", 2)
        if len(parts) != 3:
            return False, None
        _, eid, attr = parts
        ent = state.entities.get(eid)
        if ent is None or attr not in ent.attrs:
            return False, None
        return True, ent.attrs[attr]

    if ref.startswith("rel."):
        parts = ref.split(".", 2)
        if len(parts) != 3:
            return False, None
        _, rid, attr = parts
        rel = state.relations.get(rid)
        if rel is None:
            return False, None
        if attr == "active":
            return True, rel.active
        if attr == "weight":
            return True, rel.weight
        if attr in rel.attrs:
            return True, rel.attrs[attr]
        return False, None

    if ref.startswith("clock."):
        sub = ref.split(".", 1)[1]
        if sub == "tick":
            return True, state.clock.tick
        if sub in state.clock.cycles:
            return True, state.clock.phase(sub)
        return False, None

    key = ref[4:] if ref.startswith("var.") else ref
    if key not in state.vars:
        return False, None
    return True, state.vars[key]


_RESERVED_PREFIXES = ("entity.", "rel.", "clock.", "var.")


def _ref_location(ref: str, *, write: bool = False) -> str:
    """The field a reference names, spelled so that `_resolve_ref` reads it back from that field.

    `var.x` and `x` are the same variable; `var.rel.a.b` is a variable called "rel.a.b", not an
    attribute of relation a. A write to `clock.<name>` lands in a variable of that name (only time
    moves the clock), while a read of `clock.<name>` reads the clock.
    """
    if ref.startswith(("entity.", "rel.")) or (ref.startswith("clock.") and not write):
        return ref
    name = ref[4:] if ref.startswith("var.") else ref
    return "var." + name if name.startswith(_RESERVED_PREFIXES) else name


def _json_number_form(value: Any) -> Any:
    """`value` with every number in one form, so that `2` and `2.0` (one JSON number) compare equal
    while `true` and `1` (a boolean and a number) do not."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, (list, tuple)):
        return [_json_number_form(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_number_form(v) for k, v in value.items()}
    return value


def _value_key(found: tuple[bool, Any]) -> str:
    """A field's value as JSON means it: `true` and `1` differ, `2` and `2.0` are one number;
    a missing field differs from every value."""
    ok, value = found
    if not ok:
        return "<missing>"
    return json.dumps(_json_number_form(value), sort_keys=True, ensure_ascii=False,
                      default=_canonical_json_default)


def _effect_result(op: str, value: Any, cur: Any, read: Callable[[str], tuple[bool, Any]]) -> Any:
    """The value an effect leaves in its field, from the field's current value (None if unset)
    and `read` for the source of a *_ref effect."""
    if op == "set":
        return copy.deepcopy(value)
    if op == "add":
        base = 0.0 if cur is None else float(cur)
        return round(base + float(value), 4)
    if op in ("set_ref", "add_ref", "max_ref"):
        ok, other = read(str(value))
        if not ok:
            raise KeyError(f"Unknown source ref for {op}: {value!r}")
        if op == "set_ref":
            return copy.deepcopy(other)
        if op == "add_ref":
            base = 0.0 if cur is None else float(cur)
            return round(base + float(other), 4)
        base = float(other) if cur is None else float(cur)
        return round(max(base, float(other)), 4)
    raise ValueError(f"Unsupported op: {op!r}")


def _field_now(state: "WorldState", ref: str) -> Any:
    """Current value of the field a write to `ref` changes (None if unset); raises for an unknown
    entity or relation, as the write would."""
    if ref.startswith("entity."):
        _, eid, attr = ref.split(".", 2)
        if eid not in state.entities:
            raise KeyError(f"Unknown entity id: {eid!r}")
        return state.entities[eid].attrs.get(attr)
    if ref.startswith("rel."):
        _, rid, attr = ref.split(".", 2)
        if rid not in state.relations:
            raise KeyError(f"Unknown relation id: {rid!r}")
        rel = state.relations[rid]
        if attr == "active":
            return rel.active
        if attr == "weight":
            return rel.weight
        return rel.attrs.get(attr)
    return state.vars.get(ref[4:] if ref.startswith("var.") else ref)


def _stored(ref: str, new: Any) -> Any:
    """`rel.<id>.active` holds a bool and `rel.<id>.weight` a float; other fields hold the value."""
    if ref.startswith("rel."):
        attr = ref.split(".", 2)[2]
        if attr == "active":
            return bool(new)
        if attr == "weight":
            return float(new)
    return new


def _write_ref(state: "WorldState", ref: str, op: str, value: Any) -> None:
    """Apply `set`, `add`, `add_ref`, `set_ref`, or `max_ref` effect to a universal dotted reference."""
    new = _stored(ref, _effect_result(op, value, _field_now(state, ref), lambda r: _resolve_ref(state, r)))
    if ref.startswith("entity."):
        _, eid, attr = ref.split(".", 2)
        state.entities[eid].attrs[attr] = new
    elif ref.startswith("rel."):
        _, rid, attr = ref.split(".", 2)
        rel = state.relations[rid]
        if attr == "active":
            rel.active = new
        elif attr == "weight":
            rel.weight = new
        else:
            rel.attrs[attr] = new
    else:
        state.vars[ref[4:] if ref.startswith("var.") else ref] = new


@dataclass(frozen=True)
class StatePredicate:
    """Universal predicate over WorldState references (supports literal & ref-to-ref comparisons)."""
    ref: str
    op: str = "eq"          # eq | neq | gt | gte | lt | lte | exists | missing | in | eq_ref | neq_ref | gt_ref | gte_ref | lt_ref | lte_ref
    value: Any = True

    def evaluate(self, state: "WorldState") -> str:
        """Return 'true', 'false', or 'unknown' (when required ref is absent)."""
        present, cur = _resolve_ref(state, self.ref)
        if self.op == "exists":
            return "true" if (present and cur is not None) else "false"
        if self.op == "missing":
            return "true" if ((not present) or cur is None) else "false"
        if not present or cur is None:
            return "unknown"
        if self.op.endswith("_ref"):
            ok2, rhs = _resolve_ref(state, str(self.value))
            if not ok2 or rhs is None:
                return "unknown"
            base_op = self.op[:-4]
        else:
            rhs = self.value
            base_op = self.op
        if base_op == "eq":
            return "true" if cur == rhs else "false"
        if base_op == "neq":
            return "true" if cur != rhs else "false"
        if base_op == "gt":
            return "true" if cur > rhs else "false"
        if base_op == "gte":
            return "true" if cur >= rhs else "false"
        if base_op == "lt":
            return "true" if cur < rhs else "false"
        if base_op == "lte":
            return "true" if cur <= rhs else "false"
        if base_op == "in":
            return "true" if cur in rhs else "false"
        raise ValueError(f"Unsupported predicate op: {self.op!r}")

    def holds(self, state: "WorldState") -> bool:
        return self.evaluate(state) == "true"

    def describe(self) -> str:
        if self.op == "exists":
            return f"exists({self.ref})"
        if self.op == "missing":
            return f"missing({self.ref})"
        return f"{self.ref} {self.op} {self.value!r}"


@dataclass(frozen=True)
class StateEffect:
    """Universal mutation over WorldState references."""
    ref: str
    op: str = "set"         # set | add
    value: Any = True

    def apply(self, state: "WorldState") -> None:
        _write_ref(state, self.ref, self.op, self.value)

    def describe(self) -> str:
        if self.op == "add":
            sign = "+" if float(self.value) >= 0 else ""
            return f"{self.ref} {sign}{self.value}"
        return f"{self.ref} = {self.value!r}"


# ---------------------------------------------------------------------------
# 2. Eight Frozen Domain-Agnostic Data Structures
# ---------------------------------------------------------------------------

@dataclass
class Entity:
    id: str
    kind: str
    label: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Relation:
    id: str
    source: str
    target: str
    kind: str
    weight: float = 1.0
    active: bool = True
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Clock:
    tick: int = 0
    cycles: dict[str, int] = field(default_factory=dict)

    def phase(self, cycle_name: str) -> int:
        period = self.cycles[cycle_name]
        if period <= 0:
            raise ValueError(f"Cycle period must be positive: {cycle_name}={period}")
        return self.tick % period

    def advance(self, steps: int = 1) -> None:
        self.tick += steps


@dataclass
class WorldState:
    entities: dict[str, Entity] = field(default_factory=dict)
    relations: dict[str, Relation] = field(default_factory=dict)
    vars: dict[str, Any] = field(default_factory=dict)
    clock: Clock = field(default_factory=Clock)

    def clone(self) -> "WorldState":
        return copy.deepcopy(self)

    def canonical_signature(self) -> str:
        """Order-invariant canonical hash key for deduplication in Reachable search."""
        snapshot = {
            "tick": self.clock.tick,
            "cycles": self.clock.cycles,
            "vars": self.vars,
            "entities": {
                eid: {"kind": e.kind, "attrs": e.attrs}
                for eid, e in sorted(self.entities.items())
            },
            "relations": {
                rid: {
                    "source": r.source,
                    "target": r.target,
                    "kind": r.kind,
                    "weight": float(r.weight),          # exact: a small change can cross a threshold
                    "active": r.active,
                    "attrs": r.attrs,
                }
                for rid, r in sorted(self.relations.items())
            },
        }
        return json.dumps(snapshot, sort_keys=True, ensure_ascii=False, default=_canonical_json_default)


@dataclass
class Action:
    id: str
    label: str
    actor: str = "system"
    preconditions: list[StatePredicate] = field(default_factory=list)
    effects: list[StateEffect] = field(default_factory=list)
    cost: float = 1.0
    repeatable: bool = False
    tags: tuple[str, ...] = ()


@dataclass
class Constraint:
    id: str
    label: str
    conditions: list[StatePredicate] = field(default_factory=list)
    severity: str = "hard"  # hard | soft
    message: str = ""
    # final: judged on the end/goal state (the original behaviour, kept as default because
    #        constraints such as "resources >= 10" are legitimately false before the goal).
    # path : invariant; must hold in every state a path passes through ("the service stays
    #        reachable", "one person cannot be in two places"). `plan` abandons a path at
    #        the first state that violates a hard path invariant; `simulate` reports it.
    scope: str = "final"  # final | path


def _path_invariant_status(chk: dict[str, Any], constraints: list[Constraint]) -> tuple[list[str], list[str]]:
    """Return (violated hard path-invariant ids, unknown predicates of hard path invariants)."""
    path_ids = {c.id for c in constraints if c.scope == "path" and c.severity == "hard"}
    if not path_ids:
        return [], []
    violated = [v["constraintId"] for v in chk["violated"] if v["constraintId"] in path_ids]
    unknown: list[str] = []
    for u in chk["unknown"]:
        if u["constraintId"] in path_ids:
            for p_desc in u["unknownPredicates"]:
                if p_desc not in unknown:
                    unknown.append(p_desc)
    return violated, unknown


@dataclass
class Observation:
    observer_id: str
    label: str = ""
    visible_refs: list[str] = field(default_factory=list)
    hidden_refs: list[str] = field(default_factory=list)

    def snapshot(self, state: WorldState) -> dict[str, Any]:
        visible: dict[str, Any] = {}
        for ref in sorted(self.visible_refs):
            ok, val = _resolve_ref(state, ref)
            visible[ref] = val if ok else "<MISSING>"
        hidden: dict[str, Any] = {}
        for ref in sorted(self.hidden_refs):
            ok, val = _resolve_ref(state, ref)
            hidden[ref] = val if ok else "<MISSING>"
        return {
            "observerId": self.observer_id,
            "label": self.label or self.observer_id,
            "visible": visible,
            "hiddenCount": len(hidden),
            "hiddenRefs": list(hidden.keys()),
            "hiddenActual": hidden,
        }


@dataclass
class Goal:
    id: str
    label: str
    conditions: list[StatePredicate] = field(default_factory=list)

    def is_satisfied(self, state: WorldState) -> bool:
        return all(c.holds(state) for c in self.conditions)


@dataclass
class PropagationRule:
    """Declarative rule that propagates state across active Relations.

    Placeholders `{src}`, `{dst}`, `{rel}` are substituted with the matched Relation's
    `source`, `target`, and `id` respectively!

    Timing. By default a rule is a reaction: it fires after each step's action, never on
    the initial state, so an action can still intervene before the rule reacts. With
    `settle=True` the rule is a standing derivation: it also holds in the initial state,
    and every planner and simulator applies it once at step 0, before the first action
    (see `settle_initial`). A settling rule may only assign (`set`, `set_ref`, `max_ref`);
    an accumulating effect would be counted once more at step 0.
    """
    id: str
    label: str
    relation_kind: str
    require_active: bool = True
    source_conditions: list[StatePredicate] = field(default_factory=list)
    target_conditions: list[StatePredicate] = field(default_factory=list)
    relation_conditions: list[StatePredicate] = field(default_factory=list)
    effects: list[StateEffect] = field(default_factory=list)
    settle: bool = False


# ---------------------------------------------------------------------------
# 3. Seven Unified Domain-Agnostic Core Operators
# ---------------------------------------------------------------------------

def _bind_ref(template: str, src: str, dst: str, rid: str) -> str:
    return template.replace("{src}", src).replace("{dst}", dst).replace("{rel}", rid)


def _bind_predicate(pred: StatePredicate, src: str, dst: str, rid: str) -> StatePredicate:
    return StatePredicate(_bind_ref(pred.ref, src, dst, rid), pred.op, pred.value)


def _bind_effect(eff: StateEffect, src: str, dst: str, rid: str) -> StateEffect:
    return StateEffect(_bind_ref(eff.ref, src, dst, rid), eff.op, eff.value)


def check(state: WorldState, constraints: list[Constraint]) -> dict[str, Any]:
    """Operator 1: Check all hard/soft constraints, explicitly distinguishing violated vs unknown."""
    satisfied: list[dict[str, Any]] = []
    violated: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []

    for c in sorted(constraints, key=lambda x: x.id):
        evals = [(p, p.evaluate(state)) for p in c.conditions]
        failed_preds = [p.describe() for p, status in evals if status == "false"]
        unknown_preds = [p.describe() for p, status in evals if status == "unknown"]
        rec = {
            "constraintId": c.id,
            "label": c.label,
            "severity": c.severity,
            "message": c.message,
            "failedPredicates": failed_preds,
            "unknownPredicates": unknown_preds,
        }
        if failed_preds:
            violated.append(rec)
        elif unknown_preds:
            unknown.append(rec)
        else:
            satisfied.append(rec)

    for c in constraints:
        if c.scope not in ("final", "path"):
            raise ValueError(f"Unsupported constraint scope: {c.scope!r} (constraint {c.id!r})")
    hard_ok = all(v["severity"] != "hard" for v in violated)
    unknown_hard = [u for u in unknown if u["severity"] == "hard"]
    unknown_hard_ids = [u["constraintId"] for u in unknown_hard]
    unknown_hard_preds: list[str] = []
    for u in unknown_hard:
        for p_desc in u["unknownPredicates"]:
            if p_desc not in unknown_hard_preds:
                unknown_hard_preds.append(p_desc)
    hard_proven_ok = hard_ok and (len(unknown_hard) == 0)
    if not hard_ok:
        hard_status = "violated"
    elif unknown_hard:
        hard_status = "unknown_pending_facts"
    else:
        hard_status = "proven_satisfied"
    return {
        "hardConstraintsOk": hard_ok,
        "hardConstraintsProvenOk": hard_proven_ok,
        "hardConstraintStatus": hard_status,
        "unknownHardConstraints": unknown_hard_ids,
        "unknownHardPredicates": unknown_hard_preds,
        "satisfiedCount": len(satisfied),
        "violatedCount": len(violated),
        "unknownCount": len(unknown),
        "satisfied": satisfied,
        "violated": violated,
        "unknown": unknown,
    }


def _effect_refs(effects: list["StateEffect"]) -> tuple[set[str], set[str]]:
    """Fields one firing writes, and fields it reads from outside itself (a *_ref source, or the
    target itself for add / add_ref / max_ref), as `_ref_location` spells them. A read of a field
    the same firing already wrote in an earlier effect reads its own value, not another firing's."""
    writes: set[str] = set()
    reads: set[str] = set()
    for e in effects:
        target = _ref_location(e.ref, write=True)
        if e.op in ("add", "add_ref", "max_ref") and target not in writes:
            reads.add(target)
        if e.op in ("set_ref", "add_ref", "max_ref"):
            source = _ref_location(str(e.value))
            if source not in writes:
                reads.add(source)
        writes.add(target)
    return writes, reads


def _apply_through(pre: "WorldState", overlay: dict[str, Any], effects: list["StateEffect"]) -> dict[str, Any]:
    """Apply one firing to `pre` as changed by `overlay` ({field: value written}); returns the new
    overlay, or raises where applying the firing to that state would raise."""
    ov = dict(overlay)

    def read(ref: str) -> tuple[bool, Any]:
        loc = _ref_location(ref)
        return (True, ov[loc]) if loc in ov else _resolve_ref(pre, ref)

    for e in effects:
        target = _ref_location(e.ref, write=True)
        cur = ov[target] if target in ov else _field_now(pre, e.ref)
        ov[target] = _stored(e.ref, _effect_result(e.op, e.value, cur, read))
    return ov


def _firings_interact(hop_effects: list[tuple[Any, Any, list["StateEffect"]]]) -> bool:
    """Does any firing of the hop write a field another one writes or reads?"""
    touched = [_effect_refs(effs) for _, _, effs in hop_effects]
    for i, (wi, ri) in enumerate(touched):
        for wj, rj in touched[i + 1:]:
            if wi & (wj | rj) or wj & ri:
                return True
    return False


_ACCUMULATION_LIMIT = 100_000_000


def _four_decimal_units(value: Any) -> int | None:
    """Return the number of ten-thousandths for a small 4-decimal operand."""
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(f) or abs(f) >= _ACCUMULATION_LIMIT or round(f, 4) != f:
        return None
    return round(f * 10_000)


def _accumulation_commutes(pre: "WorldState", groups_effects: list[list["StateEffect"]]) -> bool:
    """True when the firings provably give the same values in every order.

    That holds when every field they write receives only additions (add, add_ref) or only maxima
    (max_ref), no firing reads a field one of them writes (other than the field it accumulates
    into), and every start value and every amount is a 4-decimal number of modest size. Each step
    is `round(v + a, 4)` (or `round(max(v, a), 4)`): with v and a the doubles nearest 4-decimal
    numbers m and n, v + a is within a few units in the last place of m + n, far less than half of
    0.0001, so the rounding returns the double nearest m + n whatever came before; the result is
    the double nearest the exact sum (or the maximum), in any order. Anything else is left to the
    order-by-order check.
    """
    kind_of: dict[str, str] = {}
    target_ref: dict[str, str] = {}
    totals: dict[str, int] = {}
    for effs in groups_effects:
        for e in effs:
            if e.op in ("add", "add_ref"):
                kind = "add"
            elif e.op == "max_ref":
                kind = "max"
            else:
                return False
            loc = _ref_location(e.ref, write=True)
            if loc.startswith("rel.") and loc.endswith(".active"):
                return False                     # stored as a bool: not an accumulation
            if kind_of.setdefault(loc, kind) != kind:
                return False
            target_ref.setdefault(loc, e.ref)
    for effs in groups_effects:
        for e in effs:
            if e.op == "add":
                amount = e.value
            else:
                if _ref_location(str(e.value)) in kind_of:
                    return False
                ok, amount = _resolve_ref(pre, str(e.value))
                if not ok:
                    return False
            amount_units = _four_decimal_units(amount)
            if amount_units is None:
                return False
            loc = _ref_location(e.ref, write=True)
            totals[loc] = totals.get(loc, 0) + abs(amount_units)
    for loc, ref in target_ref.items():
        try:
            cur = _field_now(pre, ref)
        except (KeyError, ValueError):
            return False
        current_units = 0 if cur is None else _four_decimal_units(cur)
        if current_units is None or abs(current_units) + totals[loc] >= _ACCUMULATION_LIMIT * 10_000:
            return False
    return True


# Firing applications allowed for checking the orders of one group of interacting firings.
_ORDER_CHECK_BUDGET = 20_000


def _order_dependent_refs(pre: "WorldState", hop_effects: list[tuple[Any, Any, list["StateEffect"]]],
                          actual: "WorldState") -> tuple[dict[str, set[int]], set[str]]:
    """Fields whose value after one hop depends on the order in which the hop's firings run.

    Firings that share no field commute, so the hop splits into groups of firings connected by
    shared fields (one writes a field another writes or reads); each group is checked on its own,
    since no other firing reads or writes its fields. Within a group every order is covered: orders
    are grown one firing at a time, and two partial orders that applied the same firings and left
    the same values are continued once. An order in which a firing cannot be applied (it reads a
    field not set yet, say) leaves that firing's fields undefined, and the fields of any later
    firing that reads them; an undefined field differs from its actual value. Values are compared
    as `_value_key` prints them. A group that only accumulates is settled by the exact argument
    in `_accumulation_commutes` instead. A group that would need more than
    `_ORDER_CHECK_BUDGET` firing applications is not assumed safe: all its fields are reported,
    as unverified.

    Returns ({field: indexes of the firings involved}, {fields reported as unverified}).
    """
    touched = [_effect_refs(effs) for _, _, effs in hop_effects]
    n = len(hop_effects)
    group_of = list(range(n))

    def find(i: int) -> int:
        while group_of[i] != i:
            group_of[i] = group_of[group_of[i]]
            i = group_of[i]
        return i

    for i in range(n):
        wi, ri = touched[i]
        for j in range(i + 1, n):
            wj, rj = touched[j]
            if wi & (wj | rj) or wj & ri:
                group_of[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    out: dict[str, set[int]] = {}
    unverified: set[str] = set()

    def record(refs: set[str], members: list[int]) -> None:
        for ref in refs:
            # the firings that write it, and those that write a source one of them reads
            writers = {i for i in members if ref in touched[i][0]}
            sources = set().union(*(touched[i][1] for i in writers)) - {ref}
            feeders = {k for k in members if touched[k][0] & sources}
            out.setdefault(ref, set()).update(writers | feeders or set(members))

    for members in groups.values():
        if len(members) < 2:
            continue
        if _accumulation_commutes(pre, [hop_effects[i][2] for i in members]):
            continue
        fields = sorted(set().union(*(touched[i][0] for i in members)))
        at_start = {loc: _value_key(_resolve_ref(pre, loc)) for loc in fields}
        wanted = tuple(_value_key(_resolve_ref(actual, loc)) for loc in fields)

        def key(ov: dict[str, Any], undefined: frozenset[str]) -> tuple[str, ...]:
            return tuple("<undefined>" if loc in undefined
                         else _value_key((True, ov[loc])) if loc in ov else at_start[loc]
                         for loc in fields)

        layer: dict[tuple[int, tuple[str, ...]], tuple[dict[str, Any], frozenset[str]]] = {
            (0, key({}, frozenset())): ({}, frozenset())}
        work = 0
        for _ in members:
            nxt: dict[tuple[int, tuple[str, ...]], tuple[dict[str, Any], frozenset[str]]] = {}
            for (mask, _), (ov, undefined) in layer.items():
                for pos, i in enumerate(members):
                    if mask >> pos & 1:
                        continue
                    work += 1
                    writes, reads = touched[i]
                    if reads & undefined:
                        new_ov, new_undefined = ov, undefined | writes
                    else:
                        try:
                            new_ov, new_undefined = _apply_through(pre, ov, hop_effects[i][2]), undefined - writes
                        except Exception:  # noqa: BLE001 - this order cannot apply the firing
                            new_ov, new_undefined = ov, undefined | writes
                    nxt.setdefault((mask | 1 << pos, key(new_ov, new_undefined)), (new_ov, new_undefined))
                if work > _ORDER_CHECK_BUDGET:
                    break
            layer = nxt
            if work > _ORDER_CHECK_BUDGET:
                break
        outcomes = {k for _, k in layer} if work <= _ORDER_CHECK_BUDGET else set()
        if wanted not in outcomes:
            # over budget (or the order actually used is not among the outcomes, which would mean
            # this check does not model the hop): nothing is claimed about these fields
            unverified.update(fields)
            record(set(fields), members)
            continue
        record({loc for k in outcomes for loc, got, want in zip(fields, k, wanted) if got != want}, members)
    return out, unverified


def propagate(
    state: WorldState,
    prop_rules: list[PropagationRule],
    *,
    max_hops: int = 4,
) -> dict[str, Any]:
    """Operator 2: Multi-hop deterministic relation propagation (tracks 1st-order vs 2nd-order+).

    Fixed-point iteration across sorted relations & rules ensures order-invariance and
    clearly tags `hop=1` (direct 1st-order effect) vs `hop>=2` (emergent 2nd-order+ cascade).
    """
    cur = state.clone()
    events: list[dict[str, Any]] = []
    write_conflicts: list[dict[str, Any]] = []
    fired_pairs: set[tuple[str, str]] = set()

    sorted_rules = sorted(prop_rules, key=lambda r: r.id)
    sorted_rels = sorted(cur.relations.values(), key=lambda r: r.id)

    for hop in range(1, max_hops + 1):
        hop_effects: list[tuple[PropagationRule, Relation, list[StateEffect]]] = []
        for rel in sorted_rels:
            for rule in sorted_rules:
                if rel.kind != rule.relation_kind:
                    continue
                if rule.require_active and not rel.active:
                    continue
                if (rule.id, rel.id) in fired_pairs:
                    continue

                preds = (
                    [_bind_predicate(p, rel.source, rel.target, rel.id) for p in rule.source_conditions]
                    + [_bind_predicate(p, rel.source, rel.target, rel.id) for p in rule.target_conditions]
                    + [_bind_predicate(p, rel.source, rel.target, rel.id) for p in rule.relation_conditions]
                )
                if all(p.holds(cur) for p in preds):
                    bound_effs = [_bind_effect(e, rel.source, rel.target, rel.id) for e in rule.effects]
                    hop_effects.append((rule, rel, bound_effs))

        if not hop_effects:
            break

        # Same-hop write conflicts. Effects of one hop are applied in sorted (rule id, relation
        # id) order. A conflict is a field whose value after the hop would differ if the firings
        # ran in another order: then the result depends only on identifier ordering. The order is
        # kept for backward compatibility; the conflict is reported (see `_order_dependent_refs`;
        # `orderVerified: false` marks a field the check could not finish and does not vouch for). The effects of one firing are an ordered sequence chosen by
        # the rule's author (e.g. "reset to 0, then add 1") and are never a conflict on their own.
        # Apply synchronously per hop so hop number strictly equals causal depth!
        # Orders can only matter when some firings share a field; only then keep the state
        # before the hop to check them.
        pre_hop = cur.clone() if _firings_interact(hop_effects) else None
        any_state_change = False
        written: dict[str, list[dict[str, Any]]] = {}
        for rule, rel, bound_effs in hop_effects:
            before_sig = cur.canonical_signature()
            for eff in bound_effs:
                eff.apply(cur)
                if pre_hop is not None:
                    ref_key = _ref_location(eff.ref, write=True)
                    written.setdefault(ref_key, []).append({
                        "ruleId": rule.id, "relationId": rel.id, "op": eff.op, "value": eff.value,
                        "wrote": _resolve_ref(cur, ref_key)[1],
                    })
            after_sig = cur.canonical_signature()
            fired_pairs.add((rule.id, rel.id))
            changed = (after_sig != before_sig)
            any_state_change = any_state_change or changed
            events.append({
                "hop": hop,
                "orderClass": "first_order" if hop == 1 else "second_order_plus",
                "ruleId": rule.id,
                "ruleLabel": rule.label,
                "relationId": rel.id,
                "source": rel.source,
                "target": rel.target,
                "relationKind": rel.kind,
                "effects": [e.describe() for e in bound_effs],
                "stateChanged": changed,
            })

        if pre_hop is not None:
            labels = [f"{rule.id}@{rel.id}" for rule, rel, _ in hop_effects]
            order_dependent, unverified = _order_dependent_refs(pre_hop, hop_effects, cur)
            for ref_key, involved in sorted(order_dependent.items()):
                write_conflicts.append({
                    "hop": hop,
                    "ref": ref_key,
                    "writers": written.get(ref_key, []),
                    "orderSensitiveFirings": [labels[i] for i in sorted(involved)],
                    "orderVerified": ref_key not in unverified,
                    "resolution": "applied_in_sorted_rule_then_relation_order_last_write_wins",
                })

        if not any_state_change:
            break

    first_order = [e for e in events if e["hop"] == 1]
    second_order_plus = [e for e in events if e["hop"] >= 2]
    return {
        "finalState": cur,
        "hopCount": max((e["hop"] for e in events), default=0),
        "events": events,
        "firstOrderEffects": first_order,
        "secondOrderEffects": second_order_plus,
        "discoveredSecondOrder": len(second_order_plus) > 0,
        "writeConflicts": write_conflicts,
    }


# Effects that only assign a value: applying them again leaves the state unchanged.
SETTLING_EFFECT_OPS = frozenset({"set", "set_ref", "max_ref"})


def settling_rules(prop_rules: list[PropagationRule]) -> list[PropagationRule]:
    """The rules marked `settle=True`; raises if one of them accumulates."""
    out = [r for r in prop_rules if r.settle]
    for r in out:
        bad = sorted({e.op for e in r.effects} - SETTLING_EFFECT_OPS)
        if bad:
            raise ValueError(f"rule {r.id!r} has settle=True but accumulates ({', '.join(bad)}); "
                             "a settling rule may only assign (set, set_ref, max_ref)")
    return out


def settle_initial(
    initial_state: WorldState,
    prop_rules: list[PropagationRule],
    *,
    max_hops: int = 4,
) -> dict[str, Any]:
    """Step 0: the state every planner and simulator starts from, so that they agree.

    `plan`, `plan_concurrent`, `simulate` and `simulate_concurrent` all check the goal and
    the constraints at step 0 on this state and take their first step from it. It is the
    initial state with only the rules marked `settle=True` applied: standing derivations
    that already hold in the recorded state. All other rules are reactions; they first fire
    after the first step's action, and every rule (settling or not) fires once after every
    step, as before. With no settling rules, step 0 is the initial state itself.

    Returns `propagate`'s result plus `overwrittenRecordedValues`: recorded values that a
    settling rule replaced at step 0 (a recorded fact that contradicts a standing rule), so
    callers can report them instead of silently overriding the record.
    """
    prop = propagate(initial_state, settling_rules(prop_rules), max_hops=max_hops)
    overwritten = [
        {"ref": d["ref"], "recorded": d["baseline"], "derived": d["counterfactual"]}
        for d in _diff_states(initial_state, prop["finalState"])
        if d["baseline"] is not None
    ]
    return {**prop, "overwrittenRecordedValues": overwritten}


def enumerate_actions(
    state: WorldState,
    actions: list[Action],
    constraints: list[Constraint] | None = None,
    *,
    used_non_repeatable: set[str] | None = None,
    enforce_hard_constraints: bool = False,
) -> dict[str, Any]:
    """Operator 3: Order-invariant enumeration of all legal vs blocked actions."""
    used = used_non_repeatable or set()
    legal: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []

    for act in sorted(actions, key=lambda a: a.id):
        if (not act.repeatable) and (act.id in used):
            blocked.append({
                "actionId": act.id,
                "label": act.label,
                "reason": "already_used_non_repeatable",
                "failedPreconditions": [],
                "unknownPreconditions": [],
            })
            continue

        evals = [(p, p.evaluate(state)) for p in act.preconditions]
        failed = [p.describe() for p, s in evals if s == "false"]
        unknown = [p.describe() for p, s in evals if s == "unknown"]
        if failed or unknown:
            blocked.append({
                "actionId": act.id,
                "label": act.label,
                "reason": "precondition_unmet" if failed else "precondition_unknown_missing_state",
                "failedPreconditions": failed,
                "unknownPreconditions": unknown,
            })
            continue

        if enforce_hard_constraints and constraints:
            preview = state.clone()
            for eff in act.effects:
                eff.apply(preview)
            chk = check(preview, constraints)
            if not chk["hardConstraintsOk"]:
                blocked.append({
                    "actionId": act.id,
                    "label": act.label,
                    "reason": "violates_hard_constraint",
                    "violatedConstraints": [v["constraintId"] for v in chk["violated"] if v["severity"] == "hard"],
                })
                continue

        legal.append({
            "actionId": act.id,
            "label": act.label,
            "actor": act.actor,
            "cost": act.cost,
            "effects": [e.describe() for e in act.effects],
            "tags": list(act.tags),
        })

    return {
        "legalCount": len(legal),
        "blockedCount": len(blocked),
        "legalActions": legal,
        "blockedActions": blocked,
    }


def _apply_step(
    state: WorldState,
    action: Action | None,
    prop_rules: list[PropagationRule],
    constraints: list[Constraint],
    *,
    max_hops: int = 4,
) -> dict[str, Any]:
    nxt = state.clone()
    nxt.clock.advance(1)
    if action is not None:
        for eff in action.effects:
            eff.apply(nxt)
    prop = propagate(nxt, prop_rules, max_hops=max_hops)
    final_st = prop["finalState"]
    chk = check(final_st, constraints)
    return {
        "state": final_st,
        "actionId": action.id if action else None,
        "actionLabel": action.label if action else "natural_evolution",
        "propagation": prop,
        "constraintCheck": chk,
    }


def simulate(
    initial_state: WorldState,
    actions: list[Action],
    prop_rules: list[PropagationRule],
    constraints: list[Constraint],
    *,
    horizon: int = 2,
    max_branches: int = 64,
    include_idle_branch: bool = False,
    max_hops: int = 4,
    memoize_states: bool = False,
    truncation_policy: str = "lexicographic",
) -> dict[str, Any]:
    """Operator 4: Bounded multi-branch forward evolution (Reachable tree, order-invariant).

    Truncation (`max_branches` reached at a depth):
      - `truncation_policy="lexicographic"` (default, unchanged): children are offered parent by
        parent in sorted action order, so branches whose actions sort late are the ones dropped.
      - `truncation_policy="round_robin"`: children are offered in rounds (first child of every
        parent, then the second child of every parent, ...), so the budget is spread across
        parents instead of being used up by the first few.
      In both cases `truncatedByAction` / `truncatedByFirstAction` count what was dropped, keyed
        by the action taken at the dropped step and by the first action of the dropped path
        (`"<idle>"` for an idle step).

    Also audits **uncomputable boundaries**:
      - Missing/unknown predicates that prevented evaluating actions or constraints;
      - Branch budget truncation (if search space exceeded `max_branches`);
      - Whether any action pool is empty (only natural propagation possible).
      - `memoize_states`: default `False` (preserves every distinct `actionPath`, required by
        cross-hypothesis `optimize_policy`). When explicitly set `True`, deduplicates each depth
        frontier by `(canonical_signature, used_non_repeatable)` keeping the lowest-cost witness
        path (tie-broken lexicographically), setting `pathEnumerationComplete=False` and counting
        `memoHits`. Path-invariant status is part of that key, so a cheap branch that broke a
        `scope="path"` constraint never replaces a dearer branch that kept it.
      - The initial state is depth 0 of every branch: if it already violates a hard path
        invariant, every branch reports `firstInvariantViolationDepth=0`; path-invariant
        predicates it cannot evaluate start each branch's `pathInvariantUnknownPredicates`.
    """
    if truncation_policy not in ("lexicographic", "round_robin"):
        raise ValueError(f"Unsupported truncation_policy: {truncation_policy!r}")
    action_by_id = {a.id: a for a in actions}
    # Step 0 baseline check + propagation preview (without mutating tick)
    # Step 0: the settled initial state (see `settle_initial`), the same start `plan` uses.
    settled = settle_initial(initial_state, prop_rules, max_hops=max_hops)
    start_state = settled["finalState"]
    initial_chk = check(start_state, constraints)
    init_inv_violated, init_inv_unknown = _path_invariant_status(initial_chk, constraints)
    truncated_by_action: dict[str, int] = {}
    truncated_by_first_action: dict[str, int] = {}

    frontier: list[dict[str, Any]] = [{
        "branchId": "b0",
        "state": start_state.clone(),
        "used": set(),
        "steps": [],
        "totalCostRaw": 0.0,
        "totalCost": 0.0,
        "pathFirstInvariantViolationDepth": 0 if init_inv_violated else None,
        "pathInvariantUnknownPredicates": tuple(sorted(init_inv_unknown)),
    }]
    truncated_branches = 0
    write_conflict_count = len(settled["writeConflicts"])      # step 0 counts too
    memo_hits = 0
    uncomputable_signals: list[str] = []
    unknown_precondition_actions: list[dict[str, Any]] = []

    if init_inv_violated:
        uncomputable_signals.append(
            f"The initial state already violates path invariant(s) {init_inv_violated}; no branch can satisfy its path invariants"
        )
    if initial_chk["unknownCount"] > 0:
        uncomputable_signals.append(
            f"{initial_chk['unknownCount']} constraint(s) cannot be evaluated in the initial state because state fields are missing: "
            + ", ".join(u["constraintId"] for u in initial_chk["unknown"])
        )

    def _step_key(step: dict[str, Any]) -> str:
        return "<idle>" if step["actionId"] is None else str(step["actionId"])

    for depth in range(1, horizon + 1):
        next_frontier_map: dict[tuple[Any, ...], dict[str, Any]] = {}
        offers_by_parent: list[list[tuple[tuple[Any, ...], dict[str, Any]]]] = []

        def _offer(sig: tuple[Any, ...], cand_node: dict[str, Any]) -> None:
            nonlocal memo_hits, truncated_branches
            existing = next_frontier_map.get(sig)
            if existing is not None:
                if memoize_states:
                    memo_hits += 1
                    cand_key = (
                        cand_node["totalCostRaw"],
                        tuple((0, "") if s["actionId"] is None else (1, str(s["actionId"])) for s in cand_node["steps"]),
                    )
                    exist_key = (
                        existing["totalCostRaw"],
                        tuple((0, "") if s["actionId"] is None else (1, str(s["actionId"])) for s in existing["steps"]),
                    )
                    if cand_key < exist_key:
                        next_frontier_map[sig] = cand_node
                return
            if len(next_frontier_map) >= max_branches:
                truncated_branches += 1
                last_key = _step_key(cand_node["steps"][-1])
                first_key = _step_key(cand_node["steps"][0])
                truncated_by_action[last_key] = truncated_by_action.get(last_key, 0) + 1
                truncated_by_first_action[first_key] = truncated_by_first_action.get(first_key, 0) + 1
                return
            next_frontier_map[sig] = cand_node

        for node in frontier:
            _checkpoint()
            node_offers: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
            offers_by_parent.append(node_offers)
            enum_res = enumerate_actions(
                node["state"],
                actions,
                constraints,
                used_non_repeatable=node["used"],
            )
            for b in enum_res["blockedActions"]:
                if b.get("reason") == "precondition_unknown_missing_state":
                    msg = f"Step {depth}: action `{b['actionId']}` cannot be checked because state fields {b['unknownPreconditions']} are missing"
                    if msg not in uncomputable_signals:
                        uncomputable_signals.append(msg)
                    rec_up = {
                        "depth": depth,
                        "actionId": b["actionId"],
                        "unknownPreconditions": list(b["unknownPreconditions"]),
                    }
                    if rec_up not in unknown_precondition_actions:
                        unknown_precondition_actions.append(rec_up)

            choices: list[Action | None] = [action_by_id[la["actionId"]] for la in enum_res["legalActions"]]
            if include_idle_branch or not choices:
                choices.append(None)

            for act in choices:
                step_res = _apply_step(node["state"], act, prop_rules, constraints, max_hops=max_hops)
                if step_res["constraintCheck"]["unknownCount"] > 0:
                    for u in step_res["constraintCheck"]["unknown"]:
                        msg = f"Step {depth}: constraint `{u['constraintId']}` cannot be evaluated because fields {u['unknownPredicates']} are missing"
                        if msg not in uncomputable_signals:
                            uncomputable_signals.append(msg)

                step_conflicts = step_res["propagation"].get("writeConflicts", [])
                if step_conflicts:
                    write_conflict_count += len(step_conflicts)
                    for wc in step_conflicts:
                        msg = (
                            f"Step {depth}: propagation rules wrote different values to `{wc['ref']}` in the same hop "
                            f"({', '.join(w['ruleId'] for w in wc['writers'])}); the result depends only on rule id order"
                        )
                        if msg not in uncomputable_signals:
                            uncomputable_signals.append(msg)
                inv_violated, inv_unknown = _path_invariant_status(step_res["constraintCheck"], constraints)
                first_violation = node["pathFirstInvariantViolationDepth"]
                if first_violation is None and inv_violated:
                    first_violation = depth
                path_inv_unknown = tuple(sorted(set(node["pathInvariantUnknownPredicates"]) | set(inv_unknown)))

                new_used = set(node["used"])
                if act is not None and not act.repeatable:
                    new_used.add(act.id)
                step_record = {
                    "tick": step_res["state"].clock.tick,
                    "actionId": step_res["actionId"],
                    "actionLabel": step_res["actionLabel"],
                    "propagationEvents": step_res["propagation"]["events"],
                    "firstOrderCount": len(step_res["propagation"]["firstOrderEffects"]),
                    "secondOrderCount": len(step_res["propagation"]["secondOrderEffects"]),
                    "hardConstraintsOk": step_res["constraintCheck"]["hardConstraintsOk"],
                    "violatedConstraints": [v["constraintId"] for v in step_res["constraintCheck"]["violated"]],
                }
                if step_conflicts:
                    step_record["writeConflicts"] = step_conflicts
                if inv_violated:
                    step_record["violatedPathInvariants"] = inv_violated
                raw_cost = node["totalCostRaw"] + (act.cost if act else 0.0)
                cand_node = {
                    "state": step_res["state"],
                    "used": new_used,
                    "steps": node["steps"] + [step_record],
                    "totalCostRaw": raw_cost,
                    "totalCost": round(float(raw_cost), 4),
                    "lastCheck": step_res["constraintCheck"],
                    "pathFirstInvariantViolationDepth": first_violation,
                    "pathInvariantUnknownPredicates": path_inv_unknown,
                }
                if memoize_states:
                    sig: tuple[Any, ...] = (
                        step_res["state"].canonical_signature(),
                        frozenset(new_used),
                        first_violation is None,
                        path_inv_unknown,
                    )
                else:
                    # Dedup by unambiguous structured tuple (canonical state + exact action-ID tuple)
                    sig = (
                        step_res["state"].canonical_signature(),
                        tuple(s["actionId"] for s in cand_node["steps"]),
                    )
                if truncation_policy == "round_robin":
                    node_offers.append((sig, cand_node))
                else:
                    _offer(sig, cand_node)

        if truncation_policy == "round_robin":
            longest = max((len(o) for o in offers_by_parent), default=0)
            for rank in range(longest):
                for node_offers in offers_by_parent:
                    _checkpoint()
                    if rank < len(node_offers):
                        _offer(*node_offers[rank])

        frontier = list(next_frontier_map.values())

    if truncated_branches > 0:
        uncomputable_signals.append(
            f"Branch search hit max_branches={max_branches}; {truncated_branches} candidate branch(es) were truncated and not expanded"
        )

    branches_out: list[dict[str, Any]] = []
    for idx, node in enumerate(
        sorted(
            frontier,
            key=lambda n: tuple((0, "") if s["actionId"] is None else (1, str(s["actionId"])) for s in n["steps"]),
        ),
        start=1,
    ):
        _checkpoint()
        chk = node.get("lastCheck") or check(node["state"], constraints)
        second_order_events = [
            ev
            for st in node["steps"]
            for ev in st["propagationEvents"]
            if ev["orderClass"] == "second_order_plus"
        ]
        branches_out.append({
            "branchId": f"branch_{idx}",
            "actionPath": [s["actionId"] for s in node["steps"]],
            "actionLabels": [s["actionLabel"] for s in node["steps"]],
            "totalCostRaw": node["totalCostRaw"],
            "totalCost": node["totalCost"],
            "hardConstraintsOk": chk["hardConstraintsOk"],
            "hardConstraintsProvenOk": chk["hardConstraintsProvenOk"],
            "hardConstraintStatus": chk["hardConstraintStatus"],
            "violatedConstraints": [v["constraintId"] for v in chk["violated"]],
            "unknownHardConstraints": chk["unknownHardConstraints"],
            "unknownHardPredicates": chk["unknownHardPredicates"],
            # The fields above judge the final state only. The path-invariant fields below
            # cover every intermediate state for constraints declared with scope="path".
            "pathInvariantsOk": node.get("pathFirstInvariantViolationDepth") is None,
            "pathInvariantsProvenOk": (
                node.get("pathFirstInvariantViolationDepth") is None
                and not node.get("pathInvariantUnknownPredicates")
            ),
            "firstInvariantViolationDepth": node.get("pathFirstInvariantViolationDepth"),
            "pathInvariantUnknownPredicates": list(node.get("pathInvariantUnknownPredicates", ())),
            "discoveredSecondOrder": len(second_order_events) > 0,
            "secondOrderEvents": second_order_events,
            "steps": node["steps"],
            "finalState": node["state"],
        })

    return {
        "horizon": horizon,
        "branchCount": len(branches_out),
        "branches": branches_out,
        "anySecondOrderDiscovered": any(b["discoveredSecondOrder"] for b in branches_out),
        "truncatedBranches": truncated_branches,
        "memoizeStates": bool(memoize_states),
        "memoHits": memo_hits,
        "propagationWriteConflictCount": write_conflict_count,
        "truncationPolicy": truncation_policy,
        "truncatedByAction": dict(sorted(truncated_by_action.items())),
        "truncatedByFirstAction": dict(sorted(truncated_by_first_action.items())),
        "pathEnumerationComplete": (not memoize_states) and (truncated_branches == 0),
        "unknownPreconditionCount": len(unknown_precondition_actions),
        "unknownPreconditionActions": unknown_precondition_actions,
        "uncomputableBoundaries": uncomputable_signals,
        "initialOverwrites": settled["overwrittenRecordedValues"],
        "initialWriteConflicts": settled["writeConflicts"],
    }


def _diff_states(base: WorldState, alt: WorldState) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    for k in sorted(set(base.vars.keys()) | set(alt.vars.keys())):
        if _value_key((k in base.vars, base.vars.get(k))) != _value_key((k in alt.vars, alt.vars.get(k))):
            diffs.append({"ref": f"var.{k}", "baseline": base.vars.get(k), "counterfactual": alt.vars.get(k)})
    for eid in sorted(set(base.entities.keys()) | set(alt.entities.keys())):
        ba = base.entities[eid].attrs if eid in base.entities else {}
        aa = alt.entities[eid].attrs if eid in alt.entities else {}
        for ak in sorted(set(ba.keys()) | set(aa.keys())):
            if _value_key((ak in ba, ba.get(ak))) != _value_key((ak in aa, aa.get(ak))):
                diffs.append({"ref": f"entity.{eid}.{ak}", "baseline": ba.get(ak), "counterfactual": aa.get(ak)})
    for rid in sorted(set(base.relations.keys()) | set(alt.relations.keys())):
        br = base.relations.get(rid)
        ar = alt.relations.get(rid)
        if br and ar:
            if _value_key((True, br.active)) != _value_key((True, ar.active)):
                diffs.append({"ref": f"rel.{rid}.active", "baseline": br.active, "counterfactual": ar.active})
            if _value_key((True, br.weight)) != _value_key((True, ar.weight)):
                diffs.append({"ref": f"rel.{rid}.weight", "baseline": br.weight, "counterfactual": ar.weight})
            for ak in sorted(set(br.attrs) | set(ar.attrs)):
                if _value_key((ak in br.attrs, br.attrs.get(ak))) != _value_key((ak in ar.attrs, ar.attrs.get(ak))):
                    diffs.append({"ref": f"rel.{rid}.{ak}", "baseline": br.attrs.get(ak),
                                  "counterfactual": ar.attrs.get(ak)})
    return diffs


def counterfactual(
    initial_state: WorldState,
    intervention: StateEffect,
    actions: list[Action],
    prop_rules: list[PropagationRule],
    constraints: list[Constraint],
    *,
    goal: Goal | None = None,
    horizon: int = 1,
    include_idle_branch: bool = True,
) -> dict[str, Any]:
    """Compare the baseline and the intervened world.

    The top-level order flag covers both simulations and the goal comparison.
    The flag inside goalDelta applies to reachability only.
    """
    base_sim = simulate(
        initial_state,
        actions,
        prop_rules,
        constraints,
        horizon=horizon,
        include_idle_branch=include_idle_branch,
    )
    alt_state = initial_state.clone()
    intervention.apply(alt_state)
    alt_sim = simulate(
        alt_state,
        actions,
        prop_rules,
        constraints,
        horizon=horizon,
        include_idle_branch=include_idle_branch,
    )

    # Compare the natural/first branch directly AND compare Reachable goal satisfaction sets
    b0 = base_sim["branches"][0]
    a0 = alt_sim["branches"][0]
    state_diffs = _diff_states(b0["finalState"], a0["finalState"])

    goal_delta = None
    if goal is not None:
        # Reachable means what `plan` means: within `horizon` steps (the goal may be met at any
        # step, or already at step 0), no final hard constraint violated, no path invariant broken;
        # steps pass with nobody acting exactly when the simulations above let them.
        def _reach(st: WorldState) -> dict[str, Any]:
            return plan(st, goal, actions, prop_rules, constraints, max_depth=horizon, max_states=200_000,
                        idle="always" if include_idle_branch else "when_stuck")

        pb, pa = _reach(initial_state), _reach(alt_state)
        # Reachability that rests on a rule-order conflict (every plan found passes one, or no
        # plan was found where the search met one) may differ under another rule order.
        order_dependent = pb["dependsOnRuleOrder"] or pa["dependsOnRuleOrder"]
        determined = ("undetermined_truncated" not in (pb["reachabilityStatus"], pa["reachabilityStatus"])
                      and not order_dependent)
        goal_delta = {
            "goalId": goal.id,
            "baselineReachableGoalPaths": [p["actionPath"] for p in pb["plans"]],
            "counterfactualReachableGoalPaths": [p["actionPath"] for p in pa["plans"]],
            "baselineReachability": pb["reachabilityStatus"],
            "counterfactualReachability": pa["reachabilityStatus"],
            "flipsReachability": (pb["reachable"] != pa["reachable"]) if determined else None,
            "dependsOnRuleOrder": order_dependent,
        }

    return {
        "intervention": intervention.describe(),
        "baselineBranchCount": base_sim["branchCount"],
        "counterfactualBranchCount": alt_sim["branchCount"],
        "baselineHardOk": b0["hardConstraintsOk"],
        "counterfactualHardOk": a0["hardConstraintsOk"],
        "baselineViolations": b0["violatedConstraints"],
        "counterfactualViolations": a0["violatedConstraints"],
        "stateDiffs": state_diffs,
        "changedOutcome": (len(state_diffs) > 0 or b0["violatedConstraints"] != a0["violatedConstraints"]
                           or bool(goal_delta and goal_delta["flipsReachability"])),
        "dependsOnRuleOrder": bool(base_sim["propagationWriteConflictCount"]
                                   or alt_sim["propagationWriteConflictCount"]
                                   or (goal_delta and goal_delta["dependsOnRuleOrder"])),
        "goalDelta": goal_delta,
    }


def _analyze_plan_failure_gaps(
    init_state: WorldState,
    goal: Goal,
    actions: list[Action],
    prop_rules: list[PropagationRule],
    *,
    max_depth: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Pure-math structural producer audit and quantitative leverage-gap diagnostics for `plan()`."""
    required_refs: list[str] = []
    unsatisfied_refs: list[str] = []
    covered_refs: list[str] = []
    missing_producer_refs: list[str] = []
    leverage_gaps: list[dict[str, Any]] = []

    prop_target_refs = {eff.ref for r in prop_rules for eff in r.effects}
    prop_target_attrs = {eff.ref.split(".")[-1] for r in prop_rules for eff in r.effects}

    for gc in goal.conditions:
        if gc.ref not in required_refs:
            required_refs.append(gc.ref)
        if gc.holds(init_state):
            continue
        if gc.ref not in unsatisfied_refs:
            unsatisfied_refs.append(gc.ref)

        action_writers = [
            (a, [eff for eff in a.effects if eff.ref == gc.ref])
            for a in actions
            if any(eff.ref == gc.ref for eff in a.effects)
        ]
        tail = gc.ref.split(".")[-1]
        has_prop_writer = (gc.ref in prop_target_refs) or (tail in prop_target_attrs)

        if not action_writers and not has_prop_writer:
            if gc.ref not in missing_producer_refs:
                missing_producer_refs.append(gc.ref)
            continue

        if gc.ref not in covered_refs:
            covered_refs.append(gc.ref)

        # Quantitative leverage audit for literal numeric predicates
        if gc.op not in ("gt", "gte", "lt", "lte", "eq"):
            continue
        if isinstance(gc.value, bool) or not isinstance(gc.value, (int, float)):
            continue
        present, cur = _resolve_ref(init_state, gc.ref)
        if (not present) or isinstance(cur, bool) or not isinstance(cur, (int, float)):
            continue

        cur_val = float(cur)
        target_val = float(gc.value)
        strict_ineq = gc.op in ("gt", "lt")
        if gc.op in ("gte", "gt"):
            direction = "increase"
            required_delta = target_val - cur_val
        elif gc.op in ("lte", "lt"):
            direction = "decrease"
            required_delta = cur_val - target_val
        else:
            if target_val > cur_val:
                direction = "increase"
                required_delta = target_val - cur_val
            else:
                direction = "decrease"
                required_delta = cur_val - target_val

        # Skip quantitative bound when propagation rules or dynamic/mixed writers can also mutate ref
        all_eff_ops = {eff.op for _, effs in action_writers for eff in effs}
        has_dynamic_writer = (
            has_prop_writer
            or not all_eff_ops.issubset({"add", "set"})
            or (all_eff_ops == {"add", "set"})
            or any(
                isinstance(eff.value, bool) or not isinstance(eff.value, (int, float))
                for _, effs in action_writers
                for eff in effs
            )
        )
        if has_dynamic_writer:
            continue

        def _meets(achieved: float) -> bool:
            return (achieved > required_delta) if strict_ineq else (achieved >= required_delta)

        req_delta_r = round(required_delta, 4)

        # Case 1: pure literal `set` writers (repeating a literal `set` never stacks additively)
        if all_eff_ops == {"set"}:
            set_vals = [float(eff.value) for _, effs in action_writers for eff in effs]
            any_satisfies = any(
                (gc.op == "gte" and v >= target_val)
                or (gc.op == "gt" and v > target_val)
                or (gc.op == "lte" and v <= target_val)
                or (gc.op == "lt" and v < target_val)
                or (gc.op == "eq" and v == target_val)
                for v in set_vals
            )
            if any_satisfies:
                continue
            if gc.op == "eq":
                leverage_gaps.append({
                    "ref": gc.ref,
                    "condition": gc.describe(),
                    "direction": direction,
                    "currentValue": round(cur_val, 4),
                    "targetValue": round(target_val, 4),
                    "goalDelta": req_delta_r,
                    "availableSetValues": sorted({round(v, 4) for v in set_vals}),
                    "maxSingleEffect": None,
                    "hasRepeatablePositiveWriter": False,
                    "remainingShortfall": None,
                    "minStepsNeeded": None,
                    "reachableWithGreaterDepth": False,
                    "diagnosisCode": "eq_exact_target_unreachable_by_literal_set",
                })
                continue
            set_progs = [
                (v - cur_val) if direction == "increase" else (cur_val - v)
                for v in set_vals
            ]
            best_prog = max(set_progs) if set_progs else 0.0
            if best_prog <= 0.0:
                leverage_gaps.append({
                    "ref": gc.ref,
                    "condition": gc.describe(),
                    "direction": direction,
                    "currentValue": round(cur_val, 4),
                    "targetValue": round(target_val, 4),
                    "goalDelta": req_delta_r,
                    "maxSingleEffect": 0.0,
                    "hasRepeatablePositiveWriter": False,
                    "maxAchievableAcrossAllNonRepeatable": 0.0,
                    "remainingShortfall": req_delta_r,
                    "minStepsNeeded": None,
                    "impliedPerStepAtCurrentDepth": round(required_delta / max(1, max_depth), 4),
                    "reachableWithGreaterDepth": False,
                    "diagnosisCode": "no_positive_progress_writer",
                })
            else:
                best_r = round(best_prog, 4)
                shortfall = round(max(0.0, required_delta - best_prog), 4)
                leverage_gaps.append({
                    "ref": gc.ref,
                    "condition": gc.describe(),
                    "direction": direction,
                    "currentValue": round(cur_val, 4),
                    "targetValue": round(target_val, 4),
                    "goalDelta": req_delta_r,
                    "maxSingleEffect": best_r,
                    "hasRepeatablePositiveWriter": False,
                    "maxAchievableAcrossAllNonRepeatable": best_r,
                    "maxAchievableWithinDepth": best_r,
                    "remainingShortfall": shortfall,
                    "minStepsNeeded": None,
                    "impliedPerStepAtCurrentDepth": round(required_delta / max(1, max_depth), 4),
                    "reachableWithGreaterDepth": False,
                    "diagnosisCode": "action_capacity_insufficient_missing_lever",
                })
            continue

        # Case 2: pure literal `add` writers
        def _is_self_disabling_without_restorer(act: Action) -> bool:
            if not act.preconditions:
                return False
            act_written_refs = {e.ref for e in act.effects}
            mutated_preconds = [p for p in act.preconditions if p.ref in act_written_refs]
            if not mutated_preconds:
                return False
            probe_st = init_state.clone()
            for e in act.effects:
                try:
                    e.apply(probe_st)
                except Exception:
                    return False
            for p in mutated_preconds:
                if p.evaluate(probe_st) == "false":
                    # Check whether any OTHER action or propagation rule can restore p.ref
                    other_writes = any(
                        e.ref == p.ref
                        for other in actions
                        if other.id != act.id
                        for e in other.effects
                    ) or (p.ref in prop_target_refs) or (p.ref.split(".")[-1] in prop_target_attrs)
                    if not other_writes:
                        return True
            return False

        rep_deltas: list[float] = []
        non_rep_deltas: list[float] = []
        self_disabling_rep_ids: list[str] = []
        for act, effs in action_writers:
            add_sum = sum(
                float(eff.value) if direction == "increase" else -float(eff.value)
                for eff in effs
            )
            if add_sum > 0.0:
                if act.repeatable:
                    if _is_self_disabling_without_restorer(act):
                        self_disabling_rep_ids.append(act.id)
                        non_rep_deltas.append(add_sum)
                    else:
                        rep_deltas.append(add_sum)
                else:
                    non_rep_deltas.append(add_sum)

        all_pos = rep_deltas + non_rep_deltas
        max_single = round(max(all_pos), 4) if all_pos else 0.0

        if max_single <= 0.0:
            leverage_gaps.append({
                "ref": gc.ref,
                "condition": gc.describe(),
                "direction": direction,
                "currentValue": round(cur_val, 4),
                "targetValue": round(target_val, 4),
                "goalDelta": req_delta_r,
                "maxSingleEffect": 0.0,
                "hasRepeatablePositiveWriter": False,
                "maxAchievableAcrossAllNonRepeatable": 0.0,
                "remainingShortfall": req_delta_r,
                "minStepsNeeded": None,
                "impliedPerStepAtCurrentDepth": round(required_delta / max(1, max_depth), 4),
                "reachableWithGreaterDepth": False,
                "diagnosisCode": "no_positive_progress_writer",
            })
            continue

        non_rep_sorted = sorted(non_rep_deltas, reverse=True)
        if not rep_deltas:
            max_total_non_rep = round(sum(non_rep_sorted), 4)
            max_within_depth = round(sum(non_rep_sorted[:max_depth]), 4)
            if not _meets(max_total_non_rep):
                shortfall = round(max(0.0, required_delta - max_total_non_rep), 4)
                min_at_single = (
                    int(math.floor(required_delta / max_single)) + 1
                    if strict_ineq
                    else int(math.ceil(required_delta / max_single))
                )
                leverage_gaps.append({
                    "ref": gc.ref,
                    "condition": gc.describe(),
                    "direction": direction,
                    "currentValue": round(cur_val, 4),
                    "targetValue": round(target_val, 4),
                    "goalDelta": req_delta_r,
                    "maxSingleEffect": max_single,
                    "hasRepeatablePositiveWriter": False,
                    "repeatableButSelfDisabling": bool(self_disabling_rep_ids),
                    "selfDisablingRepeatableActions": self_disabling_rep_ids,
                    "maxAchievableAcrossAllNonRepeatable": max_total_non_rep,
                    "maxAchievableWithinDepth": max_within_depth,
                    "remainingShortfall": shortfall,
                    "minActionsAtMaxSingleEffect": max(1, min_at_single),
                    "minStepsNeeded": None,
                    "impliedPerStepAtCurrentDepth": round(required_delta / max(1, max_depth), 4),
                    "reachableWithGreaterDepth": False,
                    "diagnosisCode": "action_capacity_insufficient_missing_lever",
                })
            elif not _meets(max_within_depth):
                acc = 0.0
                steps_needed = 0
                for d in non_rep_sorted:
                    acc += d
                    steps_needed += 1
                    if _meets(acc):
                        break
                leverage_gaps.append({
                    "ref": gc.ref,
                    "condition": gc.describe(),
                    "direction": direction,
                    "currentValue": round(cur_val, 4),
                    "targetValue": round(target_val, 4),
                    "goalDelta": req_delta_r,
                    "maxSingleEffect": max_single,
                    "hasRepeatablePositiveWriter": False,
                    "maxAchievableAcrossAllNonRepeatable": max_total_non_rep,
                    "maxAchievableWithinDepth": max_within_depth,
                    "remainingShortfall": round(max(0.0, required_delta - max_within_depth), 4),
                    "minStepsNeeded": steps_needed,
                    "impliedPerStepAtCurrentDepth": round(required_delta / max(1, max_depth), 4),
                    "reachableWithGreaterDepth": True,
                    "diagnosisCode": "depth_insufficient_for_required_leverage",
                })
        else:
            best_rep = max(rep_deltas)
            better_non_rep = [d for d in non_rep_sorted if d > best_rep]
            # Exact upper bound achievable in `max_depth` steps
            take_non_rep = better_non_rep[:max_depth]
            rem_steps = max(0, max_depth - len(take_non_rep))
            max_within_depth = round(sum(take_non_rep) + rem_steps * best_rep, 4)
            if not _meets(max_within_depth):
                acc = 0.0
                steps_needed = 0
                for d in better_non_rep:
                    acc += d
                    steps_needed += 1
                    if _meets(acc):
                        break
                if not _meets(acc):
                    rem = required_delta - acc
                    extra = (
                        int(math.floor(rem / best_rep)) + 1
                        if strict_ineq
                        else int(math.ceil(rem / best_rep))
                    )
                    steps_needed += max(1, extra)
                leverage_gaps.append({
                    "ref": gc.ref,
                    "condition": gc.describe(),
                    "direction": direction,
                    "currentValue": round(cur_val, 4),
                    "targetValue": round(target_val, 4),
                    "goalDelta": req_delta_r,
                    "maxSingleEffect": max_single,
                    "hasRepeatablePositiveWriter": True,
                    "maxRepeatableSingleEffect": round(best_rep, 4),
                    "maxAchievableWithinDepth": max_within_depth,
                    "remainingShortfall": round(max(0.0, required_delta - max_within_depth), 4),
                    "minStepsNeeded": steps_needed,
                    "impliedPerStepAtCurrentDepth": round(required_delta / max(1, max_depth), 4),
                    "reachableWithGreaterDepth": True,
                    "diagnosisCode": "depth_insufficient_for_required_leverage",
                })

    structural_gap = {
        "requiredGoalRefs": required_refs,
        "unsatisfiedGoalRefs": unsatisfied_refs,
        "coveredRefs": covered_refs,
        "missingProducerRefs": missing_producer_refs,
        "hasUncoveredGoalRef": bool(missing_producer_refs),
    }
    return structural_gap, leverage_gaps


def _path_sort_key(path: list[Any]) -> tuple[tuple[int, str], ...]:
    """Order action paths that may contain idle steps (None) without comparing None to ids."""
    return tuple((0, "") if a is None else (1, str(a)) for a in path)


def _step_write_conflicts(conflicts: list[dict[str, Any]], step: int) -> tuple[dict[str, Any], ...]:
    """Keep each hop's diagnostics with the step where it happened."""
    return tuple({"step": step, **conflict} for conflict in conflicts)


_BlockedActionObserver = Callable[[Sequence[str | None | dict[str, str]], list[dict[str, Any]]], None]


def plan(
    initial_state: WorldState,
    goal: Goal,
    actions: list[Action],
    prop_rules: list[PropagationRule],
    constraints: list[Constraint],
    *,
    max_depth: int = 3,
    require_hard_constraints: bool = True,
    max_states: int = 256,
    memoize: bool = True,
    require_proven_hard_constraints: bool = False,
    idle: str = "never",
    _find_earliest_proven: bool = False,
    _observe_blocked: _BlockedActionObserver | None = None,
) -> dict[str, Any]:
    """Operator 6: Forward BFS Goal Planner + Explicit Structural & Leverage-Gap Diagnostics.

    Hard constraints with `scope="final"` (default) are judged on the goal state, as before.
    Hard constraints with `scope="path"` are invariants: with `require_hard_constraints=True`
    a path is abandoned at the first state that violates one, and the rejection is reported
    under `hard_constraint_conflict`.

    A hard constraint whose predicates cannot be evaluated (missing state) is not a violation,
    so such plans still count as reachable, but every plan records `pendingHardPredicates`
    (final-state constraints at the goal plus path invariants along the way), and the result
    separates `provenReachable` from `reachable` with `reachabilityStatus` in
    {"proven", "pending_facts", "unreachable", "undetermined_truncated"}. "unreachable" means
    the search within `max_depth` was exhausted; when nothing was found because `max_states`
    cut the search short, the status is "undetermined_truncated". The default search stops at the first goal
    state of each path, so `provenReachable=False` only says that none of the plans found
    is proven. With `require_proven_hard_constraints=True`, plans with pending facts are
    listed under `pendingPlans`, do not count as reachable, and the search continues past
    them to look for proven plans. That flag only applies together with
    `require_hard_constraints=True`.

    Rule order. A step whose rules had a write conflict (a field whose value depended on rule
    ids, see `propagate`) leaves everything after it undecided. Every plan lists the conflicts on
    its own path, step 0 included, under `writeConflicts`; such a plan is not proven
    (`pendingReasons` names "unresolved_write_conflict"), and with
    `require_proven_hard_constraints=True` it is kept under `pendingPlans` while the search goes
    on. A path free of conflicts is never hidden by a conflicted one reaching the same state.
    `reachabilityStatus` adds "pending_rule_order" (plans exist, each with a conflict on its
    path) and "undetermined_rule_order" (no plan, but the search met conflicts, so another rule
    order might allow one). `writeConflictSteps` counts the conflicted steps the search applied.
    `dependsOnRuleOrder` also records observed conflicts when the search ran out of budget.

    `idle` says when a step may pass with nobody acting (time moves and the rules react):
    "never" (default), "when_stuck" (only when no action is legal, as `simulate` does) or
    "always" (as `simulate(include_idle_branch=True)` does). An idle step is `None` in
    `actionPath`.

    The initial state is the first state of every path: with `require_hard_constraints=True`,
    if it already violates a hard path invariant nothing is reachable.

    When `memoize=True` (default), deduplicates search states by `(canonical_signature, used_non_repeatable)`
    while allowing strictly lower-cost paths to re-enter (`cost < best_cost_seen`), counting `memoHits`.
    When `memoize=False`, disables state deduplication completely (full path expansion for ablation;
    `statesExpanded` counts every enqueued expansion including strictly cheaper re-entries).
    """
    if idle not in ("never", "when_stuck", "always"):
        raise ValueError(f"idle must be 'never', 'when_stuck' or 'always', not {idle!r}")
    action_by_id = {a.id: a for a in actions}
    init_prop = settle_initial(initial_state, prop_rules)
    init_chk = check(init_prop["finalState"], constraints)
    strict = bool(require_proven_hard_constraints and require_hard_constraints)
    init_pending = tuple(sorted(init_chk["unknownHardPredicates"]))
    init_inv_violated, init_inv_unknown = _path_invariant_status(init_chk, constraints)
    init_path_pending = tuple(sorted(init_inv_unknown))
    if require_hard_constraints and init_inv_violated:
        return {
            "goalId": goal.id,
            "initialOverwrites": init_prop["overwrittenRecordedValues"],
            "initialWriteConflicts": init_prop["writeConflicts"],
            "goalLabel": goal.label,
            "reachable": False,
            "provenReachable": False,
            # a start that breaks an invariant only under the rule order used decides nothing
            "reachabilityStatus": "undetermined_rule_order" if init_prop["writeConflicts"] else "unreachable",
            "dependsOnRuleOrder": bool(init_prop["writeConflicts"]),
            "writeConflictSteps": 0,
            "alreadySatisfied": False,
            "planCount": 0,
            "plans": [],
            "pendingPlans": [],
            "statesExpanded": 0,
            "memoizeEnabled": bool(memoize),
            "memoHits": 0,
            "truncated": False,
            "failureReasonCodes": ["hard_constraint_conflict"],
            "primaryFailureReasonCode": "hard_constraint_conflict",
            "structuralGap": None,
            "leverageGap": [],
            "uncomputableOrBlockedReasons": [
                f"The start state under the evaluated rule order violates path invariant(s) {init_inv_violated}."
            ],
        }
    init_conflicts = _step_write_conflicts(init_prop["writeConflicts"], 0)
    init_plan: dict[str, Any] | None = None
    if goal.is_satisfied(init_prop["finalState"]) and (not require_hard_constraints or init_chk["hardConstraintsOk"]):
        init_plan = {
            "actionPath": [],
            "actionLabels": [],
            "totalCost": 0.0,
            "finalState": init_prop["finalState"],
            "hardConstraintsProvenOk": init_chk["hardConstraintsOk"] and not init_pending and not init_conflicts,
            "hardConstraintStatus": ("unknown_rule_order" if init_conflicts and init_chk["hardConstraintsProvenOk"]
                                     else init_chk["hardConstraintStatus"]),
            "pendingHardPredicates": list(init_pending),
            "writeConflicts": list(init_conflicts),
            "pendingReasons": ["unresolved_write_conflict"] if init_conflicts else [],
        }
        seek_proof = (_find_earliest_proven and require_hard_constraints and init_pending
                      and not (init_path_pending or init_conflicts))
        if not (strict and (init_pending or init_conflicts)) and not seek_proof:
            return {
                "goalId": goal.id,
                "initialOverwrites": init_prop["overwrittenRecordedValues"],
                "initialWriteConflicts": init_prop["writeConflicts"],
                "goalLabel": goal.label,
                "reachable": True,
                "provenReachable": init_plan["hardConstraintsProvenOk"],
                "reachabilityStatus": ("proven" if init_plan["hardConstraintsProvenOk"]
                                       else "pending_rule_order" if init_conflicts else "pending_facts"),
                "dependsOnRuleOrder": bool(init_conflicts),
                "writeConflictSteps": 0,
                "alreadySatisfied": True,
                "plans": [init_plan],
                "pendingPlans": [],
                "memoizeEnabled": bool(memoize),
                "memoHits": 0,
                "failureReasonCodes": [],
                "primaryFailureReasonCode": None,
                "structuralGap": None,
                "leverageGap": [],
                "uncomputableOrBlockedReasons": [],
            }
        # The goal already holds. Keep the empty witness and look for a proven plan.

    # The search starts from step 0 (`settle_initial`), the state the goal and constraints
    # were just checked on and the state `simulate` starts from.
    start_state = init_prop["finalState"]
    seeking_at_start = init_plan is not None and not strict
    queue: deque[tuple[WorldState, list[str | None], list[str], set[str], float, tuple[str, ...],
                       tuple[dict[str, Any], ...], bool]] = deque([
        (start_state.clone(), [], [], set(), 0.0, init_path_pending, init_conflicts, seeking_at_start)
    ])

    def _memo_key(sig: str, used_ids: set[str], path_pending: tuple[str, ...],
                  conflicted: bool, seeking_proof: bool) -> tuple[Any, ...]:
        # A cheaper path with pending path-invariant facts must not hide a dearer path to the
        # same state whose invariants are proven, so the pending set is part of the key. It is
        # always empty when no `scope="path"` constraint exists, so memoisation of existing
        # problems is unchanged. Likewise a path through a rule-order conflict must not hide
        # one without.
        # A continuation past an accepted, conditional witness only contributes proven plans.
        return (sig, frozenset(used_ids), frozenset(path_pending), conflicted, seeking_proof)

    best_cost_seen: dict[tuple[Any, ...], float] = {
        _memo_key(start_state.canonical_signature(), set(), init_path_pending, bool(init_conflicts), seeking_at_start): 0.0
    }
    found_plans: list[dict[str, Any]] = [init_plan] if seeking_at_start else []
    pending_plans: list[dict[str, Any]] = [init_plan] if init_plan and strict else []
    first_proven_depth: int | None = None
    expanded = 0
    memo_hits = 0
    truncated = False
    conflict_steps = 0
    unknown_blockers: set[str] = set()
    hard_constraint_rejections: set[str] = set()

    while queue:
        _checkpoint()
        cur_state, path_ids, path_labels, used, cost, path_pending, path_conflicts, seeking_proof = queue.popleft()
        if len(path_ids) >= max_depth or (seeking_proof and first_proven_depth is not None
                                          and len(path_ids) >= first_proven_depth):
            continue

        enum_res = enumerate_actions(cur_state, actions, constraints, used_non_repeatable=used)
        if _observe_blocked is not None:
            _observe_blocked(path_ids, enum_res["blockedActions"])
        for b in enum_res["blockedActions"]:
            if b["reason"] == "precondition_unknown_missing_state":
                unknown_blockers.add(f"Action `{b['actionId']}` is missing state fields {b['unknownPreconditions']}")

        moves: list[Action | None] = [action_by_id[la["actionId"]] for la in enum_res["legalActions"]]
        if idle == "always" or (idle == "when_stuck" and not moves):
            moves.append(None)                 # nobody acts: time passes and the rules react
        for act in moves:
            step_res = _apply_step(cur_state, act, prop_rules, constraints)
            nxt = step_res["state"]
            chk = step_res["constraintCheck"]
            step_conflicts = step_res["propagation"]["writeConflicts"]
            new_conflicts = path_conflicts
            if step_conflicts:
                conflict_steps += 1
                new_conflicts += _step_write_conflicts(step_conflicts, len(path_ids) + 1)
            new_path = path_ids + [act.id if act is not None else None]
            new_labels = path_labels + [act.label if act is not None else "<idle>"]
            new_cost = round(cost + (act.cost if act is not None else 0.0), 4)
            next_seeks_proof = seeking_proof
            inv_violated, inv_unknown = _path_invariant_status(chk, constraints)
            new_path_pending = tuple(sorted(set(path_pending) | set(inv_unknown)))

            if require_hard_constraints and inv_violated:
                for cid in inv_violated:
                    hard_constraint_rejections.add(f"Path {new_path} violates path invariant `{cid}` on the way; not expanded further")
                continue

            if goal.is_satisfied(nxt):
                if (not require_hard_constraints) or chk["hardConstraintsOk"]:
                    plan_pending = tuple(sorted(set(new_path_pending) | set(chk["unknownHardPredicates"])))
                    plan_rec = {
                        "actionPath": new_path,
                        "actionLabels": new_labels,
                        "totalCost": new_cost,
                        "hardConstraintsOk": chk["hardConstraintsOk"],
                        "hardConstraintsProvenOk": chk["hardConstraintsOk"] and not plan_pending and not new_conflicts,
                        "hardConstraintStatus": (
                            "violated" if not chk["hardConstraintsOk"]
                            else "unknown_pending_facts" if plan_pending
                            else "unknown_rule_order" if new_conflicts else "proven_satisfied"
                        ),
                        "pendingHardPredicates": list(plan_pending),
                        "writeConflicts": list(new_conflicts),
                        "pendingReasons": ["unresolved_write_conflict"] if new_conflicts else [],
                        "finalState": nxt,
                    }
                    if strict and (plan_pending or new_conflicts):
                        # Keep searching past an unproven goal state: a later action may
                        # establish the missing facts and yield a proven plan.
                        pending_plans.append(plan_rec)
                    elif plan_rec["hardConstraintsProvenOk"]:
                        found_plans.append(plan_rec)
                        if first_proven_depth is None:
                            first_proven_depth = len(new_path)
                        continue
                    else:
                        if not seeking_proof:
                            found_plans.append(plan_rec)
                        if not _find_earliest_proven or not require_hard_constraints:
                            continue
                        next_seeks_proof = True
                else:
                    for v in chk["violated"]:
                        if v["severity"] == "hard":
                            hard_constraint_rejections.add(f"Path {new_path} meets the goal but violates hard constraint `{v['constraintId']}`")

            if next_seeks_proof and (new_path_pending or new_conflicts or first_proven_depth is not None
                                     or len(new_path) >= max_depth):
                continue
            new_used = set(used)
            if act is not None and not act.repeatable:
                new_used.add(act.id)
            if memoize:
                memo_key = _memo_key(nxt.canonical_signature(), new_used, new_path_pending,
                                     bool(new_conflicts), next_seeks_proof)
                prev_cost = best_cost_seen.get(memo_key)
                if prev_cost is not None and new_cost >= prev_cost:
                    memo_hits += 1
                    continue
                if expanded >= max_states:
                    truncated = True
                    continue
                best_cost_seen[memo_key] = new_cost
            else:
                if expanded >= max_states:
                    truncated = True
                    continue
            expanded += 1
            queue.append((nxt, new_path, new_labels, new_used, new_cost, new_path_pending, new_conflicts,
                          next_seeks_proof))

    found_plans.sort(key=lambda p: (len(p["actionPath"]), p["totalCost"], _path_sort_key(p["actionPath"])))
    pending_plans.sort(key=lambda p: (len(p["actionPath"]), p["totalCost"], _path_sort_key(p["actionPath"])))
    order_dependent_search = bool(conflict_steps or init_conflicts)
    has_conflict_free_plan = any(not p["writeConflicts"] for p in found_plans)
    reasons: list[str] = []
    reason_codes: list[str] = []
    structural_gap: dict[str, Any] | None = None
    leverage_gaps: list[dict[str, Any]] = []

    if not found_plans:
        structural_gap, leverage_gaps = _analyze_plan_failure_gaps(
            init_prop["finalState"],
            goal,
            actions,
            prop_rules,
            max_depth=max_depth,
        )
        missing_set = set(structural_gap["missingProducerRefs"])
        for gc in goal.conditions:
            if not gc.holds(init_prop["finalState"]) and gc.ref in missing_set:
                if "missing_goal_producer" not in reason_codes:
                    reason_codes.append("missing_goal_producer")
                reasons.append(
                    f"Goal condition `{gc.describe()}` has no writer among the current actions and propagation rules: an action or rule is missing, so the goal is unreachable or cannot be computed"
                )
        if unknown_blockers:
            reason_codes.append("missing_precondition_state")
            reasons.extend(sorted(unknown_blockers))
        for lg in leverage_gaps:
            dcode = lg["diagnosisCode"]
            if dcode in (
                "action_capacity_insufficient_missing_lever",
                "no_positive_progress_writer",
                "eq_exact_target_unreachable_by_literal_set",
            ):
                if "action_capacity_insufficient_missing_lever" not in reason_codes:
                    reason_codes.append("action_capacity_insufficient_missing_lever")
                if dcode == "eq_exact_target_unreachable_by_literal_set":
                    reasons.append(
                        f"Goal condition `{lg['condition']}` needs an exact value, but the existing literal set actions can only set "
                        f"{lg['availableSetValues']}, never the target value {lg['targetValue']}"
                    )
                elif dcode == "no_positive_progress_writer":
                    reasons.append(
                        f"Goal condition `{lg['condition']}` has a leverage gap (missing action capability): "
                        f"no existing operator moves it in the needed direction ({lg['direction']} {lg['goalDelta']}); an action is missing"
                    )
                else:
                    self_dis_note = (
                        f" (note: repeatable action(s) {lg['selfDisablingRepeatableActions']} break their own preconditions and nothing restores them)"
                        if lg.get("repeatableButSelfDisabling")
                        else ""
                    )
                    reasons.append(
                        f"Goal condition `{lg['condition']}` has a leverage gap (missing action capability): goal delta {lg['goalDelta']}, "
                        f"largest single effect {lg['maxSingleEffect']}, all one-shot actions together reach only "
                        f"{lg['maxAchievableAcrossAllNonRepeatable']} (short by {lg['remainingShortfall']}); "
                        f"more depth will not help: a new action or repeatable operator of size >= {lg['remainingShortfall']} is missing{self_dis_note}"
                    )
            elif dcode == "depth_insufficient_for_required_leverage":
                if "depth_insufficient_for_required_leverage" not in reason_codes:
                    reason_codes.append("depth_insufficient_for_required_leverage")
                reasons.append(
                    f"Goal condition `{lg['condition']}` needs more depth: goal delta {lg['goalDelta']}, "
                    f"largest single effect {lg['maxSingleEffect']}, at least {lg['minStepsNeeded']} steps needed"
                    f" (current max_depth={max_depth}), or a new action of size >= {lg['impliedPerStepAtCurrentDepth']} per step within this depth"
                )
        if order_dependent_search:
            reason_codes.append("rule_order_dependent")
            reasons.append(
                f"The search found rule write conflicts in {conflict_steps} step(s), plus {len(init_conflicts)} at the start. "
                "A different rule order may allow a plan."
            )
        plans_missing_facts = [p for p in pending_plans if p["pendingHardPredicates"]]
        if plans_missing_facts:
            reason_codes.append("hard_constraint_pending_facts")
            pend_preds = sorted({pred for p in plans_missing_facts for pred in p["pendingHardPredicates"]})
            reasons.append(
                f"{len(plans_missing_facts)} path(s) reach the goal with missing hard-constraint facts {pend_preds}. "
                "They do not count as reachable with require_proven_hard_constraints=True."
            )
        if hard_constraint_rejections:
            reason_codes.append("hard_constraint_conflict")
            reasons.extend(sorted(hard_constraint_rejections))
        if truncated:
            reason_codes.append("state_budget_truncated")
            reasons.append(f"State space exceeded max_states={max_states}; deeper paths were not exhausted")
        if not reason_codes:
            reason_codes.append("no_legal_combination_within_depth")
            reasons.append(f"No legal action sequence within max_depth={max_depth} meets the goal and the hard constraints")

    return {
        "goalId": goal.id,
        "initialOverwrites": init_prop["overwrittenRecordedValues"],
        "initialWriteConflicts": init_prop["writeConflicts"],
        "goalLabel": goal.label,
        "reachable": len(found_plans) > 0,
        "provenReachable": any(p["hardConstraintsProvenOk"] for p in found_plans),
        "reachabilityStatus": (
            ("undetermined_truncated" if truncated
             else "undetermined_rule_order" if order_dependent_search else "unreachable") if not found_plans
            else "proven" if any(p["hardConstraintsProvenOk"] for p in found_plans)
            else "pending_facts" if has_conflict_free_plan
            else "pending_rule_order"
        ),
        "dependsOnRuleOrder": not has_conflict_free_plan if found_plans else order_dependent_search,
        "alreadySatisfied": seeking_at_start,
        "planCount": len(found_plans),
        "plans": found_plans,
        "pendingPlans": pending_plans,
        "statesExpanded": expanded,
        "writeConflictSteps": conflict_steps,
        "memoizeEnabled": bool(memoize),
        "memoHits": memo_hits,
        "truncated": truncated,
        "failureReasonCodes": reason_codes,
        "primaryFailureReasonCode": reason_codes[0] if reason_codes else None,
        "structuralGap": structural_gap,
        "leverageGap": leverage_gaps,
        "uncomputableOrBlockedReasons": reasons,
    }


def explain(
    branch: dict[str, Any],
    *,
    observation: Observation | None = None,
) -> dict[str, Any]:
    """Operator 7: Structured causal path explanation + partial-observation blind-spot diff."""
    chain: list[dict[str, Any]] = []
    for st in branch["steps"]:
        chain.append({
            "tick": st["tick"],
            "trigger": st["actionLabel"],
            "firstOrder": [e for e in st["propagationEvents"] if e["hop"] == 1],
            "secondOrder": [e for e in st["propagationEvents"] if e["hop"] >= 2],
            "hardConstraintsOk": st["hardConstraintsOk"],
            "violatedConstraints": st["violatedConstraints"],
        })

    obs_report = observation.snapshot(branch["finalState"]) if observation is not None else None
    blind_spots: list[str] = []
    if obs_report is not None:
        for ref, actual in obs_report["hiddenActual"].items():
            blind_spots.append(f"Observer `{obs_report['observerId']}` cannot see `{ref}` (actual value={actual!r})")

    summary_lines: list[str] = []
    for item in chain:
        fo = "; ".join(f"{e['source']}->{e['target']}({e['ruleLabel']})" for e in item["firstOrder"]) or "no direct propagation"
        so = "; ".join(f"{e['source']}->{e['target']}({e['ruleLabel']})" for e in item["secondOrder"]) or "no second-order propagation"
        summary_lines.append(
            f"t={item['tick']} action[{item['trigger']}] -> first-order[{fo}] -> second-order[{so}]"
            + (f" -> violates {item['violatedConstraints']}" if item["violatedConstraints"] else " -> constraints ok")
        )

    return {
        "branchId": branch["branchId"],
        "actionPath": branch["actionPath"],
        "causalChain": chain,
        "summaryLines": summary_lines,
        "observation": obs_report,
        "observerBlindSpots": blind_spots,
    }
