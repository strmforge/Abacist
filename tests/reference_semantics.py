"""A deliberately simple, slow reference for the semantics the engine claims.

Only the atoms are borrowed from the engine (evaluating one predicate, applying one effect,
binding placeholders). Everything composed is written again here, exhaustively and without
shortcuts, so that the fast entry points can be checked against it on many small worlds:

- a hop fires every (relation, rule) binding not yet fired whose conditions hold at the start of
  the hop, applied in (relation id, rule id) order; a reference is in conflict when some other
  order of the hop's firings leaves it with a different value (all orders are tried);
- step 0 applies only the rules marked settle=True; every step applies one action, then all
  rules; rules stop when a hop changes nothing (at most `max_hops` hops);
- a goal is reachable within `depth` when some sequence of legal actions (a precondition that
  cannot be evaluated is not met; a non-repeatable action is used at most once) meets the goal
  after some prefix, no hard constraint with scope "final" is violated at that point, and no
  hard constraint with scope "path" is violated in any state on the way, step 0 included.
  Constraints that cannot be evaluated do not disqualify a path.
"""
from __future__ import annotations

import itertools
from typing import Any

from abacist.core import Constraint, StateEffect, WorldState, _bind_effect, _bind_predicate, _resolve_ref


def _key(ref: str) -> str:
    return ref[4:] if ref.startswith("var.") else ref


def _value(state: WorldState, ref: str) -> Any:
    return _resolve_ref(state, ref)


def propagate(state: WorldState, rules: list[Any], max_hops: int = 4) -> tuple[WorldState, list[set[str]]]:
    """Returns the state after propagation and, per hop, the references in conflict."""
    cur = state.clone()
    fired: set[tuple[str, str]] = set()
    conflicts: list[set[str]] = []
    for _ in range(max_hops):
        firings = []
        for rel in sorted(cur.relations.values(), key=lambda r: r.id):
            for rule in sorted(rules, key=lambda r: r.id):
                if rel.kind != rule.relation_kind or (rule.id, rel.id) in fired:
                    continue
                if rule.require_active and not rel.active:
                    continue
                preds = [_bind_predicate(p, rel.source, rel.target, rel.id)
                         for p in rule.source_conditions + rule.target_conditions + rule.relation_conditions]
                if all(p.holds(cur) for p in preds):
                    firings.append(((rule.id, rel.id),
                                    [_bind_effect(e, rel.source, rel.target, rel.id) for e in rule.effects]))
        if not firings:
            break
        pre = cur.clone()
        written = {_key(e.ref) for _, effs in firings for e in effs}
        results = []
        for order in itertools.permutations(range(len(firings))):
            st = pre.clone()
            try:
                for i in order:
                    for e in firings[i][1]:
                        e.apply(st)
                results.append(st)
            except Exception:  # noqa: BLE001
                results.append(None)
        actual = results[0]                    # permutations() starts with the identity order
        assert actual is not None
        hop_conflicts = set()
        for other in results[1:]:
            for ref in written:
                if other is None or _value(other, ref) != _value(actual, ref):
                    hop_conflicts.add(ref)
        conflicts.append(hop_conflicts)
        fired |= {f for f, _ in firings}
        # The hop counts as a change when any firing changed the state as it was applied.
        changed, st = False, pre.clone()
        for _, effs in firings:
            before = st.canonical_signature()
            for e in effs:
                e.apply(st)
            changed = changed or st.canonical_signature() != before
        cur = actual
        if not changed:
            break
    return cur, conflicts


def settle(state: WorldState, rules: list[Any]) -> tuple[WorldState, set[str]]:
    final, conflicts = propagate(state, [r for r in rules if r.settle])
    return final, set().union(*conflicts) if conflicts else set()


class _Idle:
    effects: list[Any] = []


_IDLE = _Idle()


def step(state: WorldState, action: Any, rules: list[Any]) -> WorldState:
    nxt = state.clone()
    nxt.clock.advance(1)
    for e in action.effects:
        e.apply(nxt)
    return propagate(nxt, rules)[0]


def _violated(state: WorldState, constraints: list[Constraint], scope: str) -> bool:
    for c in constraints:
        if c.severity != "hard" or getattr(c, "scope", "final") != scope:
            continue
        if any(p.evaluate(state) == "false" for p in c.conditions):
            return True
    return False


def reachable(state: WorldState, goal: Any, actions: list[Any], rules: list[Any], constraints: list[Constraint],
              depth: int) -> tuple[int | None, set[tuple[str, ...]]]:
    """Earliest number of steps at which the goal is reached acceptably, and the paths of that length."""
    start, _ = settle(state, rules)
    if _violated(start, constraints, "path"):
        return None, set()
    frontier = [((), start, frozenset())]
    for length in range(depth + 1):
        hits = {path for path, st, _ in frontier
                if goal.is_satisfied(st) and not _violated(st, constraints, "final")}
        if hits:
            return length, hits
        if length == depth:
            break
        nxt = []
        for path, st, used in frontier:
            if goal.is_satisfied(st) and not _violated(st, constraints, "final"):
                continue
            for a in actions:
                if (not a.repeatable and a.id in used) or not all(p.holds(st) for p in a.preconditions):
                    continue
                st2 = step(st, a, rules)
                if _violated(st2, constraints, "path"):
                    continue
                nxt.append((path + (a.id,), st2, used | {a.id}))
        frontier = nxt
    return None, set()


def path_is_acceptable(state: WorldState, path: list[str], actions: list[Any], rules: list[Any],
                       constraints: list[Constraint]) -> bool:
    """Does this exact action path run, never break a path invariant (step 0 included), and end
    without a violated final hard constraint?"""
    by_id = {a.id: a for a in actions}
    st, _ = settle(state, rules)
    if _violated(st, constraints, "path"):
        return False
    for aid in path:
        if aid is None:                        # a step in which nobody acts: time passes, rules fire
            st = step(st, _IDLE, rules)
        else:
            a = by_id[aid]
            if not all(p.holds(st) for p in a.preconditions):
                return False
            st = step(st, a, rules)
        if _violated(st, constraints, "path"):
            return False
    return not _violated(st, constraints, "final")


__all__ = ["propagate", "settle", "step", "reachable", "path_is_acceptable", "StateEffect"]
