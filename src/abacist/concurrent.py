"""Several actors acting in the same tick.

`core.simulate` advances one action per tick, so k actors doing unrelated things
appear as k! orderings of the same events. Here every tick is a *joint step*: each actor
takes at most one of its legal actions (or stays idle) and all chosen actions happen
together. Unrelated actions therefore share one tick and one branch.

Two actions cannot share a tick when they interfere (the usual mutex test for parallel
plans): one writes a reference that the other reads in a precondition, or both write the
same reference with different, non-commuting write sequences ("both grab the last item").
Such pairs are not lost: they are explored in successive ticks instead, and every rejected
joint step is counted by reason.

Constraint handling follows `core`: hard constraints with `scope="path"` are path
invariants checked at every tick (including the start state as tick 0); `scope="final"`
constraints are judged at the end of a branch or at the goal.
"""
from __future__ import annotations

import itertools
import json
from collections import deque
from typing import Any

from .core import (
    Action,
    Constraint,
    Goal,
    PropagationRule,
    WorldState,
    _BlockedActionObserver,
    _canonical_json_default,
    _checkpoint,
    _accumulation_commutes,
    _json_number_form,
    _path_invariant_status,
    _ref_location,
    _step_write_conflicts,
    check,
    enumerate_actions,
    propagate,
    settle_initial,
)


def _reads(action: Action) -> set[str]:
    refs = set()
    for p in action.preconditions:
        refs.add(_ref_location(p.ref))
        if p.op.endswith("_ref"):
            refs.add(_ref_location(str(p.value)))
    for e in action.effects:
        if e.op in ("set_ref", "add_ref", "max_ref"):
            refs.add(_ref_location(str(e.value)))
    return refs


def _writes(action: Action) -> dict[str, list[tuple[str, Any]]]:
    out: dict[str, list[tuple[str, Any]]] = {}
    for e in action.effects:
        out.setdefault(_ref_location(e.ref, write=True), []).append((e.op, e.value))
    return out


def _seq_key(seq: list[tuple[str, Any]]) -> str:
    # values as JSON means them: `true` and `1` differ, `2` and `2.0` do not
    return json.dumps([[op, _json_number_form(v)] for op, v in seq], sort_keys=True, ensure_ascii=False,
                      default=_canonical_json_default)


def interference(a: Action, b: Action, state: WorldState | None = None) -> str | None:
    """Return why `a` and `b` cannot share a tick, or None if they are independent.

    Two writes of one field are independent when they are the same write sequence, or when both
    only add and the additions provably commute in `state` (see `_accumulation_commutes`:
    4-decimal amounts and start value; without a state, additions are not assumed to commute)."""
    wa, wb = _writes(a), _writes(b)
    for ref in sorted(set(wa) & set(wb)):
        both_add = all(op == "add" for op, _ in wa[ref] + wb[ref])
        if both_add:
            adds = [[e for e in act.effects if _ref_location(e.ref, write=True) == ref] for act in (a, b)]
            if state is None or not _accumulation_commutes(state, adds):
                return f"write_conflict:{ref}"
        elif _seq_key(wa[ref]) != _seq_key(wb[ref]):
            return f"write_conflict:{ref}"
    for ref in sorted(set(wa) & _reads(b)):
        return f"reads_other_write:{b.id}<-{a.id}:{ref}"
    for ref in sorted(set(wb) & _reads(a)):
        return f"reads_other_write:{a.id}<-{b.id}:{ref}"
    return None


def enumerate_joint_steps(
    state: WorldState,
    actions: list[Action],
    constraints: list[Constraint] | None = None,
    *,
    used_non_repeatable: set[str] | None = None,
    allow_idle: bool = True,
    max_joint_steps: int = 4096,
) -> dict[str, Any]:
    """All joint steps available in `state` (each actor: one legal action or idle)."""
    enum = enumerate_actions(state, actions, constraints or [], used_non_repeatable=used_non_repeatable)
    by_id = {a.id: a for a in actions}
    per_actor: dict[str, list[Action]] = {}
    for la in enum["legalActions"]:
        act = by_id[la["actionId"]]
        per_actor.setdefault(act.actor, []).append(act)
    actors = sorted(per_actor)
    options = [([None] if allow_idle else []) + per_actor[a] for a in actors]
    joint: list[tuple[Action, ...]] = []
    rejected: dict[str, int] = {}
    truncated = False
    for combo in itertools.product(*options):
        _checkpoint()
        chosen = tuple(x for x in combo if x is not None)
        if not chosen:
            continue
        reason = None
        for i in range(len(chosen)):
            for j in range(i + 1, len(chosen)):
                reason = interference(chosen[i], chosen[j], state)
                if reason:
                    break
            if reason:
                break
        if reason:
            kind = reason.split(":", 1)[0]
            rejected[kind] = rejected.get(kind, 0) + 1
            continue
        if len(joint) >= max_joint_steps:
            truncated = True
            break
        joint.append(chosen)
    return {
        "actors": actors,
        "jointSteps": joint,
        "rejectedByReason": dict(sorted(rejected.items())),
        "truncated": truncated,
        "blockedActions": enum["blockedActions"],
    }


def _apply_joint_actions(state: WorldState, chosen: tuple[Action, ...]) -> WorldState:
    """Advance one tick and apply the joint actions, before the rules run."""
    nxt = state.clone()
    nxt.clock.advance(1)
    for act in sorted(chosen, key=lambda a: (a.actor, a.id)):
        for eff in act.effects:
            eff.apply(nxt)
    return nxt


def _apply_joint(state: WorldState, chosen: tuple[Action, ...], prop_rules, constraints, max_hops):
    prop = propagate(_apply_joint_actions(state, chosen), prop_rules, max_hops=max_hops)
    return prop["finalState"], prop, check(prop["finalState"], constraints)


def _joint_record(tick: int, chosen: tuple[Action, ...], chk: dict[str, Any], inv_violated: list[str], prop) -> dict[str, Any]:
    rec = {
        "tick": tick,
        "joint": {a.actor: a.id for a in sorted(chosen, key=lambda a: a.actor)},
        "actionIds": sorted(a.id for a in chosen),
        "hardConstraintsOk": chk["hardConstraintsOk"],
        "violatedConstraints": [v["constraintId"] for v in chk["violated"]],
    }
    if inv_violated:
        rec["violatedPathInvariants"] = inv_violated
    if prop["writeConflicts"]:
        rec["writeConflicts"] = prop["writeConflicts"]
    return rec


def simulate_concurrent(
    initial_state: WorldState,
    actions: list[Action],
    prop_rules: list[PropagationRule],
    constraints: list[Constraint],
    *,
    horizon: int = 2,
    max_branches: int = 256,
    allow_idle: bool = True,
    include_wait_tick: bool = False,
    memoize_states: bool = False,
    max_hops: int = 4,
) -> dict[str, Any]:
    """Forward evolution where each tick is a joint step of all actors.

    `include_wait_tick=True` also lets time pass with nobody acting (natural propagation);
    when no joint step exists a wait tick is always used. Children are offered round-robin
    across parents when `max_branches` is reached; dropped branches are counted.
    """
    settled = settle_initial(initial_state, prop_rules, max_hops=max_hops)   # step 0, as in plan_concurrent
    init_chk = check(settled["finalState"], constraints)
    init_bad, init_unknown = _path_invariant_status(init_chk, constraints)
    frontier = [{
        "state": settled["finalState"].clone(), "used": set(), "steps": [], "cost": 0.0,
        "firstViolation": 0 if init_bad else None, "invUnknown": tuple(sorted(init_unknown)),
    }]
    truncated = 0
    rejected_total: dict[str, int] = {}
    joint_truncated = False
    memo_hits = 0
    write_conflict_count = len(settled["writeConflicts"])
    for depth in range(1, horizon + 1):
        offers: list[list[tuple[tuple[Any, ...], dict[str, Any]]]] = []
        for node in frontier:
            _checkpoint()
            js = enumerate_joint_steps(node["state"], actions, constraints,
                                       used_non_repeatable=node["used"], allow_idle=allow_idle)
            joint_truncated = joint_truncated or js["truncated"]
            for k, v in js["rejectedByReason"].items():
                rejected_total[k] = rejected_total.get(k, 0) + v
            choices: list[tuple[Action, ...]] = list(js["jointSteps"])
            if include_wait_tick or not choices:
                choices.append(())
            node_offers = []
            for chosen in choices:
                nxt, prop, chk = _apply_joint(node["state"], chosen, prop_rules, constraints, max_hops)
                write_conflict_count += len(prop["writeConflicts"])
                inv_bad, inv_unknown = _path_invariant_status(chk, constraints)
                first = node["firstViolation"]
                if first is None and inv_bad:
                    first = depth
                inv_unk = tuple(sorted(set(node["invUnknown"]) | set(inv_unknown)))
                used = set(node["used"]) | {a.id for a in chosen if not a.repeatable}
                cand = {
                    "state": nxt, "used": used,
                    "steps": node["steps"] + [_joint_record(nxt.clock.tick, chosen, chk, inv_bad, prop)],
                    "cost": round(node["cost"] + sum(a.cost for a in chosen), 4),
                    "firstViolation": first, "invUnknown": inv_unk, "lastCheck": chk,
                }
                if memoize_states:
                    sig = (nxt.canonical_signature(), frozenset(used), first is None, inv_unk)
                else:
                    sig = (nxt.canonical_signature(), tuple(tuple(s["actionIds"]) for s in cand["steps"]))
                node_offers.append((sig, cand))
            offers.append(node_offers)
        nxt_map: dict[tuple[Any, ...], dict[str, Any]] = {}
        longest = max((len(o) for o in offers), default=0)
        for rank in range(longest):
            for node_offers in offers:
                _checkpoint()
                if rank >= len(node_offers):
                    continue
                sig, cand = node_offers[rank]
                if sig in nxt_map:
                    if memoize_states:
                        memo_hits += 1
                        if (cand["cost"], str(cand["steps"])) < (nxt_map[sig]["cost"], str(nxt_map[sig]["steps"])):
                            nxt_map[sig] = cand
                    continue
                if len(nxt_map) >= max_branches:
                    truncated += 1
                    continue
                nxt_map[sig] = cand
        frontier = list(nxt_map.values())

    branches = []
    for idx, node in enumerate(sorted(frontier, key=lambda n: [s["actionIds"] for s in n["steps"]]), start=1):
        _checkpoint()
        chk = node.get("lastCheck") or check(node["state"], constraints)
        branches.append({
            "branchId": f"cbranch_{idx}",
            "jointPath": [s["joint"] for s in node["steps"]],
            "steps": node["steps"],
            "totalCost": node["cost"],
            "hardConstraintsOk": chk["hardConstraintsOk"],
            "hardConstraintsProvenOk": chk["hardConstraintsProvenOk"],
            "pathInvariantsOk": node["firstViolation"] is None,
            "pathInvariantsProvenOk": node["firstViolation"] is None and not node["invUnknown"],
            "firstInvariantViolationDepth": node["firstViolation"],
            "pathInvariantUnknownPredicates": list(node["invUnknown"]),
            "finalState": node["state"],
        })
    return {
        "horizon": horizon,
        "branchCount": len(branches),
        "branches": branches,
        "truncatedBranches": truncated,
        "propagationWriteConflictCount": write_conflict_count,
        "rejectedJointStepsByReason": dict(sorted(rejected_total.items())),
        "jointStepEnumerationTruncated": joint_truncated,
        "memoizeStates": bool(memoize_states),
        "memoHits": memo_hits,
        "pathEnumerationComplete": (not memoize_states) and truncated == 0 and not joint_truncated,
        "initialOverwrites": settled["overwrittenRecordedValues"],
        "initialWriteConflicts": settled["writeConflicts"],
    }


def plan_concurrent(
    initial_state: WorldState,
    goal: Goal,
    actions: list[Action],
    prop_rules: list[PropagationRule],
    constraints: list[Constraint],
    *,
    max_ticks: int = 3,
    require_hard_constraints: bool = True,
    allow_idle: bool = True,
    allow_wait_tick: bool = False,
    max_states: int = 4096,
    max_joint_steps: int = 4096,
    max_hops: int = 4,
    _observe_blocked: _BlockedActionObserver | None = None,
) -> dict[str, Any]:
    """Fewest-ticks plans when actors may act in the same tick.

    `minTicks` is the earliest returned goal witness. `minProvenTicks` is the earliest
    witness with satisfied hard constraints throughout their required scope and no rule
    conflicts. Breadth-first search continues past an earlier unproven witness. `plans`
    includes both tiers without duplication, and `provenPlans` selects the earliest proven
    tier. When truncated, the minima describe the routes found within the search budgets.

    Each plan reports missing hard facts, its own `writeConflicts`, and the first hard
    path-invariant violation depth. All three include evidence from tick 0. Relaxed search
    can return a goal reached with known violations as `reachable_relaxed_constraints`.
    `max_joint_steps` limits the legal joint steps enumerated per state. Either
    `stateBudgetTruncated` or `jointStepEnumerationTruncated` can set `truncated`.
    """
    init_prop = settle_initial(initial_state, prop_rules, max_hops=max_hops)
    init_chk = check(init_prop["finalState"], constraints)
    init_bad, init_unknown = _path_invariant_status(init_chk, constraints)
    base = {"goalId": goal.id, "goalLabel": goal.label, "initialOverwrites": init_prop["overwrittenRecordedValues"],
            "initialWriteConflicts": init_prop["writeConflicts"]}
    init_conflicts = _step_write_conflicts(init_prop["writeConflicts"], 0)
    if require_hard_constraints and init_bad:
        return {**base, "reachable": False, "plans": [], "provenPlans": [], "minTicks": None, "minProvenTicks": None,
                "statesExpanded": 0, "truncated": False, "stateBudgetTruncated": False,
                "jointStepEnumerationTruncated": False,
                "provenReachable": False, "writeConflictSteps": 0,
                "reachabilityStatus": "undetermined_rule_order" if init_conflicts else "unreachable",
                "dependsOnRuleOrder": bool(init_conflicts),
                "failureReasonCodes": ["hard_constraint_conflict"]}

    plans: list[dict[str, Any]] = []
    min_ticks: int | None = None
    min_proven_ticks: int | None = None
    has_pending_facts = has_pending_order = False

    def record_goal(
        state: WorldState, chk: dict[str, Any], path: list[dict[str, str]], cost: float,
        path_pending: tuple[str, ...], conflicts: tuple[dict[str, Any], ...], first_violation: int | None,
    ) -> None:
        nonlocal min_ticks, min_proven_ticks, has_pending_facts, has_pending_order
        if not goal.is_satisfied(state) or (require_hard_constraints and not chk["hardConstraintsOk"]):
            return
        depth = len(path)
        pending = sorted(set(path_pending) | set(chk["unknownHardPredicates"]))
        proven = chk["hardConstraintsProvenOk"] and not pending and not conflicts and first_violation is None
        if min_ticks is None:
            min_ticks = depth
        if proven and min_proven_ticks is None:
            min_proven_ticks = depth
        if depth != min_ticks and not (proven and depth == min_proven_ticks):
            return

        first_conflict = conflicts[0]["step"] if conflicts else depth + 1
        known_violation = ((first_violation is not None and first_violation < first_conflict)
                           or (not conflicts and not chk["hardConstraintsOk"]))
        if not proven and not known_violation:
            has_pending_facts |= not conflicts
            has_pending_order |= bool(conflicts)
        plans.append({"jointPath": path, "totalCost": cost, "pendingHardPredicates": pending,
                      "hardConstraintsProvenOk": proven, "writeConflicts": list(conflicts),
                      "firstInvariantViolationDepth": first_violation, "finalState": state})

    def can_expand(
        depth: int, path_pending: tuple[str, ...], conflicts: tuple[dict[str, Any], ...],
        first_violation: int | None,
    ) -> bool:
        if depth >= max_ticks or (min_proven_ticks is not None and depth >= min_proven_ticks):
            return False
        # Only recoverable evidence gaps are worth exploring after finding a goal witness.
        return min_ticks is None or depth < min_ticks or not (path_pending or conflicts or first_violation is not None)

    initial = init_prop["finalState"]
    init_pending = tuple(sorted(init_unknown))
    init_violation = 0 if init_bad else None
    record_goal(initial, init_chk, [], 0.0, init_pending, init_conflicts, init_violation)
    queue = deque([(initial, [], set(), 0.0, init_pending, init_conflicts, init_violation)])
    seen: dict[tuple[Any, ...], float] = {}
    conflict_steps = 0
    expanded = 0
    state_truncated = joint_truncated = False
    rejections: set[str] = set()
    while queue:
        _checkpoint()
        st, path, used, cost, pending, path_conflicts, first_violation = queue.popleft()
        if not can_expand(len(path), pending, path_conflicts, first_violation):
            continue
        js = enumerate_joint_steps(st, actions, constraints, used_non_repeatable=used,
                                   allow_idle=allow_idle, max_joint_steps=max_joint_steps)
        if _observe_blocked is not None:
            _observe_blocked(path, js["blockedActions"])
        joint_truncated |= js["truncated"]
        choices: list[tuple[Action, ...]] = list(js["jointSteps"])
        if allow_wait_tick:
            choices.append(())
        for chosen in choices:
            _checkpoint()
            nxt, prop, chk = _apply_joint(st, chosen, prop_rules, constraints, max_hops)
            step_conflicts = prop["writeConflicts"]
            new_conflicts = path_conflicts
            depth = len(path) + 1
            if step_conflicts:
                conflict_steps += 1
                new_conflicts += _step_write_conflicts(step_conflicts, depth)
            inv_bad, inv_unknown = _path_invariant_status(chk, constraints)
            new_path = path + [{a.actor: a.id for a in sorted(chosen, key=lambda a: a.actor)}]
            if require_hard_constraints and inv_bad:
                rejections.update(inv_bad)
                continue
            new_violation = first_violation
            if new_violation is None and inv_bad:
                new_violation = depth
            new_pending = tuple(sorted(set(pending) | set(inv_unknown)))
            new_cost = round(cost + sum(a.cost for a in chosen), 4)
            record_goal(nxt, chk, new_path, new_cost, new_pending, new_conflicts, new_violation)
            if not can_expand(depth, new_pending, new_conflicts, new_violation):
                continue
            new_used = used | {a.id for a in chosen if not a.repeatable}
            conflict_depth = new_conflicts[0]["step"] if new_conflicts else None
            key = (nxt.canonical_signature(), frozenset(new_used), new_pending, conflict_depth, new_violation)
            if key in seen and seen[key] <= new_cost:
                continue
            if expanded >= max_states:
                state_truncated = True
                continue
            seen[key] = new_cost
            expanded += 1
            queue.append((nxt, new_path, new_used, new_cost, new_pending, new_conflicts, new_violation))
    plans.sort(key=lambda p: (len(p["jointPath"]), p["totalCost"], json.dumps(p["jointPath"], sort_keys=True)))
    proven_plans = [p for p in plans if p["hardConstraintsProvenOk"]]
    codes = []
    truncated = state_truncated or joint_truncated
    order_dependent_search = bool(conflict_steps or init_conflicts)
    if not plans:
        if order_dependent_search:
            codes.append("rule_order_dependent")
        if rejections:
            codes.append("hard_constraint_conflict")
        if state_truncated:
            codes.append("state_budget_truncated")
        if joint_truncated:
            codes.append("joint_step_budget_truncated")
        if not codes:
            codes.append("no_legal_combination_within_ticks")
        status = ("undetermined_truncated" if truncated else
                  "undetermined_rule_order" if order_dependent_search else "unreachable")
        depends_on_rule_order = order_dependent_search
    elif proven_plans:
        status, depends_on_rule_order = "proven", False
    elif has_pending_facts:
        status, depends_on_rule_order = "pending_facts", False
    elif has_pending_order:
        status, depends_on_rule_order = "pending_rule_order", True
    else:
        status = "reachable_relaxed_constraints"
        depends_on_rule_order = all(p["writeConflicts"] for p in plans)
    return {**base, "reachable": bool(plans), "minTicks": min_ticks, "minProvenTicks": min_proven_ticks,
            "plans": plans, "provenPlans": proven_plans,
            "reachabilityStatus": status, "writeConflictSteps": conflict_steps,
            "dependsOnRuleOrder": depends_on_rule_order, "provenReachable": bool(proven_plans),
            "statesExpanded": expanded, "truncated": truncated, "stateBudgetTruncated": state_truncated,
            "jointStepEnumerationTruncated": joint_truncated,
            "failureReasonCodes": codes}


def actor_threads(branch: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Split a concurrent branch into one thread per actor: what each actor did and when."""
    threads: dict[str, list[dict[str, Any]]] = {}
    for step in branch["steps"]:
        for actor, aid in step["joint"].items():
            threads.setdefault(actor, []).append({"tick": step["tick"], "actionId": aid})
    return dict(sorted(threads.items()))
