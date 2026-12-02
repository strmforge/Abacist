"""Questions asked of a built world, answered together with what each answer rests on.

Every answer names its basis:
    "observed"                 every fact it uses was seen directly (or a closed-world default)
    "depends_on_reports"       at least one fact is only reported by someone
    "depends_on_assumptions"   at least one fact is assumed, or a missing field was read as
                               "absent" without a closed-world declaration
    "hypothetical"             it uses a what-if override

and its answer is one of
    "yes"                 a plan exists and every hard constraint on it can be evaluated
    "yes_if_facts"        a plan exists, but hard-constraint facts it needs are not recorded
    "not_within_depth"    the search within max_depth was exhausted without a plan
    "no"                  the starting state already breaks a hard path invariant
    "undetermined"        a budget ended the search or rule conflicts leave reachability unresolved

Every answer also says `dependsOnRuleOrder`: true when what it reports was computed through a
step whose rules wrote a field in an order-dependent way (a write conflict: the value depended
only on rule ids). The answer is then the one for the rule order used; under another rule order
it may differ. The conflicts are listed (`startWriteConflicts`, `planWriteConflicts`, counts of
conflicted steps or branches) so a caller can refuse to rely on it.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from .concurrent import _apply_joint_actions, plan_concurrent, simulate_concurrent
from .core import (
    Action,
    Constraint,
    Goal,
    StatePredicate,
    WorldState,
    _path_sort_key,
    _bind_effect,
    _checkpoint,
    _bind_predicate,
    _diff_states,
    _ref_location,
    _resolve_ref,
    check,
    plan,
    propagate,
    settle_initial,
    simulate,
)
from .world import Built, build, norm_ref

ANSWER = {"proven": "yes", "pending_facts": "yes_if_facts", "unreachable": "not_within_depth",
          "undetermined_truncated": "undetermined", "undetermined_rule_order": "undetermined"}
_WEAKNESS = {"hypothetical": 0, "assumed": 1, "absent": 1, "reported": 2, "closed": 3, "observed": 3}


# ---------------------------------------------------------------- reads and writes
def _pred_reads(p: StatePredicate) -> list[str]:
    refs = [norm_ref(p.ref)]
    if p.op.endswith("_ref"):
        refs.append(norm_ref(str(p.value)))
    return refs


def _action_reads(a: Action) -> list[str]:
    refs: list[str] = []
    for p in a.preconditions:
        refs += _pred_reads(p)
    for e in a.effects:
        if e.op in ("add", "add_ref", "max_ref"):
            refs.append(_write_location(e.ref))  # the new value depends on the old one
        if e.op in ("set_ref", "add_ref", "max_ref"):
            refs.append(norm_ref(str(e.value)))
    return refs


def _write_location(ref: str) -> str:
    return norm_ref(_ref_location(ref, write=True))


def _describe_support(built: Built, ref: str, absent_ops: set[str]) -> dict[str, Any]:
    s = built.support.get(ref)
    if s is not None:
        out = {"ref": ref, "value": s["value"], "evidence": s["evidence"]}
        if s["claims"]:
            sources = []
            for claim in s["claims"]:
                source = {"claim": claim["id"], "evidence": claim["evidence"], "source": claim["source"]}
                if "anchors" in claim:
                    source["anchors"] = claim["anchors"]
                sources.append(source)
            out["sources"] = sources
        if s["closedBy"]:
            out["closedBy"] = s["closedBy"]
        return out
    contested = next((c for c in built.contested if c["ref"] == ref), None)
    if contested:
        return {"ref": ref, "value": None, "evidence": "contested", "claims": contested["claims"]}
    if "rule" in absent_ops:
        note = ("not recorded; a propagation rule tests it and treats 'unknown' as 'does not hold'. "
                "Record it, or declare a closed world for it, if that is really the case")
    elif absent_ops:
        note = ("read as absent; no claim and no closed-world entry, so this treats "
                "'not recorded' as 'not there'")
    else:
        note = "not recorded"
    return {"ref": ref, "value": None, "evidence": "absent", "note": note}


def _rule_bindings(built: Built) -> list[dict[str, Any]]:
    """Every (rule, relation) pair a propagation rule can fire on, with what it reads and writes."""
    out = []
    relations = sorted(built.state.relations.values(), key=lambda r: r.id)
    for rule in sorted(built.rules, key=lambda r: r.id):
        for rel in relations:
            if rel.kind != rule.relation_kind:
                continue
            reads: list[tuple[str, str | None]] = []
            if rule.require_active:
                reads.append((f"rel.{rel.id}.active", "eq"))
            for p in rule.source_conditions + rule.target_conditions + rule.relation_conditions:
                bp = _bind_predicate(p, rel.source, rel.target, rel.id)
                reads += [(r, bp.op) for r in _pred_reads(bp)]
            writes = []
            for e in rule.effects:
                be = _bind_effect(e, rel.source, rel.target, rel.id)
                writes.append(_write_location(be.ref))
                if be.op in ("add", "add_ref", "max_ref"):
                    reads.append((_write_location(be.ref), None))
                if be.op in ("set_ref", "add_ref", "max_ref"):
                    reads.append((norm_ref(str(be.value)), None))
            out.append({"rule": rule.id, "relation": rel.id, "reads": reads, "writes": writes})
    return out


def _relevant_rules(built: Built, read_refs: set[str], bindings: list[dict[str, Any]] | None = None
                    ) -> list[dict[str, Any]]:
    """Rule bindings that can write anything in `read_refs`, closed under chaining.

    A binding counts whether or not it fired: a rule that did not fire may have been held
    back by a fact, and that fact matters just as much.
    """
    if bindings is None:
        bindings = _rule_bindings(built)
    wanted = set(read_refs)
    chosen: list[dict[str, Any]] = []
    changed = True
    while changed:
        changed = False
        for b in bindings:
            if b in chosen or not wanted.intersection(b["writes"]):
                continue
            chosen.append(b)
            for r, _ in b["reads"]:
                if r not in wanted:
                    wanted.add(r)
                    changed = True
            changed = True
    return chosen


def _recorded(built: Built) -> set[str]:
    """Refs with a value in the ledger: claimed, closed-world default, or contested."""
    return set(built.support) | {c["ref"] for c in built.contested}


def _rule_writes(prop: dict[str, Any], writes_of: dict[tuple[str, str], list[str]],
                 only: set[tuple[str, str]] | None = None) -> dict[str, list[str]]:
    """Refs written by the rule firings of one propagation run, with the firings that wrote them."""
    out: dict[str, list[str]] = {}
    for ev in prop["events"]:
        key = (ev["ruleId"], ev["relationId"])
        if only is not None and key not in only:
            continue
        for w in writes_of.get(key, []):
            label = f"{key[0]}@{key[1]}"
            if label not in out.setdefault(w, []):
                out[w].append(label)
    return out


def _rule_reads_seen(bindings: list[dict[str, Any]], prop: dict[str, Any], before: Any,
                     writes_of: dict[tuple[str, str], list[str]],
                     recorded: set[str]) -> list[tuple[str, str, bool]]:
    """Reads by the given rule bindings, during one propagation run, that saw a value from
    before the run: the facts the run's outcome rests on.

    Decided from what the rules actually did, not from what they could write:
    - a rule whose relation was inactive before and after the run was never tested; only
      that relation's `active` field matters;
    - a recorded value is counted whenever a rule tests it, even if a rule may overwrite it;
    - `exists` and `missing` test absence itself, so they always count;
    - any other test of an unrecorded field fails while the field is empty; if a rule filled
      it during the run, the test is simply repeated with the real value, so it is not counted;
    - a value an effect reads counts only if that rule fired and no earlier hop produced it.
    `before` is the state the run started from. Returns (ref, op, empty_test) with op in
    exists, missing, rule; `empty_test` marks a test of an unrecorded field that stayed empty
    for the whole run, which a caller following a path may still see filled later.
    """
    after = prop["finalState"]
    fired: dict[tuple[str, str], int] = {}
    first_write: dict[str, int] = {}
    for ev in prop["events"]:
        key = (ev["ruleId"], ev["relationId"])
        fired.setdefault(key, ev["hop"])
        for w in writes_of.get(key, []):
            first_write[w] = min(first_write.get(w, ev["hop"]), ev["hop"])
    out: list[tuple[str, str, bool]] = []
    for b in bindings:
        hop = fired.get((b["rule"], b["relation"]))
        active_ref = f"rel.{b['relation']}.active"
        rel_before, rel_after = before.relations.get(b["relation"]), after.relations.get(b["relation"])
        dormant = (hop is None and rel_before is not None and not rel_before.active
                   and (rel_after is None or not rel_after.active))
        for r, op in b["reads"]:
            if dormant and r != active_ref:
                continue
            if op is None:                           # read by an effect
                if hop is None or (r not in recorded and first_write.get(r, hop) < hop):
                    continue
                out.append((r, "rule", False))
            elif op in ("exists", "missing"):
                out.append((r, op, False))
            elif r in recorded:
                out.append((r, "rule", False))
            elif r not in first_write:
                out.append((r, "rule", True))
    return out


def _is_structure(built: Built, ref: str) -> bool:
    """`rel.<id>.active|weight` of a declared relation with no claim: part of the model, not a fact."""
    parts = ref.split(".", 2)
    return (len(parts) == 3 and parts[0] == "rel" and parts[1] in built.state.relations
            and parts[2] in ("active", "weight") and ref not in built.support)


def _finish_facts(built: Built, order: list[str], absent_ops: dict[str, set[str]]) -> list[dict[str, Any]]:
    facts = [_describe_support(built, r, absent_ops.get(r, set())) for r in order
             if r != "clock.tick" and not _is_structure(built, r)]
    facts = [f for f in facts if not (f["evidence"] == "absent" and f["ref"] not in absent_ops)]
    facts.sort(key=lambda f: (_WEAKNESS.get(f["evidence"], 0), f["ref"]))
    return facts


def path_support(built: Built, path: Sequence[str | None], goal: Goal,
                 constraints: list[Constraint]) -> dict[str, Any]:
    """Facts from the starting state that a path's outcome depends on, weakest first.

    This includes facts read by propagation rules that can affect anything the path, the goal
    or a hard constraint reads (whether or not the rule fired), so the basis is never stronger
    than the weakest of them. Values produced by rules are listed under `derived`.
    """
    return _path_support_by_tick(built, [(aid,) if aid is not None else () for aid in path], goal, constraints)


def _path_support_by_tick(built: Built, ticks: list[Iterable[str]], goal: Goal,
                          constraints: list[Constraint]) -> dict[str, Any]:
    by_id = {a.id: a for a in built.actions}
    actions_by_tick = [tuple(by_id[aid] for aid in tick) for tick in ticks]
    written: set[str] = set()
    order: list[str] = []
    absent_ops: dict[str, set[str]] = {}

    def note(ref: str, op: str | None = None) -> None:
        if ref in written:
            return
        if op in ("missing", "exists", "rule"):
            absent_ops.setdefault(ref, set()).add(op)
        if ref not in order:
            order.append(ref)

    all_reads: set[str] = set()
    hard = [c for c in constraints if c.severity == "hard"]
    for c in hard:
        for p in c.conditions:
            all_reads.update(_pred_reads(p))
    for actions in actions_by_tick:
        for action in actions:
            all_reads.update(_action_reads(action))
    for p in goal.conditions:
        all_reads.update(_pred_reads(p))
    rules = _relevant_rules(built, all_reads)
    needed = all_reads | {r for b in rules for r, _ in b["reads"]}
    writes_of = {(b["rule"], b["relation"]): b["writes"] for b in _rule_bindings(built)}
    relevant_keys = {(b["rule"], b["relation"]) for b in rules}
    recorded = _recorded(built)
    produced: dict[str, list[str]] = {}
    empty_tests: list[str] = []

    def note_rule_reads(prop: dict[str, Any], before: Any, bindings: list[dict[str, Any]] | None = None) -> None:
        # Rules run on the recorded state and after every step. A field they test that
        # nobody recorded counts as "does not hold" for them, an unstated assumption, so it
        # is flagged, unless something fills it later on the path (checked at the end).
        for r, op, empty_test in _rule_reads_seen(rules if bindings is None else bindings, prop, before,
                                                  writes_of, recorded):
            if empty_test:
                if r not in written and r not in empty_tests:
                    empty_tests.append(r)
            else:
                note(r, op)
        for r, labels in _rule_writes(prop, writes_of, relevant_keys).items():
            for label in labels:
                if label not in produced.setdefault(r, []):
                    produced[r].append(label)

    for c in hard:
        if c.scope == "path":
            for p in c.conditions:
                for r in _pred_reads(p):
                    note(r, p.op)
    # Step 0, as the planner and the simulators see it (`settle_initial`): only rules marked
    # `settle` have run on the recorded state, so only their reads are facts of the start.
    start = settle_initial(built.state, built.rules)
    settling = {r.id for r in built.rules if r.settle}
    note_rule_reads(start, built.state, [b for b in rules if b["rule"] in settling])
    for d in _diff_states(built.state, start["finalState"]):
        written.add(norm_ref(d["ref"]))
    state = start["finalState"].clone()
    for actions in actions_by_tick:
        _checkpoint()
        for action in actions:
            for p in action.preconditions:
                for r in _pred_reads(p):
                    note(r, p.op)
            for r in _action_reads(action):
                note(r)
        written.update(_write_location(e.ref) for action in actions for e in action.effects)
        mid = _apply_joint_actions(state, actions)
        prop = propagate(mid, built.rules)
        note_rule_reads(prop, mid)   # rules see the state after all of this tick's actions
        final = prop["finalState"]
        written.update(norm_ref(d["ref"]) for d in _diff_states(state, final))
        state = final
    for p in goal.conditions:
        for r in _pred_reads(p):
            note(r, p.op)
    for c in hard:
        if c.scope == "final":
            for p in c.conditions:
                for r in _pred_reads(p):
                    note(r, p.op)
    for r in empty_tests:
        note(r, "rule")                   # skipped by note() if the path filled it after all
    facts = _finish_facts(built, order, absent_ops)
    out: dict[str, Any] = {"facts": facts, "basis": basis_of(facts)}
    derived = [{"ref": r, "producedBy": produced[r]} for r in sorted(produced) if r in needed]
    if derived:
        out["derived"] = derived
    return out


def _start_findings(overwrites: list[dict[str, Any]] | None, conflicts: list[dict[str, Any]] | None) -> dict[str, Any]:
    """What the rules marked settle did at the start that the record itself does not show."""
    out: dict[str, Any] = {}
    if overwrites:
        out["startOverwrites"] = overwrites
    if conflicts:
        out["startWriteConflicts"] = [{**c, "ref": norm_ref(c["ref"])} for c in conflicts]
    return out


_PLAN_CONFLICT_NOTE = ("the plan shown passes a step after which a field's value depends on the order in "
                       "which rules run (see planWriteConflicts), and no plan found avoids that; under another "
                       "rule order the answer may differ; fix the rules")
_SEARCH_CONFLICT_NOTE = ("no plan was found, but the search passed steps after which a field's value depended on the "
                         "order in which rules run; under another rule order a plan might exist; fix the rules")


_START_NOTES = {
    "startOverwrites": ("a rule marked settle replaced recorded values at the start (see startOverwrites): the "
                        "record and the rule disagree; check which one is right"),
    "startWriteConflicts": ("at the start, the value of a field depends on the order in which rules marked "
                            "settle run (see startWriteConflicts), i.e. only on rule ids; fix the rules"),
}


def basis_of(facts: list[dict[str, Any]]) -> str:
    kinds = {f["evidence"] for f in facts}
    if "hypothetical" in kinds:
        return "hypothetical"
    if kinds & {"assumed", "absent", "contested"}:
        return "depends_on_assumptions"
    if "reported" in kinds:
        return "depends_on_reports"
    return "observed"


def missing_facts(built: Built, goal: Goal | None = None) -> list[dict[str, Any]]:
    """Missing inputs across the world, optionally checking only one goal's own conditions."""
    goals = built.goals.values() if goal is None else [goal]
    return _missing_inputs(built, goals, built.actions, _rule_bindings(built))


def _missing_inputs(built: Built, goals: Iterable[Goal], actions: list[Action],
                    bindings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    present = set(built.support)
    contested = {c["ref"]: c for c in built.contested}
    writes = {_write_location(e.ref) for a in actions for e in a.effects}
    writes.update(ref for b in bindings for ref in b["writes"])
    needed: dict[str, set[str]] = {}

    def need(refs: Iterable[str], who: str) -> None:
        for ref in refs:
            if ref in present or ref in writes or ref == "clock.tick":
                continue
            if ref not in contested and _is_structure(built, ref):
                continue
            needed.setdefault(ref, set()).add(who)

    def need_conditions(predicates: Iterable[StatePredicate], who: str) -> None:
        for p in predicates:
            if p.op not in ("exists", "missing"):
                need(_pred_reads(p), who)

    for a in actions:
        need_conditions(a.preconditions, f"action:{a.id}")
        need((norm_ref(str(e.value)) for e in a.effects if e.op.endswith("_ref")), f"action:{a.id}")
    for b in bindings:
        need((r for r, op in b["reads"] if op not in ("exists", "missing")), f"rule:{b['rule']}@{b['relation']}")
    for c in built.constraints:
        if c.severity == "hard":
            need_conditions(c.conditions, f"constraint:{c.id}")
    for g in goals:
        need_conditions(g.conditions, f"goal:{g.id}")
    out = []
    for r in sorted(needed):
        row: dict[str, Any] = {"ref": r, "neededBy": sorted(needed[r])}
        if r in contested:
            row["contested"] = contested[r]["claims"]
        out.append(row)
    return out


def _goal_dependencies(built: Built, goal: Goal, actions: list[Action],
                       bindings: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    """Walk back from the goal and hard constraints through actions and bound rules."""
    producers: dict[str, list[tuple[list[str], str | None]]] = {}
    for a in actions:
        writer = (_action_reads(a), a.id)
        for ref in {_write_location(e.ref) for e in a.effects}:
            producers.setdefault(ref, []).append(writer)
    for b in bindings:
        writer = ([r for r, _ in b["reads"]], None)
        for ref in set(b["writes"]):
            producers.setdefault(ref, []).append(writer)

    refs: set[str] = set()
    relevant_actions: set[str] = set()
    conditions = goal.conditions + [p for c in built.constraints if c.severity == "hard" for p in c.conditions]
    pending = [r for p in conditions for r in _pred_reads(p)]
    while pending:
        ref = pending.pop()
        if ref in refs:
            continue
        refs.add(ref)
        for reads, action in producers.get(ref, ()):
            pending.extend(reads)
            if action is not None:
                relevant_actions.add(action)
    return refs, relevant_actions


_SearchPath = Sequence[str | None | dict[str, str]]


@dataclass
class _FailureSample:
    path: _SearchPath
    count: int = 1


class _PreconditionBlockers:
    """Collect actual enumeration results, keeping one example per false/unknown outcome."""

    def __init__(self, actions: list[Action], relevant: set[str]):
        self.actions = {a.id: a for a in actions if a.id in relevant and a.preconditions}
        self.evaluations: Counter[str] = Counter()
        self.failures: dict[str, dict[str, dict[str, _FailureSample]]] = {}

    def observe(self, path: _SearchPath, blocked: list[dict[str, Any]]) -> None:
        if not self.actions:
            return
        still_blocked = set()
        for row in blocked:
            aid = row["actionId"]
            if aid not in self.actions:
                continue
            still_blocked.add(aid)
            if row["reason"] == "already_used_non_repeatable":
                continue
            self.evaluations[aid] += 1
            failures = self.failures.setdefault(aid, {})
            for status, key in (("false", "failedPreconditions"), ("unknown", "unknownPreconditions")):
                for condition in set(row[key]):
                    by_status = failures.setdefault(condition, {})
                    if status in by_status:
                        by_status[status].count += 1
                    else:
                        by_status[status] = _FailureSample(path)
        for aid in self.actions.keys() - still_blocked:
            del self.actions[aid]  # the action was legal in at least one examined state
            self.failures.pop(aid, None)

    def describe(self, built: Built, bindings: list[dict[str, Any]], findings: dict[str, Any],
                 truncated: bool) -> dict[str, Any]:
        missing = {f["ref"] for f in findings.get("missingFacts", [])}
        writes = {(b["rule"], b["relation"]): b["writes"] for b in bindings}
        written = {_write_location(e.ref) for a in built.actions for e in a.effects}
        written.update(ref for refs in writes.values() for ref in refs)
        action_order = {a.id: i for i, a in enumerate(built.actions)}
        rows = []
        for aid, failures in self.failures.items():
            predicates = {p.describe(): p for p in self.actions[aid].preconditions}
            permanent = [p for p, counts in failures.items()
                         if sum(sample.count for sample in counts.values()) == self.evaluations[aid]]
            for desc in permanent or failures:
                predicate = predicates[desc]
                refs = set(_pred_reads(predicate))
                recorded = refs & built.support.keys()
                priority = (not (refs & missing), not (recorded - written), not recorded, action_order[aid], desc)
                rows.append((priority, aid, predicate, failures[desc]))
        rows.sort(key=lambda row: row[0])
        limit = 6
        details = []
        by_id = {a.id: a for a in built.actions}
        replayed: dict[tuple[tuple[str, ...], ...], tuple[WorldState, dict[str, str]]] = {}
        for _, aid, predicate, failed in rows[:limit]:
            outcomes = {status: failed[status].count for status in sorted(failed)}
            n_true = self.evaluations[aid] - sum(outcomes.values())
            if n_true:
                outcomes["true"] = n_true
            examples = []
            for status in sorted(failed):
                ticks = tuple(tuple(sorted(step.values())) if isinstance(step, dict) else (step,) if step else ()
                              for step in failed[status].path)
                if ticks not in replayed:
                    replayed[ticks] = _blocker_state(built, ticks, by_id, writes)
                state, writers = replayed[ticks]
                examples.append({"status": status, "afterTicks": len(ticks),
                                 "facts": _blocker_facts(built, predicate, state, writers)})
            details.append({"action": aid, "precondition": predicate.describe(), "outcomes": outcomes,
                            "examples": examples})
        out = {"searchTruncated": truncated, "conditions": details}
        if len(rows) > limit:
            out["omittedConditions"] = len(rows) - limit
        return out


def _blocker_state(built: Built, ticks: tuple[tuple[str, ...], ...], by_id: dict[str, Action],
                   rule_writes: dict[tuple[str, str], list[str]]) -> tuple[WorldState, dict[str, str]]:
    """Replay a sampled search path and track the last writer of each field."""
    writers: dict[str, str] = {}

    def record_rules(prop: dict[str, Any]) -> WorldState:
        for event in prop["events"]:
            rule, relation = event["ruleId"], event["relationId"]
            for ref in rule_writes[(rule, relation)]:
                writers[ref] = f"rule:{rule}@{relation}"
        return prop["finalState"]

    state = record_rules(settle_initial(built.state, built.rules))
    for tick in ticks:
        _checkpoint()
        actions = tuple(sorted((by_id[aid] for aid in tick), key=lambda a: (a.actor, a.id)))
        for action in actions:
            for effect in action.effects:
                writers[_write_location(effect.ref)] = f"action:{action.id}"
        state = record_rules(propagate(_apply_joint_actions(state, actions), built.rules))
    return state, writers


def _blocker_facts(built: Built, predicate: StatePredicate, state: WorldState,
                   writers: dict[str, str]) -> list[dict[str, Any]]:
    facts = []
    for ref in _pred_reads(predicate):
        present, value = _resolve_ref(state, ref)
        if ref in writers:
            fact = {"ref": ref, "value": value, "evidence": "derived", "producedBy": writers[ref]}
        elif present and ref not in built.support:
            fact = {"ref": ref, "value": value, "evidence": "model"}
        else:
            fact = {**_describe_support(built, ref, set()), "value": value}
            fact.pop("note", None)
        facts.append(fact)
        if not present or value is None:
            break  # a reference comparison doesn't read its right operand if the left is unknown
    return facts


# ---------------------------------------------------------------- questions
def resolve_goal(built: Built, goal: str | dict[str, Any] | Goal) -> Goal:
    if isinstance(goal, Goal):
        return goal
    if isinstance(goal, str):
        if goal not in built.goals:
            raise KeyError(f"no goal {goal!r}; known goals: {sorted(built.goals)}")
        return built.goals[goal]
    from .world import WorldError, _preds
    errors: list[str] = []
    preds = _preds(goal.get("when"), "goal.when", errors)
    if errors or not preds:
        raise WorldError(errors or ["goal.when needs at least one predicate"])
    return Goal(goal.get("id", "ad-hoc"), goal.get("label", "ad-hoc goal"), preds)


def _question_findings(built: Built, goal: Goal, actions: list[Action], bindings: list[dict[str, Any]],
                       goal_refs: set[str]) -> dict[str, Any]:
    goals = [goal, *(g for g in built.goals.values() if g.id != goal.id)]
    missing = _missing_inputs(built, goals, actions, bindings)
    relevant = {r for p in goal.conditions for r in _pred_reads(p)}
    relevant |= {r for a in actions for r in _action_reads(a)}
    relevant |= {r for c in built.constraints if c.severity == "hard" for p in c.conditions for r in _pred_reads(p)}
    relevant |= {r for b in _relevant_rules(built, relevant, bindings) for r, _ in b["reads"]}
    contested = [c for c in built.contested if c["ref"] in relevant]
    out = {}
    for key, in_scope in (("missingFacts", True), ("otherMissingFacts", False)):
        rows = [row for row in missing if (row["ref"] in goal_refs) == in_scope]
        if rows:
            out[key] = rows
    if contested:
        out["contested"] = contested
    return out


def _earliest_route(ticks: int, basis: str, facts: list[dict[str, Any]], rule_order: bool,
                    **witness: Any) -> dict[str, Any]:
    return {
        "ticks": ticks, **witness, "basis": basis,
        "reported": [f["ref"] for f in facts if f["evidence"] == "reported"],
        "assumed": [f["ref"] for f in facts if f["evidence"] == "assumed"],
        "dependsOnRuleOrder": rule_order,
    }


def _show_blockers(out: dict[str, Any]) -> bool:
    return out["answer"] != "yes" or out["dependsOnRuleOrder"]


def reachable(
    built: Built,
    goal: str | dict[str, Any] | Goal,
    *,
    max_depth: int = 6,
    max_states: int = 20_000,
    require_proven: bool = False,
    without_actors: tuple[str, ...] | list[str] = (),
    alternatives: int = 3,
) -> dict[str, Any]:
    """Can the goal be reached from the recorded state, how, and on what evidence?"""
    g = resolve_goal(built, goal)
    excluded = set(without_actors)
    acts = [a for a in built.actions if a.actor not in excluded]
    bindings = _rule_bindings(built)
    goal_refs, goal_actions = _goal_dependencies(built, g, acts, bindings)
    blockers = _PreconditionBlockers(acts, goal_actions)
    res = plan(built.state, g, acts, built.rules, built.constraints, max_depth=max_depth,
               max_states=max_states, require_proven_hard_constraints=require_proven,
               _find_earliest_proven=True, _observe_blocked=blockers.observe)
    status = res.get("reachabilityStatus", "proven" if res["reachable"] else "unreachable")
    # The plan shown decides the answer. Preferred: no rule-order conflict on its path (it works
    # whatever order the rules run in), then every hard fact recorded, then the cheapest.
    plans = sorted(res["plans"], key=lambda p: (bool(p.get("writeConflicts")), bool(p.get("pendingHardPredicates")),
                                                p["totalCost"], len(p["actionPath"]),
                                                _path_sort_key(p["actionPath"])))
    supports: dict[tuple[str | None, ...], dict[str, Any]] = {}

    def support(witness: dict[str, Any]) -> dict[str, Any]:
        path = tuple(witness["actionPath"])
        if path not in supports:
            supports[path] = path_support(built, path, g, built.constraints)
        return supports[path]

    # Core plans are sorted by length, cost and path. Prefer a proof among equal-length witnesses.
    proven = next((p for p in res["plans"] if p["hardConstraintsProvenOk"]), None)
    fastest = min(res["plans"][:1] + res["pendingPlans"][:1],
                  key=lambda p: (len(p["actionPath"]), p["totalCost"], _path_sort_key(p["actionPath"])), default=None)
    if proven is not None and (fastest is None or len(proven["actionPath"]) == len(fastest["actionPath"])):
        fastest = proven

    def earliest(witness: dict[str, Any] | None) -> dict[str, Any] | None:
        if witness is None:
            return None
        evidence = support(witness)
        path = witness["actionPath"]
        if plans and path == plans[0]["actionPath"]:
            route: dict[str, Any] = {"planField": "plan"}
        else:
            route = {"actionsByTick": [[a] if a is not None else [] for a in path]}
            if witness["pendingHardPredicates"]:
                route["pendingHardFacts"] = witness["pendingHardPredicates"]
        return _earliest_route(len(path), evidence["basis"], evidence["facts"],
                               bool(witness["writeConflicts"]), **route)

    out: dict[str, Any] = {
        "goal": {"id": g.id, "label": g.label, "when": [p.describe() for p in g.conditions]},
        "answer": ANSWER.get(status, status),
        "dependsOnRuleOrder": res["dependsOnRuleOrder"],
        "search": {"maxDepth": max_depth, "statesExpanded": res.get("statesExpanded", 0),
                   "truncated": bool(res.get("truncated")), "withoutActors": sorted(excluded)},
        "earliest": {"reachable": earliest(fastest), "proven": earliest(proven)},
    }
    if res.get("writeConflictSteps"):
        out["search"]["writeConflictSteps"] = res["writeConflictSteps"]
    if plans:
        best = plans[0]
        out["answer"] = "yes_if_facts" if best.get("pendingHardPredicates") else "yes"
        out["dependsOnRuleOrder"] = bool(best.get("writeConflicts"))
        later = [{**c, "ref": norm_ref(c["ref"])} for c in best.get("writeConflicts", []) if c["step"] > 0]
        if later:
            out["planWriteConflicts"] = later
            out.setdefault("notes", []).append(_PLAN_CONFLICT_NOTE)
        by_id = {a.id: a for a in acts}
        out["plan"] = {
            "steps": [{"action": aid, "label": by_id[aid].label, "actor": by_id[aid].actor} for aid in best["actionPath"]],
            "cost": best["totalCost"],
            "pendingHardFacts": best.get("pendingHardPredicates", []),
        }
        out["otherPlans"] = [[s for s in p["actionPath"]] for p in plans[1:1 + alternatives]]
        sup = support(best)
        out["basis"] = sup["basis"]
        out["dependsOn"] = sup["facts"]
        if "derived" in sup:
            out["derived"] = sup["derived"]
    else:
        out["gaps"] = {"codes": res.get("failureReasonCodes", []),
                       "reasons": res.get("uncomputableOrBlockedReasons", [])}
        if res.get("pendingPlans"):
            out["gaps"]["unprovenPlans"] = [p["actionPath"] for p in res["pendingPlans"][:alternatives]]
        start = check(_now(built), built.constraints)
        broken = [c for c in built.constraints if c.severity == "hard" and c.scope == "path"
                  and c.id in {v["constraintId"] for v in start["violated"]}]
        if broken:
            if status == "unreachable":
                out["answer"] = "no"
            cf = _constraint_facts(built, broken)
            out["basis"] = cf["basis"]
            out["dependsOn"] = cf["facts"]
            if "derived" in cf:
                out["derived"] = cf["derived"]
            out["gaps"]["startViolates"] = [c.id for c in broken]
    findings = _question_findings(built, g, acts, bindings, goal_refs)
    out.update(findings)
    if _show_blockers(out):
        out["preconditionBlockers"] = blockers.describe(built, bindings, findings, out["search"]["truncated"])
    if out["answer"] == "not_within_depth":
        out.setdefault("notes", []).append(f"no plan within max_depth={max_depth}; deeper plans were not searched")
    if not plans and res.get("writeConflictSteps"):
        out.setdefault("notes", []).append(_SEARCH_CONFLICT_NOTE)
    start = _start_findings(res.get("initialOverwrites"), res.get("initialWriteConflicts"))
    out.update(start)
    for key in start:
        out.setdefault("notes", []).append(_START_NOTES[key])
    if built.warnings:
        out.setdefault("notes", []).extend(built.warnings)
    return out


def _describe_concurrent_plan(built: Built, goal: Goal, witness: dict[str, Any],
                              actions: dict[str, Action]) -> tuple[dict[str, Any], dict[str, Any]]:
    path = witness["jointPath"]
    steps = [{"tick": tick, "actions": [{"actor": actor, "action": aid, "label": actions[aid].label}
                                         for actor, aid in sorted(joint.items())]}
             for tick, joint in enumerate(path, 1)]
    route = {"steps": steps, "cost": witness["totalCost"], "pendingHardFacts": witness["pendingHardPredicates"]}
    sup = _path_support_by_tick(built, [joint.values() for joint in path], goal, built.constraints)
    conflicts = witness["writeConflicts"]
    evidence = {"basis": sup["basis"], "dependsOn": sup["facts"], "dependsOnRuleOrder": bool(conflicts)}
    if "derived" in sup:
        evidence["derived"] = sup["derived"]
    later = [{**c, "ref": norm_ref(c["ref"])} for c in conflicts if c["step"] > 0]
    if later:
        evidence["planWriteConflicts"] = later
    return route, evidence


def reachable_concurrent(
    built: Built,
    goal: str | dict[str, Any] | Goal,
    *,
    max_ticks: int = 6,
    max_states: int = 20_000,
    max_joint_steps: int = 4096,
    without_actors: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """Ask for the earliest goal witness and the earliest proven joint plan."""
    g = resolve_goal(built, goal)
    excluded = set(without_actors)
    acts = [a for a in built.actions if a.actor not in excluded]
    bindings = _rule_bindings(built)
    goal_refs, goal_actions = _goal_dependencies(built, g, acts, bindings)
    blockers = _PreconditionBlockers(acts, goal_actions)
    res = plan_concurrent(built.state, g, acts, built.rules, built.constraints, max_ticks=max_ticks,
                          max_states=max_states, max_joint_steps=max_joint_steps, _observe_blocked=blockers.observe)
    status = res["reachabilityStatus"]
    out: dict[str, Any] = {
        "goal": {"id": g.id, "label": g.label, "when": [p.describe() for p in g.conditions]},
        "answer": ANSWER.get(status, status),
        "reachabilityStatus": status,
        "minTicks": res["minTicks"],
        "minProvenTicks": res["minProvenTicks"],
        "provenReachable": res["provenReachable"],
        "dependsOnRuleOrder": res["dependsOnRuleOrder"],
        "search": {"maxTicks": max_ticks, "maxStates": max_states, "maxJointSteps": max_joint_steps,
                   "statesExpanded": res["statesExpanded"], "truncated": res["truncated"],
                   "stateBudgetTruncated": res["stateBudgetTruncated"],
                   "jointStepEnumerationTruncated": res["jointStepEnumerationTruncated"],
                   "withoutActors": sorted(excluded)},
        "earliest": {"reachable": None, "proven": None},
    }
    notes = []
    if res["writeConflictSteps"]:
        out["search"]["writeConflictSteps"] = res["writeConflictSteps"]
    if res["plans"]:
        fastest = next((p for p in res["plans"] if len(p["jointPath"]) == res["minTicks"] and not p["writeConflicts"]),
                       res["plans"][0])
        best = res["provenPlans"][0] if res["provenReachable"] else fastest
        by_id = {a.id: a for a in acts}
        out["plan"], evidence = _describe_concurrent_plan(built, g, best, by_id)
        out.update(evidence)
        out["answer"] = "yes_if_facts" if out["plan"]["pendingHardFacts"] else "yes"
        if "planWriteConflicts" in out:
            notes.append(_PLAN_CONFLICT_NOTE)
        fastest_evidence = evidence
        fastest_field = "plan"
        if res["provenReachable"] and res["minTicks"] < res["minProvenTicks"]:
            route, fastest_evidence = _describe_concurrent_plan(built, g, fastest, by_id)
            out["fasterUnprovenPlan"] = {**route, **fastest_evidence}
            fastest_field = "fasterUnprovenPlan"
        else:
            fastest = best

        def earliest(witness: dict[str, Any], support: dict[str, Any], field: str) -> dict[str, Any]:
            return _earliest_route(len(witness["jointPath"]), support["basis"], support["dependsOn"],
                                   support["dependsOnRuleOrder"], planField=field)

        out["earliest"]["reachable"] = earliest(fastest, fastest_evidence, fastest_field)
        if res["provenReachable"]:
            out["earliest"]["proven"] = earliest(best, evidence, "plan")
    else:
        out["gaps"] = {"codes": res["failureReasonCodes"]}
        if "hard_constraint_conflict" in res["failureReasonCodes"]:
            start = check(_now(built), built.constraints)
            violated = {v["constraintId"] for v in start["violated"]}
            broken = [c for c in built.constraints if c.severity == "hard" and c.scope == "path" and c.id in violated]
            if broken:
                if status == "unreachable":
                    out["answer"] = "no"
                cf = _constraint_facts(built, broken)
                out.update(basis=cf["basis"], dependsOn=cf["facts"])
                if "derived" in cf:
                    out["derived"] = cf["derived"]
                out["gaps"]["startViolates"] = [c.id for c in broken]
        if out["answer"] == "not_within_depth":
            notes.append(f"no plan within max_ticks={max_ticks}; later ticks were not searched")
        if res["writeConflictSteps"]:
            notes.append(_SEARCH_CONFLICT_NOTE)
    if res["truncated"]:
        notes.append("the search budget was exhausted, so tick counts describe only the routes found")
    findings = _question_findings(built, g, acts, bindings, goal_refs)
    out.update(findings)
    if _show_blockers(out):
        out["preconditionBlockers"] = blockers.describe(built, bindings, findings, res["truncated"])
    start = _start_findings(res["initialOverwrites"], res["initialWriteConflicts"])
    out.update(start)
    notes.extend(_START_NOTES[key] for key in start)
    notes.extend(built.warnings)
    if notes:
        out["notes"] = notes
    return out


def without_actor(built: Built, goal: str | dict[str, Any] | Goal, actor: str, **kw: Any) -> dict[str, Any]:
    """Does the goal still come about if `actor` does nothing? (Remove its actions and re-plan.)"""
    with_all = reachable(built, goal, **kw)
    without = reachable(built, goal, without_actors=[actor], **kw)
    return {
        "goal": with_all["goal"],
        "actor": actor,
        "withActor": {k: with_all.get(k) for k in ("answer", "basis", "plan", "dependsOnRuleOrder",
                                                   "planWriteConflicts")}
        | {k: with_all[k] for k in ("preconditionBlockers",) if k in with_all},
        "withoutActor": {k: without.get(k) for k in ("answer", "basis", "plan", "gaps", "dependsOnRuleOrder",
                                                     "planWriteConflicts")}
        | {k: without[k] for k in ("preconditionBlockers",) if k in without},
        "independentOfActor": without["answer"] == "yes",
        "dependsOnRuleOrder": bool(with_all["dependsOnRuleOrder"] or without["dependsOnRuleOrder"]),
        **_start_findings(with_all.get("startOverwrites"), with_all.get("startWriteConflicts")),
    }


def _now(built: Built):
    """Step 0: the recorded state with the standing (settle) rules applied, as every planner
    and simulator sees it before the first step."""
    return settle_initial(built.state, built.rules)["finalState"]


def _constraint_facts(built: Built, constraints: list[Constraint]) -> dict[str, Any]:
    """Facts that the given constraints rest on, including facts read by rules that feed them."""
    order: list[str] = []
    absent_ops: dict[str, set[str]] = {}
    reads: set[str] = set()
    for c in constraints:
        for p in c.conditions:
            for r in _pred_reads(p):
                reads.add(r)
                if r not in order:
                    order.append(r)
                if p.op in ("exists", "missing"):
                    absent_ops.setdefault(r, set()).add(p.op)
    rules = _relevant_rules(built, reads)
    needed = reads | {r for b in rules for r, _ in b["reads"]}
    writes_of = {(b["rule"], b["relation"]): b["writes"] for b in _rule_bindings(built)}
    recorded = _recorded(built)
    prop = settle_initial(built.state, built.rules)   # constraints are judged on step 0
    settling = {r.id for r in built.rules if r.settle}
    produced = _rule_writes(prop, writes_of, {(b["rule"], b["relation"]) for b in rules})
    seen = _rule_reads_seen([b for b in rules if b["rule"] in settling], prop, built.state, writes_of, recorded)
    for r, op, _ in seen:                             # one run: an empty field stays empty
        if r not in order:
            order.append(r)
        absent_ops.setdefault(r, set()).add(op)
    seen_refs = {r for r, _, _ in seen}
    facts = [_describe_support(built, r, absent_ops.get(r, set())) for r in order
             if r != "clock.tick" and not _is_structure(built, r)
             and not (r in produced and r not in recorded and r not in seen_refs)]
    facts.sort(key=lambda f: (_WEAKNESS.get(f["evidence"], 0), f["ref"]))
    out: dict[str, Any] = {"facts": facts, "basis": basis_of(facts)}
    derived = [{"ref": r, "producedBy": produced[r]} for r in sorted(produced) if r in needed]
    if derived:
        out["derived"] = derived
    return out


def check_now(built: Built) -> dict[str, Any]:
    """Which constraints hold now (the recorded state with the rules marked settle applied),
    which fail, and which cannot be judged, each with the facts it rests on."""
    settled = settle_initial(built.state, built.rules)
    chk = check(settled["finalState"], built.constraints)
    rows = []
    for status, items in (("violated", chk["violated"]), ("unknown", chk["unknown"]), ("satisfied", chk["satisfied"])):
        for item in items:
            c = next(x for x in built.constraints if x.id == item["constraintId"])
            cf = _constraint_facts(built, [c])
            row = {"constraint": c.id, "label": c.label, "severity": c.severity, "scope": c.scope,
                   "status": status, "facts": cf["facts"], "basis": cf["basis"]}
            if "derived" in cf:
                row["derived"] = cf["derived"]
            rows.append(row)
    out = {"constraints": rows, "contested": built.contested, "warnings": built.warnings,
           "dependsOnRuleOrder": bool(settled["writeConflicts"])}
    out.update(_start_findings(settled["overwrittenRecordedValues"], settled["writeConflicts"]))
    return out


def what_if(entries: list[dict[str, Any]], changes: list[dict[str, Any]],
            goals: list[str | dict[str, Any]], **kw: Any) -> dict[str, Any]:
    """Re-answer goals with some fields set to hypothetical values. Nothing is recorded."""
    before_w, after_w = build(entries), build(entries, overrides=changes)
    rows = []
    for g in goals:
        b, a = reachable(before_w, g, **kw), reachable(after_w, g, **kw)
        rows.append({
            "goal": b["goal"],
            "before": {k: b.get(k) for k in ("answer", "basis", "dependsOnRuleOrder", "planWriteConflicts")}
            | {k: b[k] for k in ("preconditionBlockers",) if k in b}
            | {"cost": (b.get("plan") or {}).get("cost")},
            "after": {k: a.get(k) for k in ("answer", "basis", "dependsOnRuleOrder", "planWriteConflicts")}
            | {k: a[k] for k in ("preconditionBlockers",) if k in a}
            | {"cost": (a.get("plan") or {}).get("cost"), "plan": a.get("plan")},
            "dependsOnRuleOrder": bool(b["dependsOnRuleOrder"] or a["dependsOnRuleOrder"]),
            "changed": (b["answer"], (b.get("plan") or {}).get("cost")) != (a["answer"], (a.get("plan") or {}).get("cost")),
        })
    cb, ca = check_now(before_w), check_now(after_w)
    flips = []
    for rb in cb["constraints"]:
        ra = next(r for r in ca["constraints"] if r["constraint"] == rb["constraint"])
        if rb["status"] != ra["status"]:
            flips.append({"constraint": rb["constraint"], "before": rb["status"], "after": ra["status"]})
    out = {"changes": changes, "goals": rows, "constraintChanges": flips,
           "dependsOnRuleOrder": any(r["dependsOnRuleOrder"] for r in rows)
           or bool(cb["dependsOnRuleOrder"] or ca["dependsOnRuleOrder"])}
    # Settling rules may also replace a hypothetical value or conflict over it: shown for both worlds.
    for key in ("startOverwrites", "startWriteConflicts"):
        if cb.get(key) or ca.get(key):
            out[key] = {"before": cb.get(key, []), "after": ca.get(key, [])}
    return out


def simulate_summary(
    built: Built,
    *,
    horizon: int = 3,
    concurrent: bool = False,
    without_actors: tuple[str, ...] | list[str] = (),
    max_branches: int = 2048,
    goals: list[str | dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run every legal course of events for `horizon` steps and count how goals turn out."""
    acts = [a for a in built.actions if a.actor not in set(without_actors)]
    start = built.state               # the simulators settle step 0 themselves, as the planner does
    if concurrent:
        sim = simulate_concurrent(start, acts, built.rules, built.constraints,
                                  horizon=horizon, max_branches=max_branches)
        path_of = lambda b: b["jointPath"]  # noqa: E731
    else:
        sim = simulate(start, acts, built.rules, built.constraints, horizon=horizon,
                       max_branches=max_branches, memoize_states=True)
        path_of = lambda b: b["actionPath"]  # noqa: E731
    gs = [resolve_goal(built, g) for g in (goals if goals is not None else list(built.goals))]
    per_goal = []
    for g in gs:
        counts = {"true": 0, "false": 0, "unknown": 0}
        example = None
        for b in sim["branches"]:
            _checkpoint()
            vals = [p.evaluate(b["finalState"]) for p in g.conditions]
            v = "true" if all(x == "true" for x in vals) else ("false" if "false" in vals else "unknown")
            counts[v] += 1
            if v == "true" and example is None:
                example = path_of(b)
        per_goal.append({"goal": g.id, "label": g.label, "branches": counts, "examplePath": example})
    # Every returned branch includes step 0. The flag also covers branches later merged or dropped.
    conflicted = (sim["branchCount"] if sim["initialWriteConflicts"] else
                  sum(1 for b in sim["branches"] if any(st.get("writeConflicts") for st in b["steps"])))
    return {
        "horizon": horizon,
        "concurrent": concurrent,
        "dependsOnRuleOrder": bool(sim["propagationWriteConflictCount"]),
        "branchesWithWriteConflicts": conflicted,
        "withoutActors": sorted(set(without_actors)),
        "branchCount": sim["branchCount"],
        "truncatedBranches": sim.get("truncatedBranches", 0),
        "complete": sim.get("truncatedBranches", 0) == 0,
        "pathInvariantViolations": sum(1 for b in sim["branches"] if not b.get("pathInvariantsOk", True)),
        "goals": per_goal,
        **_start_findings(sim.get("initialOverwrites"), sim.get("initialWriteConflicts")),
    }
