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
    "undetermined"        the search budget ran out first; nothing is known either way
"""
from __future__ import annotations

from typing import Any

from .concurrent import simulate_concurrent
from .core import (
    Action,
    Constraint,
    Goal,
    StatePredicate,
    _apply_step,
    _bind_effect,
    _bind_predicate,
    _diff_states,
    check,
    plan,
    propagate,
    simulate,
)
from .world import Built, build, norm_ref

ANSWER = {"proven": "yes", "pending_facts": "yes_if_facts", "unreachable": "not_within_depth",
          "undetermined_truncated": "undetermined"}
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
            refs.append(norm_ref(e.ref))          # the new value depends on the old one
        if e.op in ("set_ref", "add_ref", "max_ref"):
            refs.append(norm_ref(str(e.value)))
    return refs


def _written_anywhere(built: Built) -> tuple[set[str], set[str]]:
    """Refs some action writes, and entity attrs some propagation rule writes (any entity)."""
    refs = {norm_ref(e.ref) for a in built.actions for e in a.effects}
    rule_attrs = set()
    for r in built.rules:
        for e in r.effects:
            parts = e.ref.split(".", 2)
            if parts[0] == "entity" and len(parts) == 3:
                rule_attrs.add(parts[2])
            else:
                refs.add(norm_ref(e.ref))
    return refs, rule_attrs


def _describe_support(built: Built, ref: str, absent_ops: set[str]) -> dict[str, Any]:
    s = built.support.get(ref)
    if s is not None:
        out = {"ref": ref, "value": s["value"], "evidence": s["evidence"]}
        if s["claims"]:
            out["sources"] = [{"claim": c["id"], "evidence": c["evidence"], "source": c["source"]} for c in s["claims"]]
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
                writes.append(norm_ref(be.ref))
                if be.op in ("add", "add_ref", "max_ref"):
                    reads.append((norm_ref(be.ref), None))
                if be.op in ("set_ref", "add_ref", "max_ref"):
                    reads.append((norm_ref(str(be.value)), None))
            out.append({"rule": rule.id, "relation": rel.id, "reads": reads, "writes": writes})
    return out


def _relevant_rules(built: Built, read_refs: set[str]) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Rule bindings that can write anything in `read_refs`, closed under chaining.

    A binding counts whether or not it fired: a rule that did not fire may have been held
    back by a fact, and that fact matters just as much. Returns the bindings and, for each
    ref they write that is read, the rules that can produce it.
    """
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
    producers: dict[str, list[str]] = {}
    for b in chosen:
        for w in b["writes"]:
            if w in wanted:
                producers.setdefault(w, [])
                label = f"{b['rule']}@{b['relation']}"
                if label not in producers[w]:
                    producers[w].append(label)
    return chosen, producers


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


def path_support(built: Built, path: list[str], goal: Goal, constraints: list[Constraint]) -> dict[str, Any]:
    """Facts from the starting state that a path's outcome depends on, weakest first.

    This includes facts read by propagation rules that can affect anything the path, the goal
    or a hard constraint reads (whether or not the rule fired), so the basis is never stronger
    than the weakest of them. Values produced by rules are listed under `derived`.
    """
    by_id = {a.id: a for a in built.actions}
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
    for aid in path:
        all_reads.update(_action_reads(by_id[aid]))
    for p in goal.conditions:
        all_reads.update(_pred_reads(p))
    rules, producers = _relevant_rules(built, all_reads)

    def note_rule_reads() -> None:
        # Rules run after every step. A field they test that nobody recorded counts as "does
        # not hold" for them, which is an unstated assumption, so it is kept and flagged.
        for b in rules:
            for r, op in b["reads"]:
                if r not in producers:
                    note(r, op if op in ("exists", "missing") else "rule")

    for c in hard:
        if c.scope == "path":
            for p in c.conditions:
                for r in _pred_reads(p):
                    note(r, p.op)
    if not path:
        note_rule_reads()                 # the goal may already hold through the rules
    state = built.state.clone()
    for aid in path:
        a = by_id[aid]
        for p in a.preconditions:
            for r in _pred_reads(p):
                note(r, p.op)
        for r in _action_reads(a):
            note(r)
        for e in a.effects:
            written.add(norm_ref(e.ref))
        note_rule_reads()                 # rules see the state after this step's action
        step = _apply_step(state, a, built.rules, constraints)
        for d in _diff_states(state, step["state"]):
            written.add(norm_ref(d["ref"]))
        state = step["state"]
    for p in goal.conditions:
        for r in _pred_reads(p):
            note(r, p.op)
    for c in hard:
        if c.scope == "final":
            for p in c.conditions:
                for r in _pred_reads(p):
                    note(r, p.op)
    facts = _finish_facts(built, order, absent_ops)
    out: dict[str, Any] = {"facts": facts, "basis": basis_of(facts)}
    derived = [{"ref": r, "producedBy": producers[r]} for r in sorted(producers) if r in all_reads or r in written]
    if derived:
        out["derived"] = derived
    return out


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
    """Fields that actions, goals or hard constraints test, that nobody has recorded and
    nothing in the world can produce. These are the questions to go and answer."""
    present = set(built.support)
    contested = {c["ref"]: c for c in built.contested}
    writes, rule_attrs = _written_anywhere(built)
    needed: dict[str, list[str]] = {}

    def need(p: StatePredicate, who: str) -> None:
        if p.op in ("exists", "missing"):
            return
        for r in _pred_reads(p):
            if r in present or r == "clock.tick" or r in writes:
                continue
            if r.startswith("entity.") and r.split(".", 2)[-1] in rule_attrs:
                continue
            needed.setdefault(r, [])
            if who not in needed[r]:
                needed[r].append(who)

    for a in built.actions:
        for p in a.preconditions:
            need(p, f"action:{a.id}")
    for c in built.constraints:
        if c.severity == "hard":
            for p in c.conditions:
                need(p, f"constraint:{c.id}")
    for g in ([goal] if goal else list(built.goals.values())):
        for p in g.conditions:
            need(p, f"goal:{g.id}")
    out = []
    for r in sorted(needed):
        row: dict[str, Any] = {"ref": r, "neededBy": sorted(needed[r])}
        if r in contested:
            row["contested"] = contested[r]["claims"]
        out.append(row)
    return out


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
    acts = [a for a in built.actions if a.actor not in set(without_actors)]
    res = plan(built.state, g, acts, built.rules, built.constraints, max_depth=max_depth,
               max_states=max_states, require_proven_hard_constraints=require_proven)
    status = res.get("reachabilityStatus", "proven" if res["reachable"] else "unreachable")
    plans = sorted(res["plans"], key=lambda p: (p["totalCost"], len(p["actionPath"]), p["actionPath"]))
    out: dict[str, Any] = {
        "goal": {"id": g.id, "label": g.label, "when": [p.describe() for p in g.conditions]},
        "answer": ANSWER.get(status, status),
        "search": {"maxDepth": max_depth, "statesExpanded": res.get("statesExpanded", 0),
                   "truncated": bool(res.get("truncated")), "withoutActors": sorted(set(without_actors))},
    }
    if plans:
        best = plans[0]
        by_id = {a.id: a for a in acts}
        out["plan"] = {
            "steps": [{"action": aid, "label": by_id[aid].label, "actor": by_id[aid].actor} for aid in best["actionPath"]],
            "cost": best["totalCost"],
            "pendingHardFacts": best.get("pendingHardPredicates", []),
        }
        out["otherPlans"] = [[s for s in p["actionPath"]] for p in plans[1:1 + alternatives]]
        sup = path_support(built, best["actionPath"], g, built.constraints)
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
            # The start state itself breaks an invariant: no depth would help.
            out["answer"] = "no"
            cf = _constraint_facts(built, broken)
            out["basis"] = cf["basis"]
            out["dependsOn"] = cf["facts"]
            if "derived" in cf:
                out["derived"] = cf["derived"]
            out["gaps"]["startViolates"] = [c.id for c in broken]
    mf = missing_facts(Built(built.state, acts, built.rules, built.constraints, built.goals,
                             built.support, built.contested), g)
    if mf:
        out["missingFacts"] = mf
    relevant = {r for p in g.conditions for r in _pred_reads(p)}
    relevant |= {r for a in acts for r in _action_reads(a)}
    relevant |= {r for c in built.constraints if c.severity == "hard" for p in c.conditions for r in _pred_reads(p)}
    contested = [c for c in built.contested if c["ref"] in relevant]
    if contested:
        out["contested"] = contested
    if out["answer"] == "not_within_depth":
        out.setdefault("notes", []).append(f"no plan within max_depth={max_depth}; deeper plans were not searched")
    if built.warnings:
        out.setdefault("notes", []).extend(built.warnings)
    return out


def without_actor(built: Built, goal: str | dict[str, Any] | Goal, actor: str, **kw: Any) -> dict[str, Any]:
    """Does the goal still come about if `actor` does nothing? (Remove its actions and re-plan.)"""
    with_all = reachable(built, goal, **kw)
    without = reachable(built, goal, without_actors=[actor], **kw)
    return {
        "goal": with_all["goal"],
        "actor": actor,
        "withActor": {k: with_all.get(k) for k in ("answer", "basis", "plan")},
        "withoutActor": {k: without.get(k) for k in ("answer", "basis", "plan", "gaps")},
        "independentOfActor": without["answer"] == "yes",
    }


def _now(built: Built):
    """The recorded state with propagation rules applied, as the planner sees it at the start."""
    return propagate(built.state, built.rules)["finalState"] if built.rules else built.state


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
    rules, producers = _relevant_rules(built, reads)
    derived_refs = set(producers)
    for b in rules:
        for r, op in b["reads"]:
            if r in derived_refs:
                continue
            if r not in order:
                order.append(r)
            absent_ops.setdefault(r, set()).add(op if op in ("exists", "missing") else "rule")
    facts = [_describe_support(built, r, absent_ops.get(r, set())) for r in order
             if r != "clock.tick" and not _is_structure(built, r)
             and not (r in derived_refs and r not in built.support)]
    facts.sort(key=lambda f: (_WEAKNESS.get(f["evidence"], 0), f["ref"]))
    out: dict[str, Any] = {"facts": facts, "basis": basis_of(facts)}
    if producers:
        out["derived"] = [{"ref": r, "producedBy": producers[r]} for r in sorted(producers)]
    return out


def check_now(built: Built) -> dict[str, Any]:
    """Which constraints hold in the recorded state (after propagation rules), which fail, and
    which cannot be judged, each with the facts it rests on."""
    chk = check(_now(built), built.constraints)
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
    return {"constraints": rows, "contested": built.contested, "warnings": built.warnings}


def what_if(entries: list[dict[str, Any]], changes: list[dict[str, Any]],
            goals: list[str | dict[str, Any]], **kw: Any) -> dict[str, Any]:
    """Re-answer goals with some fields set to hypothetical values. Nothing is recorded."""
    before_w, after_w = build(entries), build(entries, overrides=changes)
    rows = []
    for g in goals:
        b, a = reachable(before_w, g, **kw), reachable(after_w, g, **kw)
        rows.append({
            "goal": b["goal"],
            "before": {k: b.get(k) for k in ("answer", "basis")} | {"cost": (b.get("plan") or {}).get("cost")},
            "after": {k: a.get(k) for k in ("answer", "basis")} | {"cost": (a.get("plan") or {}).get("cost"),
                                                                 "plan": a.get("plan")},
            "changed": (b["answer"], (b.get("plan") or {}).get("cost")) != (a["answer"], (a.get("plan") or {}).get("cost")),
        })
    cb, ca = check_now(before_w), check_now(after_w)
    flips = []
    for rb in cb["constraints"]:
        ra = next(r for r in ca["constraints"] if r["constraint"] == rb["constraint"])
        if rb["status"] != ra["status"]:
            flips.append({"constraint": rb["constraint"], "before": rb["status"], "after": ra["status"]})
    return {"changes": changes, "goals": rows, "constraintChanges": flips}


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
    if concurrent:
        sim = simulate_concurrent(built.state, acts, built.rules, built.constraints,
                                  horizon=horizon, max_branches=max_branches)
        path_of = lambda b: b["jointPath"]  # noqa: E731
    else:
        sim = simulate(built.state, acts, built.rules, built.constraints, horizon=horizon,
                       max_branches=max_branches, memoize_states=True)
        path_of = lambda b: b["actionPath"]  # noqa: E731
    gs = [resolve_goal(built, g) for g in (goals if goals is not None else list(built.goals))]
    per_goal = []
    for g in gs:
        counts = {"true": 0, "false": 0, "unknown": 0}
        example = None
        for b in sim["branches"]:
            vals = [p.evaluate(b["finalState"]) for p in g.conditions]
            v = "true" if all(x == "true" for x in vals) else ("false" if "false" in vals else "unknown")
            counts[v] += 1
            if v == "true" and example is None:
                example = path_of(b)
        per_goal.append({"goal": g.id, "label": g.label, "branches": counts, "examplePath": example})
    return {
        "horizon": horizon,
        "concurrent": concurrent,
        "withoutActors": sorted(set(without_actors)),
        "branchCount": sim["branchCount"],
        "truncatedBranches": sim.get("truncatedBranches", 0),
        "complete": sim.get("truncatedBranches", 0) == 0,
        "pathInvariantViolations": sum(1 for b in sim["branches"] if not b.get("pathInvariantsOk", True)),
        "goals": per_goal,
    }
