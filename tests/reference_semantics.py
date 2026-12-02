"""A deliberately simple, slow reference for the semantics the engine claims.

Only atoms are borrowed from the engine: evaluating one predicate, applying one effect to a
state, binding placeholders, a state's signature. Everything composed is written again here,
exhaustively and without shortcuts, and is checked against the fast entry points on many small
worlds. The definitions:

Fields. `entity.<id>.<attr>` and `rel.<id>.<attr>` (with `active` and `weight`) are attributes;
`clock.<x>` read is the clock; anything else is a variable: `var.<name>` names the variable
<name> (one prefix removed: `var.rel.a.b` is the variable "rel.a.b"), a bare name names itself.
A write to `clock.<x>` writes the variable "clock.<x>". Two values are the same when they are the
same JSON value: `true` and `1` differ, `2` and `2.0` do not.

Hops. A hop fires every (relation, rule) binding not yet fired whose conditions hold at the
start of the hop, applied in (relation id, rule id) order. A field written in the hop is in
conflict when some other order of the hop's firings leaves it with a different value; all
orders are tried. A firing reads a field from outside only if it has not written that field in
an earlier effect of its own. In an order, a firing that raises when applied, or that reads from
outside a field left undefined earlier in that order, is skipped and leaves its fields undefined; a later firing that
sets such a field without reading it defines it again. An undefined field differs from every
value. (In the order actually used nothing may fail: the engine raises there, and so does this.)
Rules stop when a hop changes nothing, after at most `MAX_HOPS` hops.

Steps. Step 0 applies only the rules marked settle=True. Every step advances the clock by one,
applies one action (or none: an idle step), then all rules.

Reachability within `depth`: some sequence of legal steps (an action is legal when all its
preconditions are true; a non-repeatable action is used at most once; an idle step is allowed
"always", "when_stuck" (only when no action is legal) or "never") meets the goal after some
prefix, no hard constraint of scope "final" is false there, and no hard constraint of scope
"path" is false in any state on the way, step 0 included.

Concurrent reachability within `ticks`: in each tick every actor takes at most one legal action,
at least one acts, and no two chosen actions interfere: one writes a field the other reads (a
precondition's field, a *_ref predicate's or effect's source), or both write a field with write
sequences that are not the same JSON values. Two add-only sequences may share a numeric
field when the operands and starting value have at most four decimal places and the sum of
their absolute magnitudes is below 100 million. An unset field starts at zero. A relation's
`active` converts each addition back to a boolean and does not qualify. Chosen actions apply
in (actor, id) order, then all rules.

Concurrent search records two earliest ticks. A structural witness meets the goal and has no
false hard constraint in its required scope, unless the search admits violations. A proven
witness also has no unknown hard constraint in its required scope and no rule-order conflict.
Path-constraint evidence and rule conflicts include tick 0 and every state through the witness.
Final constraints are evaluated only at the witness.

Verdict of one run (a hypothesis world and an action path), three-valued: "excluded" when a hard
path constraint is false in a state strictly before the first state whose values depend on rule
order (a conflict at step 0 or in the rules after any step), or, with no such state at all, when
a final hard constraint is false at the end; "pending" when there is such a state, or some hard
constraint cannot be evaluated; "proven" otherwise. A plan's verdict is the verdict of its run.

Probes. Each run of a surviving world is "matched" (no rule-order conflict, every observation
true at its end), "undecided" (a conflict on it, or an observation that cannot be evaluated) or
"excluded" (no conflict, some observation false). A world with no matched or undecided run is
eliminated. A world with an undecided run is kept by every probe outcome; any other surviving
world is kept by each outcome some matched run of it reads at its end.
"""
from __future__ import annotations

import itertools
from decimal import Decimal
from typing import Any

from abacist.core import Constraint, WorldState, _bind_effect, _bind_predicate

MAX_HOPS = 4
Field = tuple[str, ...]


# ------------------------------------------------------------------ fields and values
def location(ref: str, write: bool = False) -> Field:
    if ref.startswith("entity."):
        _, eid, attr = ref.split(".", 2)
        return ("entity", eid, attr)
    if ref.startswith("rel."):
        _, rid, attr = ref.split(".", 2)
        return ("rel", rid, attr)
    if ref.startswith("clock.") and not write:
        return ("clock", ref[len("clock."):])
    return ("var", ref[len("var."):] if ref.startswith("var.") else ref)


def read(state: WorldState, loc: Field) -> tuple[bool, Any]:
    kind = loc[0]
    if kind == "var":
        return loc[1] in state.vars, state.vars.get(loc[1])
    if kind == "entity":
        ent = state.entities.get(loc[1])
        return (ent is not None and loc[2] in ent.attrs), (ent.attrs.get(loc[2]) if ent else None)
    if kind == "rel":
        rel = state.relations.get(loc[1])
        if rel is None:
            return False, None
        if loc[2] == "active":
            return True, rel.active
        if loc[2] == "weight":
            return True, rel.weight
        return loc[2] in rel.attrs, rel.attrs.get(loc[2])
    if loc[1] == "tick":
        return True, state.clock.tick
    if loc[1] in state.clock.cycles:
        return True, state.clock.tick % state.clock.cycles[loc[1]]
    return False, None


def same(a: Any, b: Any) -> bool:
    """Same JSON value."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def same_field(x: tuple[bool, Any], y: tuple[bool, Any]) -> bool:
    return x[0] == y[0] and (not x[0] or same(x[1], y[1]))


def firing_fields(effects: list[Any]) -> tuple[set[Field], set[Field]]:
    """Fields written, and fields read from outside the firing."""
    writes: set[Field] = set()
    reads: set[Field] = set()
    for e in effects:
        target = location(e.ref, write=True)
        if e.op in ("add", "add_ref", "max_ref") and target not in writes:
            reads.add(target)
        if e.op in ("set_ref", "add_ref", "max_ref") and location(str(e.value)) not in writes:
            reads.add(location(str(e.value)))
        writes.add(target)
    return writes, reads


# ------------------------------------------------------------------ rules
def _run(pre: WorldState, firings: list[tuple[Any, list[Any], set[Field], set[Field]]],
         order: Any) -> tuple[WorldState, set[Field]]:
    st, undefined = pre.clone(), set()
    for i in order:
        _, effs, writes, reads = firings[i]
        if reads & undefined:
            undefined |= writes
            continue
        trial = st.clone()
        try:
            for e in effs:
                e.apply(trial)
        except Exception:  # noqa: BLE001 - this order cannot apply the firing
            undefined |= writes
            continue
        st, undefined = trial, undefined - writes
    return st, undefined


def propagate(state: WorldState, rules: list[Any], max_hops: int = MAX_HOPS) -> tuple[WorldState, list[set[Field]]]:
    """The state after the rules and, per hop, the fields in conflict."""
    cur = state.clone()
    fired: set[tuple[str, str]] = set()
    conflicts: list[set[Field]] = []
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
                    effs = [_bind_effect(e, rel.source, rel.target, rel.id) for e in rule.effects]
                    firings.append(((rule.id, rel.id), effs, *firing_fields(effs)))
        if not firings:
            break
        pre = cur.clone()
        actual, undefined = _run(pre, firings, range(len(firings)))
        if undefined:
            raise RuntimeError("a firing cannot be applied in the order used")
        written = set().union(*(f[2] for f in firings))
        hop_conflicts: set[Field] = set()
        for order in itertools.permutations(range(len(firings))):
            st, undefined = _run(pre, firings, order)
            for loc in written:
                if loc in undefined or not same_field(read(st, loc), read(actual, loc)):
                    hop_conflicts.add(loc)
        conflicts.append(hop_conflicts)
        fired |= {f[0] for f in firings}
        changed, st = False, pre.clone()
        for _, effs, _, _ in firings:
            before = st.canonical_signature()
            for e in effs:
                e.apply(st)
            changed = changed or st.canonical_signature() != before
        cur = actual
        if not changed:
            break
    return cur, conflicts


def settle(state: WorldState, rules: list[Any]) -> tuple[WorldState, set[Field]]:
    final, conflicts = propagate(state, [r for r in rules if r.settle])
    return final, set().union(*conflicts) if conflicts else set()


def step(state: WorldState, effects: list[Any], rules: list[Any]) -> tuple[WorldState, bool]:
    """One step; returns the new state and whether its rules had a conflict."""
    nxt = state.clone()
    nxt.clock.advance(1)
    for e in effects:
        e.apply(nxt)
    final, conflicts = propagate(nxt, rules)
    return final, any(conflicts)


# ------------------------------------------------------------------ constraints
def verdict(state: WorldState, constraints: list[Constraint], scope: str) -> str:
    """"false" if a hard constraint of this scope is false, else "unknown" if one cannot be
    evaluated, else "true"."""
    out = "true"
    for c in constraints:
        if c.severity != "hard" or getattr(c, "scope", "final") != scope:
            continue
        vals = [p.evaluate(state) for p in c.conditions]
        if "false" in vals:
            return "false"
        if "unknown" in vals:
            out = "unknown"
    return out


def _legal(state: WorldState, actions: list[Any], used: frozenset[str]) -> list[Any]:
    return [a for a in actions if (a.repeatable or a.id not in used) and all(p.holds(state) for p in a.preconditions)]


# ------------------------------------------------------------------ reachability
def reachable(state: WorldState, goal: Any, actions: list[Any], rules: list[Any], constraints: list[Constraint],
              depth: int, idle: str = "never") -> tuple[int | None, set[tuple[str | None, ...]], bool]:
    """Earliest number of steps at which the goal is met acceptably, the paths of that length, and
    whether any explored state (step 0 included) depended on rule order."""
    start, start_conflicts = settle(state, rules)
    order_dependent = bool(start_conflicts)
    if verdict(start, constraints, "path") == "false":
        return None, set(), order_dependent
    frontier = [((), start, frozenset())]
    for length in range(depth + 1):
        hits = {path for path, st, _ in frontier
                if goal.is_satisfied(st) and verdict(st, constraints, "final") != "false"}
        if hits:
            return length, hits, order_dependent
        if length == depth:
            break
        nxt = []
        for path, st, used in frontier:
            legal = _legal(st, actions, used)
            moves: list[Any] = list(legal)
            if idle == "always" or (idle == "when_stuck" and not legal):
                moves.append(None)
            for a in moves:
                st2, conflicted = step(st, a.effects if a is not None else [], rules)
                order_dependent = order_dependent or conflicted
                if verdict(st2, constraints, "path") == "false":
                    continue
                nxt.append((path + ((a.id if a is not None else None),), st2,
                            used | ({a.id} if a is not None else set())))
        frontier = nxt
    return None, set(), order_dependent


def all_paths(state: WorldState, actions: list[Any], rules: list[Any], horizon: int,
              idle: str = "when_stuck") -> set[tuple[str | None, ...]]:
    """Every legal step sequence of exactly `horizon` steps (as a simulator enumerates them)."""
    start, _ = settle(state, rules)
    frontier = [((), start, frozenset())]
    for _ in range(horizon):
        nxt = []
        for path, st, used in frontier:
            legal = _legal(st, actions, used)
            moves: list[Any] = list(legal)
            if idle == "always" or (idle == "when_stuck" and not legal):
                moves.append(None)
            for a in moves:
                st2, _ = step(st, a.effects if a is not None else [], rules)
                nxt.append((path + ((a.id if a is not None else None),), st2,
                            used | ({a.id} if a is not None else set())))
        frontier = nxt
    return {p for p, _, _ in frontier}


def _replay_effects(state: WorldState, steps: list[list[Any]], rules: list[Any]) -> tuple[list[WorldState], list[int]]:
    st, conf = settle(state, rules)
    states, conflict_depths = [st], ([0] if conf else [])
    for k, effects in enumerate(steps, start=1):
        st, conflicted = step(st, effects, rules)
        if conflicted:
            conflict_depths.append(k)
        states.append(st)
    return states, conflict_depths


def replay(state: WorldState, path: list[str | None], actions: list[Any], rules: list[Any]
           ) -> tuple[list[WorldState], list[int]] | None:
    """The states along `path` (step 0 first) and the depths of the states that depended on rule
    order (0 for step 0); None if the path is not legal."""
    by_id = {a.id: a for a in actions}
    st, _ = settle(state, rules)
    used: set[str] = set()
    steps = []
    for aid in path:                         # legality is checked on the way
        if aid is None:
            steps.append([])
        else:
            a = by_id[aid]
            if (not a.repeatable and a.id in used) or not all(p.holds(st) for p in a.preconditions):
                return None
            used.add(a.id)
            steps.append(a.effects)
        st, _ = step(st, steps[-1], rules)
    return _replay_effects(state, steps, rules)


def replay_joint(state: WorldState, joint_path: list[dict[str, str]], actions: list[Any], rules: list[Any]
                 ) -> tuple[list[WorldState], list[int]] | None:
    """Like `replay` for ticks in which several actors act ({actor: action id})."""
    by_id = {a.id: a for a in actions}
    st, _ = settle(state, rules)
    used: set[str] = set()
    steps = []
    for tick in joint_path:
        chosen = sorted((by_id[aid] for aid in tick.values()), key=lambda a: (a.actor, a.id))
        for a in chosen:
            if (not a.repeatable and a.id in used) or not all(p.holds(st) for p in a.preconditions):
                return None
        if any(interfere(x, y, st) for x, y in itertools.combinations(chosen, 2)):
            return None
        used |= {a.id for a in chosen}
        steps.append([e for a in chosen for e in a.effects])
        st, _ = step(st, steps[-1], rules)
    return _replay_effects(state, steps, rules)


def verdict_of(run: tuple[list[WorldState], list[int]] | None, constraints: list[Constraint]) -> str:
    if run is None:
        return "illegal"
    states, conflict_depths = run
    first_conflict = conflict_depths[0] if conflict_depths else None
    unknown = False
    for depth, st in enumerate(states):
        v = verdict(st, constraints, "path")
        if v == "false":
            return "excluded" if first_conflict is None or depth < first_conflict else "pending"
        unknown = unknown or v == "unknown"
    if first_conflict is not None:
        return "pending"
    final = verdict(states[-1], constraints, "final")
    if final == "false":
        return "excluded"
    return "pending" if unknown or final == "unknown" else "proven"


def path_is_acceptable(state: WorldState, path: list[str | None], actions: list[Any], rules: list[Any],
                       constraints: list[Constraint]) -> bool:
    """Is this exact path legal, never breaking a path constraint (step 0 included), and ending
    without a false final hard constraint?"""
    run = replay(state, path, actions, rules)
    if run is None:
        return False
    states, _ = run
    if any(verdict(st, constraints, "path") == "false" for st in states):
        return False
    return verdict(states[-1], constraints, "final") != "false"


def run_verdict(state: WorldState, path: list[str | None], actions: list[Any], rules: list[Any],
                constraints: list[Constraint]) -> str:
    """"proven", "pending" or "excluded" (see the module docstring); "illegal" for a path that
    cannot be taken."""
    return verdict_of(replay(state, path, actions, rules), constraints)


def run_verdict_joint(state: WorldState, joint_path: list[dict[str, str]], actions: list[Any], rules: list[Any],
                      constraints: list[Constraint]) -> str:
    return verdict_of(replay_joint(state, joint_path, actions, rules), constraints)


def any_conflict_within(state: WorldState, actions: list[Any], rules: list[Any], constraints: list[Constraint],
                        depth: int, idle: str = "never") -> bool:
    """Does some legal step within `depth` (step 0 included) meet a rule-order conflict? Every
    path is followed, past goals, except beyond a state that breaks a path constraint."""
    start, start_conflicts = settle(state, rules)
    if start_conflicts:
        return True
    if verdict(start, constraints, "path") == "false":
        return False
    frontier = [(start, frozenset())]
    for _ in range(depth):
        nxt = []
        for st, used in frontier:
            legal = _legal(st, actions, used)
            moves: list[Any] = list(legal)
            if idle == "always" or (idle == "when_stuck" and not legal):
                moves.append(None)
            for a in moves:
                st2, conflicted = step(st, a.effects if a is not None else [], rules)
                if conflicted:
                    return True
                if verdict(st2, constraints, "path") != "false":
                    nxt.append((st2, used | ({a.id} if a is not None else set())))
        frontier = nxt
    return False


def all_runs(state: WorldState, actions: list[Any], rules: list[Any], horizon: int, idle: str = "when_stuck"
             ) -> dict[tuple[str | None, ...], tuple[list[WorldState], list[int]]]:
    """Every legal path of exactly `horizon` steps with its run."""
    return {p: replay(state, list(p), actions, rules) for p in all_paths(state, actions, rules, horizon, idle)}


def serial_witness_times(state: WorldState, goal: Any, actions: list[Any], rules: list[Any],
                         constraints: list[Constraint], depth: int) -> tuple[int | None, int | None]:
    """Check every legal path of the first eligible length and later lengths for proof."""
    first, paths, _ = reachable(state, goal, actions, rules, constraints, depth)
    if first is None:
        return None, None
    if any(run_verdict(state, list(p), actions, rules, constraints) == "proven" for p in paths):
        return first, first
    for length in range(first + 1, depth + 1):
        for states, conflicts in all_runs(state, actions, rules, length, idle="never").values():
            if goal.is_satisfied(states[-1]) and verdict_of((states, conflicts), constraints) == "proven":
                return first, length
    return first, None


def probe_outcomes(worlds: dict[str, WorldState], actions: list[Any], rules: list[Any], horizon: int,
                   observed: list[Any], probe_ref: str, idle: str = "when_stuck", runs: dict[str, Any] | None = None
                   ) -> tuple[set[str], set[str], dict[str, set[str]]]:
    """(eliminated worlds, undecided worlds, {probe outcome: worlds it keeps}) as the module
    docstring defines them; an outcome is spelled as `repr(value)`, or "<MISSING>". `runs` may
    give `all_runs` of each world, computed once."""
    eliminated, undecided, readings = set(), set(), {}
    for hid, w in worlds.items():
        reads, pending = set(), False
        world_runs = runs[hid] if runs is not None else all_runs(w, actions, rules, horizon, idle)
        for _, (states, conflict_depths) in world_runs.items():
            obs = [p.evaluate(states[-1]) for p in observed]
            if conflict_depths or "unknown" in obs:
                pending = True
            elif "false" not in obs:
                ok, val = read(states[-1], location(probe_ref))
                reads.add(repr(val) if ok else "<MISSING>")
        if pending:
            undecided.add(hid)
        elif not reads:
            eliminated.add(hid)
        else:
            readings[hid] = reads
    rows: dict[str, set[str]] = {}
    for hid, reads in readings.items():
        for r in reads:
            rows.setdefault(r, set()).add(hid)
    return eliminated, undecided, {r: hids | undecided for r, hids in rows.items()}


# ------------------------------------------------------------------ several actors per tick
def _reads_of(action: Any) -> set[Field]:
    refs = set()
    for p in action.preconditions:
        refs.add(location(p.ref))
        if p.op.endswith("_ref"):
            refs.add(location(str(p.value)))
    for e in action.effects:
        if e.op in ("set_ref", "add_ref", "max_ref"):
            refs.add(location(str(e.value)))
    return refs


def _writes_of(action: Any) -> dict[Field, list[tuple[str, Any]]]:
    out: dict[Field, list[tuple[str, Any]]] = {}
    for e in action.effects:
        out.setdefault(location(e.ref, write=True), []).append((e.op, e.value))
    return out


def interfere(a: Any, b: Any, state: WorldState) -> bool:
    wa, wb = _writes_of(a), _writes_of(b)
    magnitude_limit = 100_000_000
    for loc in set(wa) & set(wb):
        seq_a, seq_b = wa[loc], wb[loc]
        if all(op == "add" for op, _ in seq_a + seq_b):
            if loc[0] == "rel" and loc[2] == "active":
                return True
            _, current = read(state, loc)
            operands = [0 if current is None else current] + [v for _, v in seq_a + seq_b]
            try:
                numbers = [Decimal(str(float(v))) for v in operands]
            except (TypeError, ValueError, OverflowError):
                return True
            if any(not n.is_finite() or abs(n) >= magnitude_limit or n != round(n, 4) for n in numbers):
                return True
            if sum(abs(n) for n in numbers) >= magnitude_limit:
                return True
        elif not (len(seq_a) == len(seq_b) and all(x[0] == y[0] and same(x[1], y[1]) for x, y in zip(seq_a, seq_b))):
            return True
    return bool(set(wa) & _reads_of(b) or set(wb) & _reads_of(a))


def concurrent_witness_times(
    state: WorldState, goal: Any, actions: list[Any], rules: list[Any],
    constraints: list[Constraint], ticks: int, *, require_hard_constraints: bool = True,
) -> tuple[int | None, int | None]:
    """Enumerate joint paths without deduplication to find the first witness in each tier."""
    start, start_conflicts = settle(state, rules)
    start_verdict = verdict(start, constraints, "path")
    if require_hard_constraints and start_verdict == "false":
        return None, None
    first_structural = None
    frontier = [(start, frozenset(), not start_conflicts and start_verdict == "true")]
    for tick in range(ticks + 1):
        for st, _, path_proven in frontier:
            if not goal.is_satisfied(st):
                continue
            final_verdict = verdict(st, constraints, "final")
            if first_structural is None and (not require_hard_constraints or final_verdict != "false"):
                first_structural = tick
            if path_proven and final_verdict == "true":
                return first_structural, tick
        if tick == ticks:
            break
        nxt = []
        for st, used, path_proven in frontier:
            by_actor: dict[str, list[Any]] = {}
            for a in _legal(st, actions, used):
                by_actor.setdefault(a.actor, []).append(a)
            for combo in itertools.product(*([None] + by_actor[k] for k in sorted(by_actor))):
                chosen = [a for a in combo if a is not None]
                if not chosen or any(interfere(x, y, st) for x, y in itertools.combinations(chosen, 2)):
                    continue
                effects = [e for a in sorted(chosen, key=lambda a: (a.actor, a.id)) for e in a.effects]
                st2, conflicts = step(st, effects, rules)
                path_verdict = verdict(st2, constraints, "path")
                if require_hard_constraints and path_verdict == "false":
                    continue
                nxt.append((st2, used | {a.id for a in chosen}, path_proven and not conflicts and path_verdict == "true"))
        frontier = nxt
    return first_structural, None


def reachable_concurrent(state: WorldState, goal: Any, actions: list[Any], rules: list[Any],
                         constraints: list[Constraint], ticks: int) -> int | None:
    return concurrent_witness_times(state, goal, actions, rules, constraints, ticks)[0]


__all__ = ["location", "read", "same", "propagate", "settle", "step", "verdict", "reachable", "all_paths",
           "replay", "replay_joint", "verdict_of", "path_is_acceptable", "run_verdict", "run_verdict_joint",
           "any_conflict_within", "all_runs", "probe_outcomes", "interfere", "reachable_concurrent",
           "concurrent_witness_times", "serial_witness_times"]
