"""A world is a ledger of entries; every fact in it says where it came from.

Entries are plain JSON-compatible dicts, appended in order. Building a world turns them into
the engine's objects (`WorldState`, `Action`, `Constraint`, ...) and keeps, for every value in
the state, the claims that put it there.

Entry kinds
-----------
entity      {"kind": "entity", "id", "type", "label"?}
relation    {"kind": "relation", "id", "source", "target", "type", "active"?, "weight"?}
claim       {"kind": "claim", "id", "ref", "value", "evidence", "source", "supersedes"?: [ids],
             "anchors"?: [{"path", "lines"?, "section"?, "sha256"?}]}
              evidence is one of
                "observed"  seen directly: tool output, a file line, a measurement
                "reported"  someone said so
                "assumed"   taken as given without checking
closed      {"kind": "closed", "id", "entity_type" + "attr" | "ref", "default", "source"}
              Closed world for one field: where no claim exists, `default` holds, and
              `source` records why the search was complete. Without a closed entry, a field
              nobody has claimed is unknown, never false.
action      {"kind": "action", "id", "label"?, "actor"?, "pre"?: [pred], "effects": [eff],
             "cost"?, "repeatable"?}
schema      {"kind": "schema", "id", "label"?, "actor"?, "params": {name: domain},
             "pre"?, "effects", "cost"?, "repeatable"?, "distinct"?: [[name, ...]]}
              domain is {"type": t} (entities of that type), {"values": [...]} or
              {"entities": [ids]}; "{name}" placeholders are filled in when grounding.
constraint  {"kind": "constraint", "id", "label"?, "when": [pred], "severity"?: "hard" | "soft",
             "scope"?: "final" | "path"}
rule        {"kind": "rule", "id", "label"?, "relation_type", "effects", "source_when"?,
             "target_when"?, "relation_when"?, "require_active"?, "settle"?}
              Fires along every relation of that type; "{src}", "{dst}", "{rel}" are bound.
              A rule is a reaction: it fires after each step's action, not on the recorded
              state. With "settle": true it is a standing derivation that already holds in
              the recorded state (assign effects only: set, set_ref, max_ref).
goal        {"kind": "goal", "id", "label"?, "when": [pred]}
retract     {"kind": "retract", "id", "target", "reason"}

A predicate is {"ref", "op"?, "value"?} or [ref, op, value]; an effect likewise.
References: "var.<name>", "entity.<id>.<attr>", "rel.<id>.active|weight|<attr>", "clock.tick".

Claims on the same field that disagree are *contested*: the field is left unknown and both
claims are reported, so a conclusion never rests on a silently chosen side. A later claim
replaces an earlier one only when it lists it in `supersedes`, or when the earlier one is
retracted.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from .anchors import anchor_errors, anchor_location
from .core import (
    Action,
    Constraint,
    Entity,
    Goal,
    PropagationRule,
    Relation,
    StateEffect,
    StatePredicate,
    SETTLING_EFFECT_OPS,
    WorldState,
    _canonical_json_default,
)
from .schemas import ActionSchema, ParamDomain, ground_all

KINDS = ("entity", "relation", "claim", "closed", "action", "schema", "constraint", "rule", "goal", "retract")
EVIDENCE = ("observed", "reported", "assumed")
EVIDENCE_RANK = {"observed": 3, "reported": 2, "assumed": 1, "hypothetical": 0}
PRED_OPS = ("eq", "neq", "gt", "gte", "lt", "lte", "in", "exists", "missing",
            "eq_ref", "neq_ref", "gt_ref", "gte_ref", "lt_ref", "lte_ref")
EFFECT_OPS = ("set", "add", "set_ref", "add_ref", "max_ref")
_ID = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_\-:]{0,127}$")
GENESIS = "abacist/1"


class WorldError(ValueError):
    """A batch of entries was rejected; `errors` lists every problem found."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      default=_canonical_json_default)


def chain_revision(prev: str, entry: dict[str, Any]) -> str:
    """Revision after appending `entry` to a ledger whose revision is `prev`."""
    return hashlib.sha256((prev + "\n" + canonical(entry)).encode("utf-8")).hexdigest()


def revisions(entries: list[dict[str, Any]]) -> list[str]:
    """Revision after each prefix: revisions(e)[0] is the empty ledger, [-1] the full one."""
    out = [hashlib.sha256(GENESIS.encode("utf-8")).hexdigest()]
    for e in entries:
        out.append(chain_revision(out[-1], e))
    return out


def norm_ref(ref: str) -> str:
    """One spelling per field: variables are written "var.<name>"."""
    if ref.startswith(("var.", "entity.", "rel.", "clock.")):
        return ref
    return "var." + ref


# ---------------------------------------------------------------- parsing
def _pred(raw: Any, where: str, errors: list[str]) -> StatePredicate | None:
    if isinstance(raw, (list, tuple)):
        if len(raw) not in (2, 3):
            errors.append(f"{where}: predicate list must be [ref, op] or [ref, op, value]")
            return None
        raw = {"ref": raw[0], "op": raw[1], **({"value": raw[2]} if len(raw) == 3 else {})}
    if not isinstance(raw, dict) or not isinstance(raw.get("ref"), str):
        errors.append(f"{where}: predicate needs a string 'ref'")
        return None
    op = raw.get("op", "eq")
    if op not in PRED_OPS:
        errors.append(f"{where}: unknown predicate op {op!r}")
        return None
    return StatePredicate(raw["ref"], op, raw.get("value", True))


def _eff(raw: Any, where: str, errors: list[str]) -> StateEffect | None:
    if isinstance(raw, (list, tuple)):
        if len(raw) not in (2, 3):
            errors.append(f"{where}: effect list must be [ref, op] or [ref, op, value]")
            return None
        raw = {"ref": raw[0], "op": raw[1], **({"value": raw[2]} if len(raw) == 3 else {})}
    if not isinstance(raw, dict) or not isinstance(raw.get("ref"), str):
        errors.append(f"{where}: effect needs a string 'ref'")
        return None
    op = raw.get("op", "set")
    if op not in EFFECT_OPS:
        errors.append(f"{where}: unknown effect op {op!r}")
        return None
    return StateEffect(raw["ref"], op, raw.get("value", True))


def _preds(raw: Any, where: str, errors: list[str]) -> list[StatePredicate]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        errors.append(f"{where}: expected a list of predicates")
        return []
    out = [_pred(p, f"{where}[{i}]", errors) for i, p in enumerate(raw)]
    return [p for p in out if p is not None]


def _effs(raw: Any, where: str, errors: list[str]) -> list[StateEffect]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        errors.append(f"{where}: expected a list of effects")
        return []
    out = [_eff(e, f"{where}[{i}]", errors) for i, e in enumerate(raw)]
    return [e for e in out if e is not None]


def _settle_errors(effects: list[StateEffect], where: str) -> list[str]:
    """A rule with settle: true may only assign; checked on parsed effects, whatever their form."""
    bad = sorted({e.op for e in effects} - SETTLING_EFFECT_OPS)
    if not bad:
        return []
    return [f"{where}: a rule with settle: true may only assign (set, set_ref, max_ref); it has {', '.join(bad)}"]


def validate_entries(existing: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[str]:
    """Problems that would make the ledger inconsistent if `new` were appended."""
    errors: list[str] = []
    ids = {e["id"] for e in existing}
    for i, e in enumerate(new):
        where = f"entry[{i}]"
        if not isinstance(e, dict):
            errors.append(f"{where}: must be an object")
            continue
        kind = e.get("kind")
        if kind not in KINDS:
            errors.append(f"{where}: unknown kind {kind!r}; expected one of {', '.join(KINDS)}")
            continue
        eid = e.get("id")
        if not isinstance(eid, str) or not _ID.match(eid):
            errors.append(f"{where}: id must match {_ID.pattern}")
            continue
        if eid in ids:
            errors.append(f"{where}: id {eid!r} is already used")
        ids.add(eid)
        try:
            canonical(e)
        except (TypeError, ValueError) as exc:
            errors.append(f"{where}: not JSON-serialisable ({exc})")
            continue
        if kind == "entity" and not isinstance(e.get("type"), str):
            errors.append(f"{where}: entity needs a string 'type'")
        elif kind == "relation":
            for k in ("source", "target", "type"):
                if not isinstance(e.get(k), str):
                    errors.append(f"{where}: relation needs a string {k!r}")
        elif kind == "claim":
            if not isinstance(e.get("ref"), str):
                errors.append(f"{where}: claim needs a string 'ref'")
            if "value" not in e:
                errors.append(f"{where}: claim needs a 'value'")
            if e.get("evidence") not in EVIDENCE:
                errors.append(f"{where}: evidence must be one of {', '.join(EVIDENCE)}")
            if not isinstance(e.get("source"), str) or not e["source"].strip():
                errors.append(f"{where}: claim needs a non-empty 'source' (where the value came from)")
            if "anchors" in e:
                errors.extend(anchor_errors(e["anchors"], f"{where}.anchors"))
            sup = e.get("supersedes", [])
            if not isinstance(sup, list) or any(s not in ids for s in sup):
                errors.append(f"{where}: 'supersedes' must list existing entry ids")
        elif kind == "closed":
            has_field = isinstance(e.get("entity_type"), str) and isinstance(e.get("attr"), str)
            if has_field == isinstance(e.get("ref"), str):
                errors.append(f"{where}: closed needs either 'entity_type' + 'attr' or 'ref'")
            if "default" not in e:
                errors.append(f"{where}: closed needs a 'default'")
            if not isinstance(e.get("source"), str) or not e["source"].strip():
                errors.append(f"{where}: closed needs a 'source' saying why the search was complete")
        elif kind in ("action", "schema"):
            _preds(e.get("pre"), f"{where}.pre", errors)
            _effs(e.get("effects"), f"{where}.effects", errors)
            if kind == "schema":
                params = e.get("params")
                if not isinstance(params, dict) or not params:
                    errors.append(f"{where}: schema needs a non-empty 'params' object")
                else:
                    for name, dom in params.items():
                        if not isinstance(dom, dict) or sum(k in dom for k in ("type", "values", "entities")) != 1:
                            errors.append(f"{where}.params.{name}: give exactly one of 'type', 'values', 'entities'")
        elif kind in ("constraint", "goal"):
            before = len(errors)
            parsed = _preds(e.get("when"), f"{where}.when", errors)
            if not parsed and len(errors) == before:
                errors.append(f"{where}: 'when' needs at least one predicate")
            if kind == "constraint":
                if e.get("severity", "hard") not in ("hard", "soft"):
                    errors.append(f"{where}: severity must be 'hard' or 'soft'")
                if e.get("scope", "final") not in ("final", "path"):
                    errors.append(f"{where}: scope must be 'final' or 'path'")
        elif kind == "rule":
            if not isinstance(e.get("relation_type"), str):
                errors.append(f"{where}: rule needs a string 'relation_type'")
            effs = _effs(e.get("effects"), f"{where}.effects", errors)
            for k in ("source_when", "target_when", "relation_when"):
                _preds(e.get(k), f"{where}.{k}", errors)
            if "settle" in e and not isinstance(e["settle"], bool):
                errors.append(f"{where}: settle must be true or false")
            elif e.get("settle"):
                errors.extend(_settle_errors(effs, where))
        elif kind == "retract":
            if e.get("target") not in ids or e.get("target") == eid:
                errors.append(f"{where}: retract 'target' must be an earlier entry id")
            if not isinstance(e.get("reason"), str) or not e["reason"].strip():
                errors.append(f"{where}: retract needs a 'reason'")
    return errors


# ---------------------------------------------------------------- building
@dataclass
class Built:
    state: WorldState
    actions: list[Action]
    rules: list[PropagationRule]
    constraints: list[Constraint]
    goals: dict[str, Goal]
    support: dict[str, dict[str, Any]]      # norm ref -> {"value", "evidence", "claims", "closedBy"}
    contested: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)
    grounding: list[dict[str, Any]] = field(default_factory=list)

    def evidence_of(self, ref: str) -> dict[str, Any] | None:
        return self.support.get(norm_ref(ref))


def _active(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    retracted = {e["target"] for e in entries if e["kind"] == "retract"}
    superseded = {s for e in entries if e["kind"] == "claim" and e["id"] not in retracted
                  for s in e.get("supersedes", [])}
    return [e for e in entries if e["kind"] != "retract" and e["id"] not in retracted and e["id"] not in superseded]


def build(entries: list[dict[str, Any]], *, overrides: list[dict[str, Any]] | None = None) -> Built:
    """Turn a ledger into engine objects.

    `overrides` are hypothetical claims for what-if questions: each replaces every active claim
    on its field and is marked with evidence "hypothetical". They are never stored.
    """
    live = _active(entries)
    errors: list[str] = []
    warnings: list[str] = []
    st = WorldState()
    for e in live:
        if e["kind"] == "entity":
            st.entities[e["id"]] = Entity(e["id"], e["type"], e.get("label", ""))
    for e in live:
        if e["kind"] == "relation":
            for end in ("source", "target"):
                if e[end] not in st.entities:
                    warnings.append(f"relation {e['id']}: unknown {end} entity {e[end]!r}")
            st.relations[e["id"]] = Relation(e["id"], e["source"], e["target"], e["type"],
                                             float(e.get("weight", 1.0)), bool(e.get("active", True)))

    claims: dict[str, list[dict[str, Any]]] = {}
    for e in live:
        if e["kind"] == "claim":
            if "anchors" in e:
                problems = anchor_errors(e["anchors"], f"claim {e['id']}.anchors")
                if problems:
                    errors.extend(problems)
                    continue
            claims.setdefault(norm_ref(e["ref"]), []).append(e)
    for o in overrides or []:
        ref = norm_ref(o["ref"])
        claims[ref] = [{"id": o.get("id", "what-if"), "ref": ref, "value": o["value"],
                        "evidence": "hypothetical", "source": o.get("source", "what-if question")}]

    support: dict[str, dict[str, Any]] = {}
    contested: list[dict[str, Any]] = []
    for ref, cs in sorted(claims.items()):
        values = {canonical(c["value"]) for c in cs}
        brief = []
        for claim in cs:
            row = {k: claim[k] for k in ("id", "value", "evidence", "source")}
            if claim.get("anchors"):
                row["anchors"] = [anchor_location(anchor) for anchor in claim["anchors"]]
            brief.append(row)
        if len(values) > 1:
            contested.append({"ref": ref, "claims": brief})
            continue
        value = copy.deepcopy(cs[0]["value"])
        if not _set_initial(st, ref, value, warnings):
            continue
        best = max(cs, key=lambda c: EVIDENCE_RANK[c["evidence"]])["evidence"]
        support[ref] = {"value": value, "evidence": best, "claims": brief, "closedBy": None}

    contested_refs = {c["ref"] for c in contested}
    for e in live:
        if e["kind"] != "closed":
            continue
        if "ref" in e:
            targets = [norm_ref(e["ref"])]
        else:
            targets = [f"entity.{eid}.{e['attr']}" for eid, ent in sorted(st.entities.items())
                       if ent.kind == e["entity_type"]]
        for ref in targets:
            if ref in support or ref in contested_refs:
                continue
            if _set_initial(st, ref, copy.deepcopy(e["default"]), warnings):
                support[ref] = {"value": e["default"], "evidence": "closed", "claims": [],
                                "closedBy": {"id": e["id"], "source": e["source"]}}

    actions: list[Action] = []
    schemas: list[ActionSchema] = []
    rules: list[PropagationRule] = []
    constraints: list[Constraint] = []
    goals: dict[str, Goal] = {}
    for e in live:
        k, where = e["kind"], f"{e['kind']} {e['id']}"
        if k == "action":
            actions.append(Action(e["id"], e.get("label", e["id"]), e.get("actor", "system"),
                                  _preds(e.get("pre"), where, errors), _effs(e.get("effects"), where, errors),
                                  float(e.get("cost", 1.0)), bool(e.get("repeatable", False))))
        elif k == "schema":
            params = {}
            for name, dom in e["params"].items():
                if "type" in dom:
                    params[name] = ParamDomain(kind=dom["type"])
                elif "values" in dom:
                    params[name] = ParamDomain(values=tuple(dom["values"]))
                else:
                    params[name] = ParamDomain(entity_ids=tuple(dom["entities"]))
            schemas.append(ActionSchema(e["id"], e.get("label", e["id"]), params, e.get("actor", "system"),
                                        _preds(e.get("pre"), where, errors), _effs(e.get("effects"), where, errors),
                                        float(e.get("cost", 1.0)), bool(e.get("repeatable", False)),
                                        distinct=tuple(tuple(g) for g in e.get("distinct", []))))
        elif k == "rule":
            effs = _effs(e.get("effects"), where, errors)
            settle = e.get("settle", False)
            if not isinstance(settle, bool):
                errors.append(f"{where}: settle must be true or false")
            elif settle:
                errors.extend(_settle_errors(effs, where))
            rules.append(PropagationRule(e["id"], e.get("label", e["id"]), e["relation_type"],
                                         bool(e.get("require_active", True)),
                                         _preds(e.get("source_when"), where, errors),
                                         _preds(e.get("target_when"), where, errors),
                                         _preds(e.get("relation_when"), where, errors),
                                         effs, settle=settle is True))
        elif k == "constraint":
            constraints.append(Constraint(e["id"], e.get("label", e["id"]), _preds(e.get("when"), where, errors),
                                          e.get("severity", "hard"), e.get("label", ""), e.get("scope", "final")))
        elif k == "goal":
            goals[e["id"]] = Goal(e["id"], e.get("label", e["id"]), _preds(e.get("when"), where, errors))
    grounding: list[dict[str, Any]] = []
    if schemas:
        g = ground_all(schemas, st)
        actions.extend(g["actions"])
        grounding = g["audits"]
        if g["truncated"]:
            warnings.append("schema grounding was truncated; some parameter combinations are missing")
    ids = [a.id for a in actions]
    if len(ids) != len(set(ids)):
        errors.append("action ids collide after grounding schemas")
    if errors:
        raise WorldError(errors)
    return Built(st, actions, rules, constraints, goals, support, contested, warnings, grounding)


def _set_initial(st: WorldState, ref: str, value: Any, warnings: list[str]) -> bool:
    if ref.startswith("entity."):
        parts = ref.split(".", 2)
        if len(parts) != 3 or parts[1] not in st.entities:
            warnings.append(f"claim on {ref}: entity is not defined, claim ignored")
            return False
        st.entities[parts[1]].attrs[parts[2]] = value
        return True
    if ref.startswith("rel."):
        parts = ref.split(".", 2)
        if len(parts) != 3 or parts[1] not in st.relations:
            warnings.append(f"claim on {ref}: relation is not defined, claim ignored")
            return False
        rel = st.relations[parts[1]]
        if parts[2] == "active":
            rel.active = bool(value)
        elif parts[2] == "weight":
            rel.weight = float(value)
        else:
            rel.attrs[parts[2]] = value
        return True
    if ref.startswith("clock."):
        if ref == "clock.tick":
            st.clock.tick = int(value)
            return True
        warnings.append(f"claim on {ref}: only clock.tick can be claimed")
        return False
    st.vars[ref[4:]] = value
    return True
