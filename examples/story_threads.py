"""Four characters, one secret route: who must tell whom, and does it happen without the hero?

Shows: knowledge as ordinary facts, a parameterised "tell" action, a closed-world declaration
that makes "does not know" a fact, independence from one actor, and a what-if lie.

Run: python examples/story_threads.py
"""
from __future__ import annotations

import json

from abacist import build, reachable, what_if, without_actor

PEOPLE = ("courier", "clerk", "captain", "hero")

ENTRIES = (
    [{"kind": "entity", "id": p, "type": "person"} for p in PEOPLE]
    + [
        {"kind": "claim", "id": "c-route", "ref": "entity.courier.knows:route", "value": "river",
         "evidence": "observed", "source": "chapter 2: the courier draws the route on the map"},
        {"kind": "claim", "id": "c-truth", "ref": "var.truth:route", "value": "river",
         "evidence": "observed", "source": "outline: the real route is the river"},
        {"kind": "closed", "id": "k-route", "entity_type": "person", "attr": "knows:route", "default": None,
         "source": "chapters 1-2: only the courier has been told"},
        # The courier only talks to the clerk; the clerk talks to anyone; the hero talks to anyone.
        {"kind": "schema", "id": "tell", "label": "{s} tells {l} the route",
         "params": {"s": {"entities": ["clerk", "hero"]}, "l": {"type": "person"}}, "actor": "{s}",
         "distinct": [["s", "l"]],
         "pre": [["entity.{s}.knows:route", "exists"], ["entity.{l}.knows:route", "missing"]],
         "effects": [["entity.{l}.knows:route", "set_ref", "entity.{s}.knows:route"]]},
        {"kind": "action", "id": "courier_tells_clerk", "label": "courier tells the clerk", "actor": "courier",
         "pre": [["entity.courier.knows:route", "exists"], ["entity.clerk.knows:route", "missing"]],
         "effects": [["entity.clerk.knows:route", "set_ref", "entity.courier.knows:route"]]},
        {"kind": "action", "id": "captain_marches", "label": "captain marches by the route he believes",
         "actor": "captain", "pre": [["entity.captain.knows:route", "exists"]],
         "effects": [["var.march", "set_ref", "entity.captain.knows:route"]]},
        {"kind": "goal", "id": "march_right", "label": "the captain marches by the real route",
         "when": [["var.march", "eq_ref", "var.truth:route"]]},
    ]
)


def main() -> dict:
    world = build(ENTRIES)
    plan = reachable(world, "march_right")
    alone = without_actor(world, "march_right", "hero")
    lie = what_if(ENTRIES, [{"ref": "entity.courier.knows:route", "value": "pass"}], ["march_right"])
    return {
        "answer": plan["answer"],
        "basis": plan["basis"],
        "shortestPlan": [s["label"] for s in plan["plan"]["steps"]],
        "happensWithoutHero": alone["independentOfActor"],
        "ifTheCourierBelievedTheWrongRoute": lie["goals"][0]["after"]["answer"],
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
