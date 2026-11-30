"""Ship today? Two facts are unknown; only one of them can change the decision.

Shows: an answer that holds only if missing facts turn out a certain way ("yes_if_facts"),
and the what-if method for telling which unknown is worth finding out first.

Run: python examples/decision_unknown.py
"""
from __future__ import annotations

import json

from abacist import build, reachable, what_if

ENTRIES = [
    {"kind": "claim", "id": "c-ci", "ref": "var.ci_green", "value": True, "evidence": "observed",
     "source": "CI run on the release commit: all jobs passed"},
    {"kind": "action", "id": "release", "label": "release", "actor": "team", "cost": 1,
     "pre": [["var.ci_green", "eq", True]], "effects": [["var.released", "set", True]]},
    {"kind": "action", "id": "fix_regression", "label": "fix the regression and re-run CI", "actor": "team", "cost": 3,
     "pre": [["var.regression", "eq", True]], "effects": [["var.regression", "set", False]]},
    {"kind": "constraint", "id": "no_regression", "label": "no known regression at release",
     "when": [["var.regression", "eq", False]]},
    {"kind": "goal", "id": "released", "label": "released", "when": [["var.released", "eq", True]]},
]

# var.regression (has the reported slowdown been reproduced?) and var.changelog_reviewed are unknown.
UNKNOWNS = {"var.regression": [False, True], "var.changelog_reviewed": [False, True]}


def main() -> dict:
    now = reachable(build(ENTRIES), "released")
    worth_finding_out = {}
    for ref, values in UNKNOWNS.items():
        outcomes = []
        for v in values:
            row = what_if(ENTRIES, [{"ref": ref, "value": v}], ["released"])["goals"][0]["after"]
            outcomes.append((row["answer"], row["cost"]))
        worth_finding_out[ref] = len(set(outcomes)) > 1
    return {"answerNow": now["answer"], "pendingHardFacts": now["plan"]["pendingHardFacts"],
            "worthFindingOut": worth_finding_out}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
