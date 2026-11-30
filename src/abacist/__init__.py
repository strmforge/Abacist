"""Abacist: a deterministic reasoning ledger for AI agents.

Record facts together with their evidence, describe what can be done, then ask what is
reachable, what is missing, and what each answer rests on. No language model is called.
"""
from .core import (
    Action,
    Clock,
    Constraint,
    Entity,
    Goal,
    Observation,
    PropagationRule,
    Relation,
    SearchCancelled,
    StateEffect,
    StatePredicate,
    WorldState,
    check,
    counterfactual,
    enumerate_actions,
    explain,
    plan,
    propagate,
    search_guard,
    simulate,
)
from .concurrent import actor_threads, enumerate_joint_steps, interference, plan_concurrent, simulate_concurrent
from .knowledge import (
    believes,
    believes_truth,
    does_not_know,
    forget_effects,
    knowledge_changes,
    knowledge_table,
    knows,
    learn_effects,
    lie_effects,
    misbeliefs,
    seed_knowledge,
    tell_effects,
    tell_schema,
    who_knows,
)
from .queries import basis_of, check_now, missing_facts, reachable, simulate_summary, what_if, without_actor
from .schemas import ActionSchema, ParamDomain, ground_all, ground_schema
from .store import StaleRevision, Store, UnknownWorld, parse_handle
from .world import Built, WorldError, build, revisions, validate_entries

__version__ = "0.1.0.dev0"
