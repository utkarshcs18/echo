"""candidate + existing facts -> Action"""

from __future__ import annotations

from echo.models import Action, ActionType, CandidateFact, Fact, SourceType
from echo.safety import can_override


def _norm(text: str) -> str:
    return " ".join(text.strip().lower().split())


def resolve_candidate(
    candidate: CandidateFact,
    existing: list[Fact],
    source_type: SourceType = SourceType.USER,
    quarantine: bool = False,
) -> Action:
    """Decide how a candidate fact updates the ledger given existing active facts."""
    if quarantine:
        return Action(type=ActionType.QUARANTINE, candidate=candidate)

    cand_val = _norm(candidate.value)
    same_value_ids = [f.id for f in existing if f.id is not None and _norm(f.value) == cand_val]
    diff_facts = [f for f in existing if f.id is not None and _norm(f.value) != cand_val]
    diff_ids = [f.id for f in diff_facts if f.id is not None]

    if candidate.kind == "retraction":
        target_ids = same_value_ids if same_value_ids else [f.id for f in existing if f.id is not None]
        if target_ids:
            blocked = any(
                not can_override(source_type, f.source_type)
                for f in existing
                if f.id in target_ids
            )
            if blocked:
                return Action(type=ActionType.DISPUTE, target_fact_ids=target_ids, candidate=candidate)
            return Action(type=ActionType.DELETE, target_fact_ids=target_ids, candidate=candidate)
        return Action(type=ActionType.DELETE, target_fact_ids=[], candidate=candidate)

    if candidate.kind == "temporary":
        return Action(type=ActionType.ADD_WITH_END, candidate=candidate)

    if same_value_ids and candidate.kind in {"new", "change", "correction"}:
        return Action(type=ActionType.ADD_SOURCE, target_fact_ids=same_value_ids, candidate=candidate)

    if candidate.kind == "correction":
        if diff_facts:
            if any(not can_override(source_type, f.source_type) for f in diff_facts):
                return Action(type=ActionType.DISPUTE, target_fact_ids=diff_ids, candidate=candidate)
            return Action(
                type=ActionType.INVALIDATE_OLD_ADD,
                target_fact_ids=diff_ids,
                candidate=candidate,
            )
        return Action(type=ActionType.ADD, candidate=candidate)

    if candidate.kind == "change" or (candidate.kind == "new" and diff_facts):
        if diff_facts:
            if any(not can_override(source_type, f.source_type) for f in diff_facts):
                return Action(type=ActionType.DISPUTE, target_fact_ids=diff_ids, candidate=candidate)
            return Action(
                type=ActionType.CLOSE_OLD_ADD,
                target_fact_ids=diff_ids,
                candidate=candidate,
            )
        return Action(type=ActionType.ADD, candidate=candidate)

    return Action(type=ActionType.ADD, candidate=candidate)
