"""message -> candidate facts"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta

from pydantic import ValidationError

from echo.llm import LLMClient
from echo.models import CandidateFact

EXTRACTION_PROMPT = """Extract durable, factual statements about the user or entities from this message.
Return ONLY valid JSON matching:
{{
  "facts": [
    {{
      "subject": "user",
      "predicate": "snake_case_predicate",
      "value": "concise fact value",
      "kind": "new | change | correction | temporary | retraction",
      "time_phrase": "optional time expression from the message or null",
      "quote": "exact substring from the message supporting this fact"
    }}
  ]
}}

Rules:
- Use "new" for newly stated facts, "change" when something changed over time (e.g. moved cities, new job),
  "correction" when fixing a mistake, "temporary" for short-lived states (e.g. staying somewhere for a week),
  and "retraction" when the user says a fact is no longer true or never happened.
- Normalize predicates to short snake_case (e.g. lives_in, works_at, likes, allergic_to, name).
- If there are no durable facts, return {{"facts": []}}.

Message timestamp: {said_at}
Role: {role}
Message: {text}
"""


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def extract_facts(
    text: str,
    llm: LLMClient,
    said_at: datetime,
    role: str = "user",
) -> list[CandidateFact]:
    """Use an LLMClient to extract validated CandidateFact objects from a message."""
    if not text.strip():
        return []

    prompt = EXTRACTION_PROMPT.format(
        said_at=said_at.isoformat(),
        role=role,
        text=text,
    )
    raw = llm.complete(prompt)
    cleaned = _strip_code_fences(raw)

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        return []

    items = payload.get("facts", []) if isinstance(payload, dict) else []
    if not isinstance(items, list):
        return []

    candidates: list[CandidateFact] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            candidates.append(CandidateFact.model_validate(item))
        except ValidationError:
            continue
    return candidates


def resolve_time_window(
    said_at: datetime,
    kind: str,
    time_phrase: str | None = None,
) -> tuple[datetime, datetime | None]:
    """Resolve (valid_from, valid_to) from message timestamp and optional time_phrase."""
    base = said_at if said_at.tzinfo else said_at.replace(tzinfo=UTC)
    base = base.astimezone(UTC)
    valid_from = base
    valid_to: datetime | None = None

    if not time_phrase:
        return valid_from, valid_to

    phrase = time_phrase.strip().lower()

    if "yesterday" in phrase:
        valid_from = base - timedelta(days=1)
    elif "last week" in phrase:
        valid_from = base - timedelta(days=7)
    elif "last month" in phrase:
        valid_from = base - timedelta(days=30)
    elif "last year" in phrase:
        valid_from = base - timedelta(days=365)

    # Check for explicit ISO date YYYY-MM-DD
    iso_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", phrase)
    if iso_match:
        parsed = datetime.fromisoformat(iso_match.group(1)).replace(tzinfo=UTC)
        if "until" in phrase or "till" in phrase or "to " in phrase:
            valid_to = parsed
        else:
            valid_from = parsed

    # Check for temporary duration like "for 2 weeks" or "for 3 days"
    dur_match = re.search(r"\bfor\s+(\d+)\s+(day|days|week|weeks|month|months)\b", phrase)
    if dur_match:
        count = int(dur_match.group(1))
        unit = dur_match.group(2)
        if unit.startswith("day"):
            valid_to = valid_from + timedelta(days=count)
        elif unit.startswith("week"):
            valid_to = valid_from + timedelta(weeks=count)
        elif unit.startswith("month"):
            valid_to = valid_from + timedelta(days=30 * count)
    elif kind == "temporary" and valid_to is None:
        # Default temporary window of 7 days when no explicit end is given
        valid_to = valid_from + timedelta(days=7)

    return valid_from, valid_to
