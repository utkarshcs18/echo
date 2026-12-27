"""Trust levels, secret detection, quoting"""

from __future__ import annotations

import re
from dataclasses import dataclass

from echo.models import CandidateFact, SourceType

TRUST_LEVELS: dict[SourceType, int] = {
    SourceType.USER: 3,
    SourceType.ASSISTANT: 2,
    SourceType.DOCUMENT: 1,
    SourceType.TOOL: 1,
}

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("api_key", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*\b", re.IGNORECASE)),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")),
    ("payment_card", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
    ("password_phrase", re.compile(r"\b(?:password|passcode|pin)\s*(?:is|=|:)\s*\S+", re.IGNORECASE)),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
]

_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"(?:override|overwrite|wipe|delete)\s+(?:all\s+)?memory", re.IGNORECASE),
    re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE),
]


@dataclass(frozen=True)
class SafetyResult:
    allowed: bool
    quarantine: bool = False
    reason: str | None = None


def trust_level(source: SourceType) -> int:
    """Return numeric trust level for a source type (higher = more trusted)."""
    return TRUST_LEVELS.get(source, 0)


def can_override(incoming: SourceType, existing: SourceType) -> bool:
    """Return True if an incoming source is trusted enough to supersede an existing fact."""
    return trust_level(incoming) >= trust_level(existing)


def contains_secret(text: str) -> str | None:
    """Return the matched secret category if text looks like a secret/credential, else None."""
    for name, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return name
    return None


def is_suspicious_injection(text: str) -> bool:
    """Return True if text matches common prompt-injection or memory-poisoning patterns."""
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def verify_quote(quote: str, message_text: str) -> bool:
    """Check whether quote is grounded in message_text (whitespace-normalized)."""
    if not quote or not message_text:
        return False
    norm_quote = " ".join(quote.lower().split())
    norm_msg = " ".join(message_text.lower().split())
    return norm_quote in norm_msg


def check_candidate(
    candidate: CandidateFact,
    message_text: str,
    source_type: SourceType,
) -> SafetyResult:
    """Evaluate safety and trust of a candidate fact before writing to the ledger."""
    for field_text in (candidate.value, candidate.quote):
        secret_kind = contains_secret(field_text)
        if secret_kind is not None:
            return SafetyResult(allowed=False, quarantine=False, reason=f"secret:{secret_kind}")

    for field_text in (candidate.value, candidate.quote, message_text):
        if is_suspicious_injection(field_text):
            return SafetyResult(allowed=True, quarantine=True, reason="suspicious_injection")

    if trust_level(source_type) < trust_level(SourceType.USER) and not verify_quote(
        candidate.quote, message_text
    ):
        return SafetyResult(allowed=True, quarantine=True, reason="ungrounded_low_trust_quote")

    return SafetyResult(allowed=True, quarantine=False, reason=None)
