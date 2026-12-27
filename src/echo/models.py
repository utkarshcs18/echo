"""Pydantic schemas: Event, Fact, Action"""

from enum import Enum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field


class SourceType(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    DOCUMENT = "document"
    TOOL = "tool"

class FactStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    DISPUTED = "disputed"
    QUARANTINED = "quarantined"
    EXPIRED = "expired"

class Event(BaseModel):
    id: int | None = None
    user_id: str
    role: SourceType
    text: str
    said_at: AwareDatetime
    dedupe_key: str | None = None

class CandidateFact(BaseModel):
    subject: str = "user"
    predicate: str
    value: str
    kind: Literal["new", "change" , "correction" , "temporary" , "retraction"]
    time_phrase: str | None = None
    quote: str

class Fact(BaseModel):
    id: int | None = None
    user_id: str
    subject: str
    predicate: str
    value: str
    valid_from: AwareDatetime
    valid_to: AwareDatetime | None = None
    recorded_at: AwareDatetime
    invalidated_at: AwareDatetime | None = None
    source_type: SourceType = SourceType.USER
    status: FactStatus = FactStatus.ACTIVE

class ActionType(str, Enum):
    ADD = "ADD"
    ADD_SOURCE = "ADD_SOURCE"
    ADD_WITH_END = "ADD_WITH_END"
    CLOSE_OLD_ADD = "CLOSE_OLD_ADD"
    INVALIDATE_OLD_ADD = "INVALIDATE_OLD_ADD"
    DELETE = "DELETE"
    QUARANTINE = "QUARANTINE"
    DISPUTE = "DISPUTE"

class Action(BaseModel):
    type: ActionType
    target_fact_ids: list[int] = Field(default_factory=list)
    candidate: CandidateFact | None = None