"""Pydantic schemas: Event, Fact, Action"""

from enum import Enum
from typing import Optional,Literal
from pydantic import BaseModel, Field, AwareDatetime 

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
    id: Optional[int] = None
    user_id: str
    role: SourceType
    text: str
    said_at: AwareDatetime
    dedupe_key: Optional[str] = None

class CandidateFact(BaseModel):
    subject: str = "user"
    predicate: str
    value: str
    kind: Literal["new", "change" , "correction" , "temporary" , "retraction"]
    time_phrase: Optional[str] = None
    quote: str

class Fact(BaseModel):
    id: Optional[int] = None
    user_id: str
    subject: str
    predicate: str
    value: str
    valid_from: AwareDatetime
    valid_to: Optional[AwareDatetime] = None
    recorded_at: AwareDatetime
    invalidated_at: Optional[AwareDatetime] = None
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
    candidate: Optional[CandidateFact] = None