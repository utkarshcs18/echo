"""Dataset loaders for LoCoMo and LongMemEval."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path


@dataclass
class Turn:
    """A single conversation turn with speaker and timestamp."""

    speaker: str
    text: str
    said_at: datetime
    dia_id: str | None = None


@dataclass
class QAItem:
    """An evaluation question and reference answer."""

    question: str
    answer: str
    category: str | int | None = None
    evidence: list[str] = field(default_factory=list)
    question_date: datetime | None = None


@dataclass
class ConversationSample:
    """A conversation history paired with its evaluation QA items."""

    sample_id: str
    turns: list[Turn]
    qa: list[QAItem]


def parse_timestamp(raw: str | None) -> datetime:
    """Parse common LoCoMo / LongMemEval date strings into UTC datetimes."""
    if not raw:
        return datetime(1970, 1, 1, tzinfo=UTC)

    cleaned = " ".join(raw.strip().split())
    formats = (
        "%I:%M %p on %d %B, %Y",
        "%I:%M %p on %d %b, %Y",
        "%Y/%m/%d (%a) %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
    )
    for fmt in formats:
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue

    try:
        dt = datetime.fromisoformat(cleaned)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except ValueError:
        return datetime(1970, 1, 1, tzinfo=UTC)


def load_locomo(
    path: str | Path = "data/locomo10.json",
    limit: int | None = None,
) -> list[ConversationSample]:
    """Load LoCoMo conversations and QA pairs from JSON."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if limit is not None:
        data = data[:limit]

    samples: list[ConversationSample] = []
    for idx, item in enumerate(data):
        sample_id = str(item.get("sample_id", f"locomo_{idx}"))
        conv = item.get("conversation", {})

        session_nums: list[int] = []
        for key in conv:
            m = re.fullmatch(r"session_(\d+)", key)
            if m:
                session_nums.append(int(m.group(1)))
        session_nums.sort()

        turns: list[Turn] = []
        for s_num in session_nums:
            session_turns = conv.get(f"session_{s_num}", [])
            base_dt = parse_timestamp(conv.get(f"session_{s_num}_date_time"))
            for t_idx, turn in enumerate(session_turns):
                text = str(turn.get("text", "")).strip()
                if not text:
                    continue
                turns.append(
                    Turn(
                        speaker=str(turn.get("speaker", "user")),
                        text=text,
                        said_at=base_dt + timedelta(seconds=t_idx),
                        dia_id=turn.get("dia_id"),
                    )
                )

        qa_items: list[QAItem] = []
        for q in item.get("qa", []):
            if "question" not in q or "answer" not in q:
                continue
            qa_items.append(
                QAItem(
                    question=str(q["question"]),
                    answer=str(q["answer"]),
                    category=q.get("category"),
                    evidence=[str(e) for e in q.get("evidence", [])],
                )
            )

        samples.append(ConversationSample(sample_id=sample_id, turns=turns, qa=qa_items))
    return samples


def load_longmemeval(
    path: str | Path,
    limit: int | None = None,
) -> list[ConversationSample]:
    """Load LongMemEval JSON or JSONL into normalized ConversationSample objects."""
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8").strip()
    if p.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        records = json.loads(raw_text)

    if limit is not None:
        records = records[:limit]

    samples: list[ConversationSample] = []
    for idx, rec in enumerate(records):
        sample_id = str(rec.get("question_id", f"lme_{idx}"))
        sessions = rec.get("haystack_sessions", [])
        dates = rec.get("haystack_dates", [])

        turns: list[Turn] = []
        for s_idx, session in enumerate(sessions):
            base_dt = parse_timestamp(dates[s_idx] if s_idx < len(dates) else None)
            for t_idx, msg in enumerate(session):
                content = str(msg.get("content", "")).strip()
                if not content:
                    continue
                turns.append(
                    Turn(
                        speaker=str(msg.get("role", "user")),
                        text=content,
                        said_at=base_dt + timedelta(seconds=t_idx),
                    )
                )

        qa_item = QAItem(
            question=str(rec["question"]),
            answer=str(rec["answer"]),
            category=rec.get("question_type"),
            question_date=parse_timestamp(rec.get("question_date"))
            if rec.get("question_date")
            else None,
        )
        samples.append(ConversationSample(sample_id=sample_id, turns=turns, qa=[qa_item]))
    return samples
