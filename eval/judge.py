"""LLM judge + judge calibration check"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from echo.llm import LLMClient

JUDGE_PROMPT = """Grade whether the predicted answer is factually equivalent to the reference answer.
Return ONLY valid JSON: {{"correct": true, "reason": "short explanation"}} or {{"correct": false, "reason": "short explanation"}}.

Question: {question}
Reference answer: {gold}
Predicted answer: {prediction}
"""


@dataclass(frozen=True)
class JudgeVerdict:
    correct: bool
    reason: str


CALIBRATION_CASES: list[tuple[str, str, str, bool]] = [
    ("Where does the user live?", "Pune", "The user lives in Pune.", True),
    ("When did Caroline go to the group?", "7 May 2023", "May 7, 2023", True),
    ("Where does the user live?", "Pune", "Delhi", False),
    ("What is the user's pet?", "Dog", "I don't know.", False),
]


def _strip_fences(raw: str) -> str:
    text = raw.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text


class LLMJudge:
    """LLM-as-a-judge for comparing predicted answers against reference answers."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def evaluate(self, question: str, gold: str, prediction: str) -> JudgeVerdict:
        prompt = JUDGE_PROMPT.format(question=question, gold=gold, prediction=prediction)
        raw = _strip_fences(self.llm.complete(prompt))
        try:
            data = json.loads(raw)
            return JudgeVerdict(
                correct=bool(data.get("correct", False)),
                reason=str(data.get("reason", "")),
            )
        except json.JSONDecodeError:
            lower = raw.lower()
            is_correct = '"correct": true' in lower or lower.startswith("correct")
            return JudgeVerdict(correct=is_correct, reason=raw[:200])


def check_judge_calibration(
    judge: LLMJudge,
    cases: list[tuple[str, str, str, bool]] | None = None,
) -> dict[str, object]:
    """Verify judge agreement on known-good and known-bad calibration pairs."""
    items = cases or CALIBRATION_CASES
    failures: list[dict[str, object]] = []
    passed_count = 0

    for question, gold, prediction, expected in items:
        verdict = judge.evaluate(question, gold, prediction)
        if verdict.correct == expected:
            passed_count += 1
        else:
            failures.append(
                {
                    "question": question,
                    "gold": gold,
                    "prediction": prediction,
                    "expected": expected,
                    "got": verdict.correct,
                    "reason": verdict.reason,
                }
            )

    total = len(items)
    score = passed_count / total if total else 1.0
    return {
        "passed": len(failures) == 0,
        "score": score,
        "total": total,
        "failures": failures,
    }


def compute_metrics(records: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    """Aggregate accuracy, average prompt tokens, and p95 latency per system."""
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for rec in records:
        grouped[str(rec["system"])].append(rec)

    summary: dict[str, dict[str, float]] = {}
    for system, rows in grouped.items():
        correct_vals = [1.0 if r.get("correct") else 0.0 for r in rows]
        tokens = [float(r.get("tokens", 0)) for r in rows]
        latencies = [float(r.get("latency_ms", 0.0)) for r in rows]
        summary[system] = {
            "count": float(len(rows)),
            "accuracy": float(np.mean(correct_vals)) if rows else 0.0,
            "avg_tokens_per_query": float(np.mean(tokens)) if rows else 0.0,
            "p95_latency_ms": float(np.percentile(latencies, 95)) if rows else 0.0,
        }
    return summary
