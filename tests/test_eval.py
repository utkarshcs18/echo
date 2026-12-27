import json
from datetime import UTC, datetime

from echo.llm import FakeLLM
from eval.baseline import (
    EchoMemorySystem,
    FullHistoryBaseline,
    KeywordBaseline,
    LastNBaseline,
    NoMemoryBaseline,
    VectorBaseline,
)
from eval.datasets import ConversationSample, QAItem, Turn, load_locomo
from eval.judge import LLMJudge, check_judge_calibration
from eval.run import run_eval


def test_load_locomo_real_dataset():
    samples = load_locomo("data/locomo10.json", limit=1)
    assert len(samples) == 1
    s = samples[0]
    assert len(s.turns) > 10
    assert len(s.qa) > 10
    assert s.turns[0].said_at.tzinfo is not None


def test_baselines_and_echo_system():
    turns = [
        Turn(speaker="user", text="I live in Delhi.", said_at=datetime(2026, 1, 10, tzinfo=UTC)),
        Turn(speaker="user", text="I like green tea.", said_at=datetime(2026, 2, 1, tzinfo=UTC)),
        Turn(speaker="user", text="I moved to Pune.", said_at=datetime(2026, 6, 5, tzinfo=UTC)),
    ]

    assert NoMemoryBaseline().retrieve_context("u1", "live") == ""

    last1 = LastNBaseline(n=1)
    last1.ingest("u1", turns)
    assert "Pune" in last1.retrieve_context("u1", "live")
    assert "Delhi" not in last1.retrieve_context("u1", "live")

    full = FullHistoryBaseline()
    full.ingest("u1", turns)
    assert "Delhi" in full.retrieve_context("u1", "live")
    assert "Pune" in full.retrieve_context("u1", "live")

    kw = KeywordBaseline()
    kw.ingest("u1", turns)
    assert "green tea" in kw.retrieve_context("u1", "tea", limit=1)

    vec = VectorBaseline()
    vec.ingest("u1", turns)
    assert "green tea" in vec.retrieve_context("u1", "tea", limit=1)

    extract_llm = FakeLLM(
        {
            "Delhi": json.dumps(
                {
                    "facts": [
                        {
                            "subject": "user",
                            "predicate": "lives_in",
                            "value": "Delhi",
                            "kind": "new",
                            "quote": "I live in Delhi.",
                        }
                    ]
                }
            ),
            "Pune": json.dumps(
                {
                    "facts": [
                        {
                            "subject": "user",
                            "predicate": "lives_in",
                            "value": "Pune",
                            "kind": "change",
                            "quote": "I moved to Pune.",
                        }
                    ]
                }
            ),
        }
    )
    echo_sys = EchoMemorySystem(llm=extract_llm)
    echo_sys.ingest("u1", turns)
    ctx = echo_sys.retrieve_context("u1", "Where do I live?")
    assert "Pune" in ctx
    echo_sys.close()


def test_judge_calibration_and_resumable_runner(tmp_path):
    judge_llm = FakeLLM(
        {
            "The user lives in Pune.": '{"correct": true, "reason": "matches"}',
            "May 7, 2023": '{"correct": true, "reason": "matches"}',
            "Predicted answer: Delhi": '{"correct": false, "reason": "wrong city"}',
            "I don't know.": '{"correct": false, "reason": "missing"}',
            "Predicted answer: Pune": '{"correct": true, "reason": "exact"}',
        },
        default='{"correct": false, "reason": "mismatch"}',
    )
    judge = LLMJudge(judge_llm)
    cal = check_judge_calibration(judge)
    assert cal["passed"] is True
    assert cal["score"] == 1.0

    samples = [
        ConversationSample(
            sample_id="s1",
            turns=[
                Turn(
                    speaker="user",
                    text="I live in Pune.",
                    said_at=datetime(2026, 6, 5, tzinfo=UTC),
                )
            ],
            qa=[QAItem(question="Where do I live?", answer="Pune")],
        )
    ]
    answer_llm = FakeLLM({"Pune": "Pune"}, default="I don't know.")
    out_file = tmp_path / "results.jsonl"

    summary1 = run_eval(
        samples=samples,
        systems=[NoMemoryBaseline(), KeywordBaseline()],
        answer_llm=answer_llm,
        judge=judge,
        output_path=out_file,
    )
    assert summary1["no_memory"]["accuracy"] == 0.0
    assert summary1["keyword"]["accuracy"] == 1.0
    calls_after_first = answer_llm.calls

    # Second run on same output_path resumes and makes 0 new LLM calls
    summary2 = run_eval(
        samples=samples,
        systems=[NoMemoryBaseline(), KeywordBaseline()],
        answer_llm=answer_llm,
        judge=judge,
        output_path=out_file,
    )
    assert answer_llm.calls == calls_after_first
    assert summary2 == summary1
