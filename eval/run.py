"""Resumable JSONL evaluation runner"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from echo.llm import DiskCachedLLM, LLMClient, OpenAICompatibleLLM
from eval.baseline import (
    EchoMemorySystem,
    FullHistoryBaseline,
    KeywordBaseline,
    LastNBaseline,
    MemorySystem,
    NoMemoryBaseline,
    VectorBaseline,
)
from eval.datasets import ConversationSample, load_locomo, load_longmemeval
from eval.judge import LLMJudge, compute_metrics


def load_completed_keys(output_path: Path) -> tuple[list[dict[str, object]], set[tuple[str, str, int]]]:
    """Load existing JSONL records and return (records, completed_keys)."""
    if not output_path.exists():
        return [], set()

    records: list[dict[str, object]] = []
    keys: set[tuple[str, str, int]] = set()
    for line in output_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        records.append(rec)
        keys.add((str(rec["system"]), str(rec["sample_id"]), int(rec["qa_index"])))
    return records, keys


def run_eval(
    samples: list[ConversationSample],
    systems: list[MemorySystem],
    answer_llm: LLMClient,
    judge: LLMJudge,
    output_path: str | Path,
    limit_per_query: int = 8,
) -> dict[str, dict[str, float]]:
    """Run all systems over samples, resuming from existing JSONL output if present."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    records, completed = load_completed_keys(out)

    with out.open("a", encoding="utf-8") as fh:
        for system in systems:
            for sample in samples:
                pending_indices = [
                    idx
                    for idx in range(len(sample.qa))
                    if (system.name, sample.sample_id, idx) not in completed
                ]
                if not pending_indices:
                    continue

                user_id = f"{system.name}:{sample.sample_id}"
                system.ingest(user_id, sample.turns)

                for qa_idx in pending_indices:
                    qa = sample.qa[qa_idx]
                    t0 = time.perf_counter()
                    prediction, tokens = system.answer(
                        user_id=user_id,
                        query=qa.question,
                        llm=answer_llm,
                        limit=limit_per_query,
                    )
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    verdict = judge.evaluate(qa.question, qa.answer, prediction)

                    record: dict[str, object] = {
                        "system": system.name,
                        "sample_id": sample.sample_id,
                        "qa_index": qa_idx,
                        "category": qa.category,
                        "question": qa.question,
                        "gold": qa.answer,
                        "prediction": prediction,
                        "correct": verdict.correct,
                        "reason": verdict.reason,
                        "tokens": tokens,
                        "latency_ms": round(latency_ms, 2),
                    }
                    fh.write(json.dumps(record) + "\n")
                    fh.flush()
                    records.append(record)
                    completed.add((system.name, sample.sample_id, qa_idx))

    return compute_metrics(records)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run Echo evaluation benchmark.")
    parser.add_argument("--dataset", default="data/locomo10.json")
    parser.add_argument(
        "--dataset-type",
        choices=["locomo", "longmemeval"],
        default="locomo",
        help="Dataset format",
    )
    parser.add_argument("--limit", type=int, default=1, help="Number of conversations to evaluate")
    parser.add_argument("--output", default="eval/results.jsonl")
    parser.add_argument("--model", default=os.getenv("ECHO_MODEL", "gpt-4o-mini"))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    args = parser.parse_args()

    backend = OpenAICompatibleLLM(model=args.model, base_url=args.base_url, api_key=args.api_key)
    llm = DiskCachedLLM(backend, model=args.model)
    if args.dataset_type == "longmemeval":
        samples = load_longmemeval(args.dataset, limit=args.limit)
    else:
        samples = load_locomo(args.dataset, limit=args.limit)

    systems: list[MemorySystem] = [
        NoMemoryBaseline(),
        LastNBaseline(n=10),
        FullHistoryBaseline(),
        KeywordBaseline(),
        VectorBaseline(),
        EchoMemorySystem(llm=llm),
    ]
    summary = run_eval(
        samples=samples,
        systems=systems,
        answer_llm=llm,
        judge=LLMJudge(llm),
        output_path=args.output,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
