"""No-memory, last-N, full, keyword, vector"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

import numpy as np

from echo import Embedder, HashEmbedder, LLMClient, Memory, SourceType
from eval.datasets import Turn

ANSWER_PROMPT = """Answer the question concisely using ONLY the provided memory context.
If the context does not contain the answer, say "I don't know."

Context:
{context}

Question: {question}
Answer:"""


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars per token) for prompt-size accounting."""
    return max(1, (len(text) + 3) // 4) if text else 0


def _format_turn(turn: Turn) -> str:
    ts = turn.said_at.strftime("%Y-%m-%d %H:%M")
    return f"[{ts}] {turn.speaker}: {turn.text}"


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class MemorySystem(Protocol):
    """Unified interface for all baselines and Echo."""

    name: str

    def ingest(self, user_id: str, turns: list[Turn]) -> None: ...

    def retrieve_context(self, user_id: str, query: str, limit: int = 8) -> str: ...

    def answer(
        self,
        user_id: str,
        query: str,
        llm: LLMClient,
        limit: int = 8,
    ) -> tuple[str, int]: ...


class _BaseTurnSystem:
    name: str = "base"

    def __init__(self) -> None:
        self._turns: dict[str, list[Turn]] = {}

    def ingest(self, user_id: str, turns: list[Turn]) -> None:
        self._turns[user_id] = list(turns)

    def retrieve_context(self, user_id: str, query: str, limit: int = 8) -> str:
        raise NotImplementedError

    def answer(
        self,
        user_id: str,
        query: str,
        llm: LLMClient,
        limit: int = 8,
    ) -> tuple[str, int]:
        context = self.retrieve_context(user_id, query, limit=limit)
        prompt = ANSWER_PROMPT.format(context=context or "(none)", question=query)
        return llm.complete(prompt).strip(), estimate_tokens(prompt)


class NoMemoryBaseline(_BaseTurnSystem):
    name = "no_memory"

    def retrieve_context(self, user_id: str, query: str, limit: int = 8) -> str:
        return ""


class LastNBaseline(_BaseTurnSystem):
    name = "last_n"

    def __init__(self, n: int = 10) -> None:
        super().__init__()
        self.n = n

    def retrieve_context(self, user_id: str, query: str, limit: int = 8) -> str:
        turns = self._turns.get(user_id, [])
        return "\n".join(_format_turn(t) for t in turns[-self.n :])


class FullHistoryBaseline(_BaseTurnSystem):
    name = "full_history"

    def retrieve_context(self, user_id: str, query: str, limit: int = 8) -> str:
        turns = self._turns.get(user_id, [])
        return "\n".join(_format_turn(t) for t in turns)


class KeywordBaseline(_BaseTurnSystem):
    name = "keyword"

    def retrieve_context(self, user_id: str, query: str, limit: int = 8) -> str:
        turns = self._turns.get(user_id, [])
        q_tokens = _tokenize(query)
        if not q_tokens:
            return ""
        scored: list[tuple[int, int, Turn]] = []
        for idx, t in enumerate(turns):
            overlap = len(q_tokens & _tokenize(t.text))
            if overlap > 0:
                scored.append((overlap, idx, t))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top = [item[2] for item in scored[:limit]]
        return "\n".join(_format_turn(t) for t in top)


class VectorBaseline(_BaseTurnSystem):
    name = "vector"

    def __init__(self, embedder: Embedder | None = None) -> None:
        super().__init__()
        self.embedder: Embedder = embedder or HashEmbedder()
        self._vecs: dict[str, np.ndarray] = {}

    def ingest(self, user_id: str, turns: list[Turn]) -> None:
        super().ingest(user_id, turns)
        if not turns:
            self._vecs[user_id] = np.empty((0, self.embedder.dim), dtype=np.float32)
            return
        mat = np.array(
            [self.embedder.embed(_format_turn(t)) for t in turns],
            dtype=np.float32,
        )
        self._vecs[user_id] = mat

    def retrieve_context(self, user_id: str, query: str, limit: int = 8) -> str:
        turns = self._turns.get(user_id, [])
        mat = self._vecs.get(user_id)
        if not turns or mat is None or len(mat) == 0:
            return ""
        q_vec = np.array(self.embedder.embed(query), dtype=np.float32)
        scores = mat @ q_vec
        top_idx = np.argsort(scores)[::-1][:limit]
        return "\n".join(_format_turn(turns[int(i)]) for i in top_idx)


class EchoMemorySystem:
    """Adapter wrapping echo.Memory for evaluation."""

    name = "echo"

    def __init__(
        self,
        llm: LLMClient,
        embedder: Embedder | None = None,
        db_path: str | Path = ":memory:",
    ) -> None:
        self.llm = llm
        self.mem = Memory(path=db_path, llm=llm, embedder=embedder)

    def ingest(self, user_id: str, turns: list[Turn]) -> None:
        for idx, turn in enumerate(turns):
            dedupe = turn.dia_id or f"{user_id}:{idx}:{turn.said_at.isoformat()}"
            self.mem.add(
                user_id=user_id,
                text=f"{turn.speaker}: {turn.text}",
                at=turn.said_at,
                role=SourceType.USER,
                dedupe_key=dedupe,
            )

    def retrieve_context(self, user_id: str, query: str, limit: int = 8) -> str:
        results = self.mem.search(user_id=user_id, query=query, limit=limit)
        lines: list[str] = []
        for item in results:
            f = item.fact
            vf = f.valid_from.strftime("%Y-%m-%d")
            vt = f.valid_to.strftime("%Y-%m-%d") if f.valid_to else "now"
            quote = item.sources[0][1] if item.sources else ""
            line = f"- {f.subject} {f.predicate}: {f.value} (valid {vf}..{vt})"
            if quote:
                line += f' [source: "{quote}"]'
            lines.append(line)
        return "\n".join(lines)

    def answer(
        self,
        user_id: str,
        query: str,
        llm: LLMClient,
        limit: int = 8,
    ) -> tuple[str, int]:
        context = self.retrieve_context(user_id, query, limit=limit)
        prompt = ANSWER_PROMPT.format(context=context or "(none)", question=query)
        return llm.complete(prompt).strip(), estimate_tokens(prompt)

    def close(self) -> None:
        self.mem.close()
