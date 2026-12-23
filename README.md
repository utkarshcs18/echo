# Echo

Echo is a small, open-source long-term memory library for chat assistants. It stores what a user said, knows when a fact stopped being true, and can show why it believes it.

> **Status:** early development. The API below is the planned design and may change.

## The problem

You tell a chatbot you live in Delhi. Months later you say you moved to Pune. Many simple memory setups now hold both facts and may pick the wrong one.

LedgerMem closes the old fact and adds the new one, keeping the history.

| City | Valid from | Valid to | Status |
| --- | --- | --- | --- |
| Delhi | Jan 2026 | Jun 2026 | superseded |
| Pune | Jun 2026 | now | active |

## Planned features

- [ ] Fact extraction from conversations
- [ ] Updates, corrections, temporary facts and contradictions
- [ ] Two timelines: when something was true and when it was recorded
- [ ] `why()` to trace every fact to its source messages
- [ ] Hybrid retrieval (keyword, vector and reranking)
- [ ] Trust levels to reduce memory poisoning
- [ ] Deletion that is verified by tests
- [ ] MCP server and memory timeline viewer

## Planned usage

```python
from ledgermem import Memory

mem = Memory(path="memory.db", llm=my_llm)

mem.add(user_id="u1", text="I live in Delhi", at="2026-01-10")
mem.add(user_id="u1", text="I moved to Pune", at="2026-06-05")

mem.search(user_id="u1", query="Where do I live?")
mem.search(user_id="u1", query="Where did I live?", as_of="2026-03-01")
mem.history(user_id="u1", predicate="lives_in")
```

## How it works

```mermaid
flowchart LR
    A[Message] --> B[Save raw event]
    B --> C[Extract facts]
    C --> D[Safety checks]
    D --> E[Resolve against ledger]
    E --> F[(SQLite)]
    Q[Question] --> R[Hybrid search + time filter]
    F --> R
    R --> S[Context with sources]
```

## Evaluation

No results yet. Echo will be tested on [LoCoMo](https://github.com/snap-research/locomo) and [LongMemEval](https://github.com/xiaowu0162/LongMemEval).

| System | Accuracy | Tokens per query | p95 latency |
| --- | --- | --- | --- |
| Full history | – | – | – |
| Plain vector search | – | – | – |
| Echo | – | – | – |

The same answer model and judge will be used for every system. Raw outputs and failure cases will be published.
