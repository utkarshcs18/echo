import json

from echo import FactStatus, FakeLLM, Memory


def _facts_json(*facts: dict) -> str:
    return json.dumps({"facts": list(facts)})


def test_bitemporal_move_search_and_history(tmp_path):
    llm = FakeLLM(
        {
            "I live in Delhi": _facts_json(
                {
                    "subject": "user",
                    "predicate": "lives_in",
                    "value": "Delhi",
                    "kind": "new",
                    "quote": "I live in Delhi",
                }
            ),
            "I moved to Pune": _facts_json(
                {
                    "subject": "user",
                    "predicate": "lives_in",
                    "value": "Pune",
                    "kind": "change",
                    "quote": "I moved to Pune",
                }
            ),
        }
    )

    with Memory(path=tmp_path / "memory.db", llm=llm) as mem:
        mem.add(user_id="u1", text="I live in Delhi", at="2026-01-10")
        mem.add(user_id="u1", text="I moved to Pune", at="2026-06-05")

        current = mem.search(user_id="u1", query="Where do I live?")
        assert len(current) == 1
        assert current[0].fact.value == "Pune"

        past = mem.search(user_id="u1", query="Where did I live?", as_of="2026-03-01")
        assert len(past) == 1
        assert past[0].fact.value == "Delhi"

        hist = mem.history(user_id="u1", predicate="lives_in")
        assert [(f.value, f.status) for f in hist] == [
            ("Delhi", FactStatus.SUPERSEDED),
            ("Pune", FactStatus.ACTIVE),
        ]

        trace = mem.why(hist[1].id)
        assert trace is not None
        assert trace["fact"].value == "Pune"
        assert trace["sources"][0]["quote"] == "I moved to Pune"
        assert trace["sources"][0]["event"].text == "I moved to Pune"


def test_dedupe_and_add_source():
    llm = FakeLLM(
        {
            "tea": _facts_json(
                {
                    "subject": "user",
                    "predicate": "likes",
                    "value": "green tea",
                    "kind": "new",
                    "quote": "I love green tea",
                }
            )
        }
    )

    with Memory(llm=llm) as mem:
        f1 = mem.add(user_id="u1", text="I love green tea", at="2026-01-01", dedupe_key="m1")
        assert len(f1) == 1
        # Duplicate dedupe_key is a no-op
        f_dup = mem.add(user_id="u1", text="I love green tea", at="2026-01-01", dedupe_key="m1")
        assert f_dup == []

        # New message with same fact adds a second provenance source
        mem.add(user_id="u1", text="Still drinking green tea", at="2026-02-01", dedupe_key="m2")
        hist = mem.history(user_id="u1", predicate="likes")
        assert len(hist) == 1
        trace = mem.why(hist[0].id)
        assert len(trace["sources"]) == 2


def test_correction_temporary_and_retraction():
    llm = FakeLLM(
        {
            "birthday is May 5": _facts_json(
                {
                    "subject": "user",
                    "predicate": "birthday",
                    "value": "May 5",
                    "kind": "new",
                    "quote": "My birthday is May 5",
                }
            ),
            "Actually my birthday is May 15": _facts_json(
                {
                    "subject": "user",
                    "predicate": "birthday",
                    "value": "May 15",
                    "kind": "correction",
                    "quote": "Actually my birthday is May 15",
                }
            ),
            "Forget that I am staying in Goa": _facts_json(
                {
                    "subject": "user",
                    "predicate": "staying_in",
                    "value": "Goa",
                    "kind": "retraction",
                    "quote": "Forget that I am staying in Goa",
                }
            ),
            "staying in Goa": _facts_json(
                {
                    "subject": "user",
                    "predicate": "staying_in",
                    "value": "Goa",
                    "kind": "temporary",
                    "time_phrase": "for 2 weeks",
                    "quote": "staying in Goa for 2 weeks",
                }
            ),
        }
    )

    with Memory(llm=llm) as mem:
        mem.add(user_id="u1", text="My birthday is May 5", at="2026-01-01")
        mem.add(user_id="u1", text="Actually my birthday is May 15", at="2026-01-02")

        bday = mem.search(user_id="u1", query="birthday")
        assert [r.fact.value for r in bday] == ["May 15"]
        # Correction invalidated the wrong fact on the recording timeline
        old_as_of = mem.search(user_id="u1", query="birthday", as_of="2026-01-03")
        assert [r.fact.value for r in old_as_of] == ["May 15"]

        mem.add(user_id="u1", text="I am staying in Goa for 2 weeks", at="2026-04-01")
        during = mem.search(user_id="u1", query="staying in Goa", as_of="2026-04-10")
        assert during[0].fact.value == "Goa"
        after = mem.search(user_id="u1", query="staying in Goa", as_of="2026-04-20")
        assert "Goa" not in [r.fact.value for r in after]

        mem.add(user_id="u1", text="Forget that I am staying in Goa", at="2026-04-05")
        retracted = mem.search(user_id="u1", query="staying in Goa", as_of="2026-04-10")
        assert "Goa" not in [r.fact.value for r in retracted]


def test_verified_forget():
    llm = FakeLLM(
        {
            "Delhi": _facts_json(
                {
                    "subject": "user",
                    "predicate": "lives_in",
                    "value": "Delhi",
                    "kind": "new",
                    "quote": "I live in Delhi",
                }
            )
        }
    )

    with Memory(llm=llm) as mem:
        mem.add(user_id="u1", text="I live in Delhi", at="2026-01-10")
        res = mem.forget(user_id="u1")
        assert res["deleted_facts"] == 1
        assert res["deleted_events"] == 1
        assert mem.history(user_id="u1") == []
        assert mem.search(user_id="u1", query="Delhi") == []
        assert mem.conn.execute("SELECT COUNT(*) FROM facts_fts").fetchone()[0] == 0
        assert mem.conn.execute("SELECT COUNT(*) FROM facts_vec").fetchone()[0] == 0
        assert mem.conn.execute("SELECT COUNT(*) FROM fact_sources").fetchone()[0] == 0
