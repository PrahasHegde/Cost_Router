from app.config import settings
from app.infra import db
from app.infra.vector_store import vector_store

QUESTION = "How many vacation days do full-time employees receive?"
PARAPHRASE = "Full-time employees receive how many vacation days?"


def ask(client, query=QUESTION, **extra):
    response = client.post("/v1/query", json={"query": query, **extra})
    assert response.status_code == 200, response.text
    return response.json()


def test_paraphrase_is_served_from_cache(indexed, models):
    first, second = ask(indexed), ask(indexed, PARAPHRASE)
    assert (first["route"], second["route"]) == ("small", "cache")
    assert second["answer"] == first["answer"]
    assert second["sources"] == first["sources"]
    assert second["estimated_cost"] == 0 and second["cost_saved"] > 0
    assert models.calls == ["small"]


def test_different_number_is_not_a_hit(indexed):
    ask(indexed, "How many vacation days did employees receive in 2024?")
    second = ask(indexed, "How many vacation days did employees receive in 2025?")
    assert not second["cache_hit"]


def test_use_cache_false_neither_reads_nor_writes(indexed):
    ask(indexed, use_cache=False)
    assert not ask(indexed)["cache_hit"]
    assert not ask(indexed, use_cache=False)["cache_hit"]


def test_document_change_invalidates(indexed):
    ask(indexed)
    indexed.post(
        "/v1/documents", json={"name": "v.txt", "text": "Employees receive 30 days vacation."}
    )
    assert not ask(indexed)["cache_hit"]


def test_answer_from_before_a_document_change_is_never_served(indexed, models, monkeypatch):
    """The document changes while the model is still generating."""
    original = models.generate

    def slow_generate(*args):
        result = original(*args)
        db.bump_knowledge_revision("default")
        return result

    monkeypatch.setattr("app.infra.providers.provider.generate", slow_generate)
    ask(indexed)
    assert not ask(indexed)["cache_hit"]


def test_expired_entries_are_not_served(indexed, monkeypatch):
    monkeypatch.setattr(settings, "cache_ttl_seconds", -1)
    ask(indexed)
    assert not ask(indexed)["cache_hit"]
    vector_store.purge_expired()
    assert vector_store.client.count(vector_store.cache).count == 0


def test_bad_answers_are_not_cached(indexed, models):
    models.small = models.large = "Employees receive 99 days."
    ask(indexed)
    assert not ask(indexed)["cache_hit"]


def test_negative_feedback_evicts(indexed):
    ask(indexed)
    hit = ask(indexed)
    assert hit["cache_hit"]
    body = {"request_id": hit["request_id"], "cache_correct": False}
    assert indexed.post("/feedback", json=body).json()["evicted_from_cache"]
    assert not ask(indexed)["cache_hit"]


def test_judge_decides_about_similar_but_not_about_equal_questions(
    indexed, models, monkeypatch
):
    monkeypatch.setattr(settings, "cache_judge", "large")
    ask(indexed)
    models.calls.clear()

    assert ask(indexed, QUESTION.upper())["cache_hit"]
    assert models.calls == []  # same words: nothing to judge

    models.large = "YES"
    accepted = ask(indexed, PARAPHRASE)
    assert accepted["cache_hit"] and accepted["estimated_cost"] > 0
    assert models.calls == ["large"]

    models.large = "NO"
    rejected = ask(indexed, PARAPHRASE)
    assert not rejected["cache_hit"]
    assert models.calls == ["large", "large", "small"]


def test_judge_outage_is_a_cache_miss(indexed, models, monkeypatch):
    ask(indexed)
    monkeypatch.setattr(settings, "cache_judge", "large")
    models.large = None
    assert ask(indexed, PARAPHRASE)["route"] == "small"
