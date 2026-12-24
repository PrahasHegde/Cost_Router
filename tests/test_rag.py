import pytest
from sqlalchemy import inspect, text

from app.config import Settings, settings
from app.infra import db
from app.infra.providers import ModelProvider
from app.knowledge.chunking import chunk_text
from tests.conftest import VACATION
from tests.test_cache import QUESTION, ask

ADMIN = "test-admin-key-123456"


# --- Ingestion -----------------------------------------------------------
def test_chunks_cover_everything_on_word_boundaries():
    words = [f"word{i}" for i in range(500)]
    chunks = chunk_text(" ".join(words), size=200, overlap=40)
    assert all(len(c) <= 200 for c in chunks)
    seen = [w for c in chunks for w in c.split()]
    assert set(seen) == set(words)


def test_chunking_text_without_spaces_terminates():
    assert "".join(chunk_text("x" * 1000, 100, 0)) == "x" * 1000


def test_every_chunk_is_indexed_and_reingestion_is_idempotent(client):
    long_text = " ".join(f"Sentence number {i} about topic{i}." for i in range(200))
    body = {"name": "long.txt", "text": long_text}
    created = client.post("/v1/documents", json=body).json()
    assert created["status"] == "created" and created["chunks"] > 5
    assert client.post("/v1/documents", json=body).json()["status"] == "unchanged"
    body["text"] = "Short now."
    assert client.post("/v1/documents", json=body).json()["status"] == "updated"
    assert client.get("/v1/documents").json() == [{"document": "long.txt", "chunks": 1}]


def test_blank_document_is_rejected(client):
    response = client.post("/v1/documents", json={"name": "a.txt", "text": "  \n "})
    assert response.status_code == 422


def test_delete_document(indexed):
    assert indexed.delete("/v1/documents/v.txt").status_code == 200
    assert indexed.delete("/v1/documents/v.txt").status_code == 404
    assert ask(indexed)["route"] == "none"


# --- Pipeline ------------------------------------------------------------
def test_model_receives_the_document_text(indexed, models):
    ask(indexed)
    assert VACATION in models.prompts[0]


def test_irrelevant_question_skips_the_models(indexed, models):
    response = ask(indexed, "Who won the football championship?")
    assert response["route"] == "none" and models.calls == []


def test_hallucinated_number_escalates(indexed, models):
    models.small = "Employees receive 40 days."
    response = ask(indexed)
    assert response["route"] == "large" and response["escalated"]
    assert response["answer"] == models.large
    assert models.calls == ["small", "large"]
    # Both attempts were paid for, so this costs more than large alone.
    assert response["cost_saved"] < 0


def test_truncated_answers_escalate_and_are_not_cached(indexed, models):
    models.truncated = True
    response = ask(indexed)
    assert response["escalated"] and response["cache_entry_id"] is None


def test_provider_reads_both_api_formats(monkeypatch):
    replies = {
        "chat": {
            "message": {"content": "<think>hm</think> Hi"},
            "prompt_eval_count": 5, "eval_count": 2, "done_reason": "length",
        },
        "completions": {
            "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        },
    }
    model = ModelProvider()
    monkeypatch.setattr(model, "_post", lambda url, *_: replies[url.rsplit("/", 1)[1]])
    monkeypatch.setattr(settings, "small_provider", "ollama")
    monkeypatch.setattr(settings, "large_provider", "openai")
    small, large = model.generate("small", "s", "u"), model.generate("large", "s", "u")
    assert (small.answer, small.input_tokens, small.truncated) == ("Hi", 5, True)
    assert (large.answer, large.output_tokens, large.truncated) == ("Hi", 2, False)


def test_outage_falls_back_to_the_other_model(indexed, models):
    models.small = None
    assert ask(indexed)["route"] == "large"


def test_total_outage_is_a_503(indexed, models):
    models.small = models.large = None
    response = indexed.post("/v1/query", json={"query": QUESTION})
    assert response.status_code == 503


def test_budget_keeps_requests_on_small(indexed, models):
    query = "Compare vacation days for full-time employees versus others and explain"
    assert ask(indexed, query, use_cache=False)["route"] == "large"
    indexed.put("/v1/admin/tenants/default/budget", json={"daily_budget": 0.0000001})
    models.small = "Employees receive 40 days."  # would normally escalate
    limited = ask(indexed, query, use_cache=False)
    assert limited["route"] == "small"
    assert limited["router_reason"] == "budget_exhausted"


def test_answer_survives_a_logging_failure(indexed, monkeypatch):
    def fail(row):
        raise RuntimeError("disk full")

    monkeypatch.setattr(db, "record_request", fail)
    assert ask(indexed)["answer"]


# --- Tenancy and security ------------------------------------------------
def test_tenants_are_isolated(indexed, models):
    assert ask(indexed)["route"] == "small"
    other = ask(indexed, tenant_id="other")
    assert other["route"] == "none" and other["sources"] == []


@pytest.fixture
def secured(client, monkeypatch):
    monkeypatch.setattr(settings, "admin_api_key", ADMIN)
    return client


def test_api_keys(secured):
    admin = {"X-API-Key": ADMIN}
    assert secured.get("/v1/documents").status_code == 401
    assert secured.get("/v1/documents", headers={"X-API-Key": "x"}).status_code == 401
    assert secured.get("/health").status_code == 200

    body = {"tenant_id": "acme", "name": "ci"}
    created = secured.post("/v1/admin/keys", json=body, headers=admin).json()
    key = {"Authorization": f"Bearer {created['api_key']}"}
    assert secured.get("/v1/documents", headers=key).status_code == 200
    assert secured.get("/v1/documents?tenant_id=other", headers=key).status_code == 403
    assert secured.get("/v1/admin/keys", headers=key).status_code == 403
    assert secured.post("/admin/ingest", headers=key).status_code == 403

    listed = secured.get("/v1/admin/keys", headers=admin)
    assert created["api_key"] not in listed.text and "hash" not in listed.text

    path = f"/v1/admin/keys/{created['key_id']}"
    assert secured.delete(path, headers=admin).status_code == 200
    assert secured.get("/v1/documents", headers=key).status_code == 401


def test_feedback_is_limited_to_the_own_tenant(indexed):
    request_id = ask(indexed)["request_id"]
    body = {"request_id": request_id, "correct": False, "tenant_id": "other"}
    assert indexed.post("/v1/feedback", json=body).status_code == 404


def test_rate_limit(indexed, monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_per_minute", 2)
    body = {"query": QUESTION, "tenant_id": "limited"}
    codes = [indexed.post("/v1/query", json=body).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_production_requires_an_admin_key():
    with pytest.raises(ValueError, match="ADMIN_API_KEY"):
        Settings(environment="production", admin_api_key="")


# --- Reporting -----------------------------------------------------------
def test_stats(indexed):
    ask(indexed)
    hit = ask(indexed)
    indexed.post("/v1/feedback", json={"request_id": hit["request_id"], "correct": True})
    stats = indexed.get("/v1/stats?days=7").json()
    assert stats["totals"]["requests"] == 2
    assert stats["totals"]["cache_hits"] == 1
    assert stats["totals"]["feedback_good"] == 1
    assert stats["totals"]["cost_saved"] > 0
    assert len(stats["daily"]) == 7
    assert stats["daily"][-1]["routes"] == {"small": 1, "cache": 1}
    assert stats["latency"]["cache"]["p95_ms"] > 0
    assert len(stats["recent"]) == 2


def test_dashboard_and_metrics(client):
    info = client.get("/v1/info").json()
    assert info["models"]["small"]["name"] == settings.small_model
    assert "test-key" not in str(info)
    assert "rag_requests_total" in client.get("/metrics").text


def test_first_release_database_is_upgraded(client):
    """A phase 1 table gains the new columns and keeps its rows."""
    old = [c for c in db.requests_table.columns if c.name in {
        "request_id", "created_at", "tenant_id", "query", "cache_hit", "route",
        "latency_ms", "knowledge_version", "prompt_version",
    }]
    db.metadata.drop_all(db.engine)
    columns = ", ".join(f"{c.name} {c.type.compile(db.engine.dialect)}" for c in old)
    with db.engine.begin() as connection:
        connection.execute(text(f"CREATE TABLE requests ({columns})"))
        connection.execute(
            text(
                "INSERT INTO requests VALUES ('r1', CURRENT_TIMESTAMP, 'default', 'q',"
                " TRUE, 'cache', 1.0, 'v1', 'v1')"
            )
        )
    db.init_db()
    db.init_db()  # repeatable
    names = {c["name"] for c in inspect(db.engine).get_columns("requests")}
    assert names == {c.name for c in db.requests_table.columns}
    assert db.usage_stats("default", 7)["totals"]["cost_saved"] == 0
    assert db.get_request("r1", "default")["query"] == "q"
