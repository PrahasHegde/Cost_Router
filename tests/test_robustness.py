"""Concurrency and partial failures."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.config import settings
from app.infra import db
from app.infra.providers import (
    ModelProvider,
    ProviderError,
    RateLimitedError,
    provider,
)
from app.infra.vector_store import vector_store
from app.knowledge import ingest
from app.main import app
from tests.test_cache import QUESTION, ask


def parallel(function, arguments):
    with ThreadPoolExecutor(len(arguments)) as pool:
        return list(pool.map(function, arguments))


def test_concurrent_uploads_of_one_document_keep_exactly_one_version(client, monkeypatch):
    """Two writers used to delete each other's chunks."""
    barrier = threading.Barrier(2, timeout=0.3)
    original = vector_store.client.upsert

    def upsert(*args, **kwargs):
        result = original(*args, **kwargs)
        try:
            barrier.wait()  # both have written before either one deletes
        except threading.BrokenBarrierError:
            pass
        return result

    # A Qdrant server has no such lock; embedded mode would hide the race.
    monkeypatch.setattr(vector_store, "_lock", nullcontext())
    monkeypatch.setattr(vector_store.client, "upsert", upsert)
    texts = ["The office opens early.", "The office opens late."]
    parallel(lambda text: ingest.index_document("default", "a.txt", text), texts)
    assert client.get("/v1/documents").json() == [{"document": "a.txt", "chunks": 1}]


def test_retry_after_a_failed_update_still_invalidates_the_cache(indexed, monkeypatch):
    """The retry used to be skipped as "unchanged", leaving stale answers."""
    ask(indexed)

    def fail(tenant_id):
        raise RuntimeError("database restarted")

    body = {"name": "v.txt", "text": "Full-time employees receive 30 vacation days."}
    with monkeypatch.context() as patch:
        patch.setattr(ingest, "bump_knowledge_revision", fail)
        with pytest.raises(RuntimeError):
            indexed.post("/v1/documents", json=body)
    assert indexed.post("/v1/documents", json=body).json()["status"] != "unchanged"
    assert not ask(indexed)["cache_hit"]


def test_identical_concurrent_questions_generate_once(indexed, models, monkeypatch):
    original = models.generate

    def slow(*args):
        time.sleep(0.2)
        return original(*args)

    monkeypatch.setattr(provider, "generate", slow)
    results = parallel(lambda _: ask(indexed), range(6))
    assert models.calls == ["small"]
    assert len({r["answer"] for r in results}) == 1
    assert sum(r["cache_hit"] for r in results) == 5


def test_waiters_are_not_stuck_when_the_first_request_fails(indexed, models):
    models.small = models.large = None
    codes = parallel(
        lambda _: indexed.post("/v1/query", json={"query": QUESTION}).status_code, range(4)
    )
    assert codes == [503] * 4


def test_many_different_questions_at_once(indexed):
    questions = [f"How many vacation days in case {i}?" for i in range(30)]
    results = parallel(lambda q: ask(indexed, q), questions)
    assert len({r["request_id"] for r in results}) == 30
    assert db.usage_stats("default", 1)["totals"]["requests"] == 30


@pytest.mark.parametrize("query", ["???", "🙂", "' OR 1=1 --", "\u0000", "a" * 8000])
def test_odd_input_never_crashes(indexed, query):
    assert indexed.post("/v1/query", json={"query": query}).status_code in (200, 422)
    assert indexed.get("/v1/stats").status_code == 200


def test_transient_backend_errors_are_retried(monkeypatch):
    replies = [httpx.Response(503), httpx.Response(200, json={"ok": True})]
    transport = httpx.MockTransport(lambda request: replies.pop(0))
    model = ModelProvider()
    model.http = httpx.Client(transport=transport)
    monkeypatch.setattr("app.infra.providers.RETRY_DELAYS", (0, 0))
    assert model._post("http://model/x", {}) == {"ok": True}

    replies[:] = [httpx.Response(400, text="bad")]  # not retried
    with pytest.raises(ProviderError, match="400"):
        model._post("http://model/x", {})


def test_repeated_questions_are_embedded_once(monkeypatch):
    model, calls = ModelProvider(), []
    monkeypatch.setattr(model, "embed", lambda t: calls.append(t) or [[1.0, 2.0]])
    assert model.embed_query("q") == model.embed_query("q") == [1.0, 2.0]
    assert len(calls) == 1


def test_groq_request_format(monkeypatch):
    """gpt-oss needs room to think, and Groq rejects unknown parameters."""
    seen = []

    def reply(request):
        seen.append(json.loads(request.content))
        choice = {"message": {"content": "25 days."}, "finish_reason": "stop"}
        usage = {"prompt_tokens": 90, "completion_tokens": 40}
        return httpx.Response(200, json={"choices": [choice], "usage": usage})

    model = ModelProvider()
    model.http = httpx.Client(transport=httpx.MockTransport(reply))
    monkeypatch.setattr(settings, "small_provider", "groq")
    monkeypatch.setattr(settings, "small_model", "openai/gpt-oss-20b")
    result = model.generate("small", "system", "user", max_tokens=3)
    assert (result.answer, result.input_tokens, result.output_tokens) == ("25 days.", 90, 40)
    assert seen[0]["max_completion_tokens"] > 500
    assert seen[0]["reasoning_effort"] == "low"
    assert "logprobs" not in seen[0]


def test_long_rate_limits_are_reported_at_once(monkeypatch):
    calls = []

    def reply(request):
        calls.append(1)
        return httpx.Response(429, headers={"retry-after": "864"})

    model = ModelProvider()
    model.http = httpx.Client(transport=httpx.MockTransport(reply))
    with pytest.raises(RateLimitedError) as caught:
        model._post("http://model/x", {})
    assert caught.value.retry_after == 864
    assert len(calls) == 1


def test_rate_limit_message_tells_the_user_when_to_retry(indexed, monkeypatch):
    def limited(*args, **kwargs):
        raise RateLimitedError("limited", 864)

    monkeypatch.setattr("app.infra.providers.provider.generate", limited)
    body = {"query": "Why is the sky blue?", "mode": "auto"}
    response = indexed.post("/v1/query", json=body)
    assert response.status_code == 503
    assert response.headers["retry-after"] == "864"
    assert "14 minutes" in response.json()["detail"]


def test_dropped_connections_are_retried(monkeypatch):
    calls = []

    def reply(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadError("connection reset")
        return httpx.Response(200, json={"ok": True})

    model = ModelProvider()
    model.http = httpx.Client(transport=httpx.MockTransport(reply))
    monkeypatch.setattr("app.infra.providers.RETRY_DELAYS", (0, 0))
    assert model._post("http://model/x", {}) == {"ok": True}


def test_app_starts_without_storage_and_recovers(models, monkeypatch):
    """An outage during start-up used to need a restart."""
    down = OperationalError("connect", {}, Exception("database is down"))

    def fail():
        raise down

    with monkeypatch.context() as outage:
        outage.setattr(db, "init_db", fail)
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/v1/documents").status_code == 503
            outage.undo()
            assert client.get("/v1/documents").status_code == 200


def test_rate_limit_counts_every_parallel_request(client):
    counts = parallel(lambda _: db.count_request("burst", 60)[0], range(20))
    assert sorted(counts) == list(range(1, 21))


def test_rate_limit_window_ends(client):
    assert [db.count_request("short", 60)[0] for _ in range(3)] == [1, 2, 3]
    count, seconds_left = db.count_request("short", 0)  # the window has passed
    assert (count, seconds_left) == (1, 0)


def test_expired_answers_are_deleted_when_new_ones_are_stored(indexed, monkeypatch):
    purged = []
    monkeypatch.setattr("app.pipeline.cache._last_purge", float("-inf"))
    monkeypatch.setattr(vector_store, "purge_expired", lambda: purged.append(1))
    ask(indexed)
    ask(indexed, "What do full-time employees receive per calendar year?")
    assert purged == [1]
