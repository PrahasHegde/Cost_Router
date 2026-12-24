"""Concurrency and partial failures."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import httpx
import pytest

from app.infra import db
from app.infra.providers import ModelProvider, ProviderError, provider
from app.infra.vector_store import vector_store
from app.knowledge import ingest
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
