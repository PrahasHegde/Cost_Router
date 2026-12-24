"""Tests run without Ollama, Qdrant or PostgreSQL.

Storage is real but embedded. Only the models are faked: embeddings are
hashed bags of words, so similar wording really does yield similar vectors.
"""

import os
import tempfile
import zlib
from pathlib import Path

_dir = tempfile.mkdtemp()
os.environ.update(
    QDRANT_URL=":memory:",
    # CI sets TEST_POSTGRES_URL to run the same tests against PostgreSQL.
    POSTGRES_URL=os.environ.get("TEST_POSTGRES_URL")
    or f"sqlite:///{Path(_dir, 'test.sqlite').as_posix()}",
    ENVIRONMENT="development",
    ADMIN_API_KEY="",
    VERIFIER_MODEL_PATH="",
    CACHE_JUDGE="off",
    # Never the real key from .env: no test may reach a paid API.
    GROQ_API_KEY="test-key",
    EMBEDDING_DIMENSION="256",
    CACHE_SIMILARITY_THRESHOLD="0.9",
    RETRIEVAL_MIN_SCORE="0.2",
    QUERY_INSTRUCTION="",
    ANSWER_MODE="documents",
    WEB_SEARCH="off",
    BACKUP_MODEL="",
    TAVILY_API_KEY="",
    RATE_LIMIT_PER_MINUTE="0",
)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.config import settings  # noqa: E402
from app.infra import db  # noqa: E402
from app.infra.providers import Generation, ProviderError, provider  # noqa: E402
from app.infra.vector_store import vector_store  # noqa: E402
from app.main import app  # noqa: E402
from app.pipeline.quality import content_terms  # noqa: E402

VACATION = "Full-time employees receive 25 days of paid vacation per calendar year."


def fake_embed(texts):
    vectors = []
    for text in texts:
        vector = [0.0] * settings.embedding_dimension
        vector[0] = 0.01  # never a zero vector
        for term in content_terms(text):
            vector[zlib.crc32(term.encode()) % len(vector)] += 1.0
        vectors.append(vector)
    return vectors


class FakeModels:
    """Scripted replies per tier. Set a reply to None to simulate an outage."""

    def __init__(self):
        self.small = "Full-time employees receive 25 days of paid vacation."
        self.large = "They receive 25 days of paid vacation per calendar year."
        self.truncated = False
        self.logprobs = ()  # without them, rules decide about escalation
        self.calls = []
        self.prompts = []

    def generate(self, tier, system, user, max_tokens=None):
        self.calls.append(tier)
        self.prompts.append(user)
        answer = getattr(self, tier)
        if answer is None:
            raise ProviderError("model is down")
        name = f"fake-{tier}"
        return Generation(answer, 1000, 100, name, tier, self.truncated, self.logprobs)


@pytest.fixture
def models(monkeypatch):
    fake = FakeModels()
    provider._embeddings.clear()
    monkeypatch.setattr(provider, "embed", fake_embed)
    monkeypatch.setattr(provider, "generate", fake.generate)
    return fake


@pytest.fixture
def client(models):
    db.metadata.drop_all(db.engine)
    for name in (vector_store.documents, vector_store.cache):
        vector_store.client.delete_collection(name)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def indexed(client):
    """A client whose default tenant already has one document."""
    response = client.post("/v1/documents", json={"name": "v.txt", "text": VACATION})
    assert response.status_code == 200
    return client
