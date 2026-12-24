"""What happens when models reach their provider's limit."""

import json

import httpx
import pytest

from app.config import settings
from app.infra import web as engine
from app.infra.providers import ModelProvider, RateLimitedError, provider
from tests.conftest import VACATION
from tests.test_cache import QUESTION, ask
from tests.test_web import LATEST, RESULT


def model_server(monkeypatch, limited: dict[str, int]):
    """A provider whose models answer, except `limited` ones (seconds to wait)."""
    calls = []

    def reply(request):
        name = json.loads(request.content)["model"]
        calls.append(name)
        if name in limited:
            return httpx.Response(429, headers={"retry-after": str(limited[name])})
        choice = {"message": {"content": f"from {name}"}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice]})

    for tier in ("small", "large", "backup"):
        monkeypatch.setattr(settings, f"{tier}_model", tier)
    models = ModelProvider()
    models.http = httpx.Client(transport=httpx.MockTransport(reply))
    return models, calls


def test_backup_takes_over_and_the_limit_is_remembered(monkeypatch):
    models, calls = model_server(monkeypatch, {"small": 864})
    for _ in range(2):
        result = models.generate("small", "system", "user")
        assert (result.answer, result.model, result.tier) == ("from backup", "backup", "small")
    assert calls == ["small", "backup", "backup"]


def test_model_is_used_again_after_its_limit(monkeypatch):
    limited = {"small": 864}
    models, _ = model_server(monkeypatch, limited)
    models.generate("small", "system", "user")
    limited.clear()
    models._limited = dict.fromkeys(models._limited, 0.0)  # the time has passed
    assert models.generate("small", "system", "user").model == "small"


def test_shortest_wait_is_reported(monkeypatch):
    models, _ = model_server(monkeypatch, {"small": 864, "backup": 100})
    with pytest.raises(RateLimitedError) as caught:
        models.generate("small", "system", "user")
    assert caught.value.retry_after == 100


def test_local_models_have_no_hosted_backup(monkeypatch):
    models, calls = model_server(monkeypatch, {"small": 864})
    monkeypatch.setattr(settings, "small_provider", "ollama")
    with pytest.raises(RateLimitedError):
        models.generate("small", "system", "user")
    assert calls == ["small"]


@pytest.fixture
def exhausted(indexed, monkeypatch):
    def limited(*_, **__):
        raise RateLimitedError("limited", 864)

    monkeypatch.setattr(provider, "generate", limited)
    return indexed


def test_passages_are_shown_when_no_model_is_left(exhausted):
    response = ask(exhausted, QUESTION)
    assert response["route"] == "none" and response["basis"] == "documents"
    assert VACATION in response["answer"] and response["sources"]
    assert response["cache_entry_id"] is None


@pytest.mark.parametrize("question", [LATEST, "Who invented the telephone?"])
def test_web_results_are_shown_when_no_model_is_left(exhausted, monkeypatch, question):
    monkeypatch.setattr(settings, "web_search", "auto")
    page = {**RESULT, "text": "# See [here](https://bad.example) <b>now</b>"}
    monkeypatch.setattr(engine, "search", lambda _: [page])
    response = ask(exhausted, question, mode="auto")
    assert response["basis"] == "web" and "[1]" in response["answer"]
    assert "[here](" not in response["answer"]  # shown as text, not as a link


def test_private_question_is_not_searched_without_a_model(exhausted, monkeypatch):
    monkeypatch.setattr(settings, "web_search", "auto")
    monkeypatch.setattr(engine, "search", lambda _: pytest.fail("searched"))
    body = {"query": "Who approves our parental leave?", "mode": "auto"}
    exhausted.delete("/v1/documents/v.txt")
    assert exhausted.post("/v1/query", json=body).status_code == 503
