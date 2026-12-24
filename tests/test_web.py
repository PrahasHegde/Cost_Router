"""Answers from the web, and the reuse of what was found there."""

import time

import pytest

from app.config import Settings, settings
from app.infra import web as engine
from app.infra.providers import provider
from app.infra.vector_store import vector_store
from app.pipeline import web
from app.pipeline.generator import tidy_citations
from tests.test_cache import ask

LATEST = "What is the latest version of Python?"
RESULT = {
    "title": "Python releases",
    "url": "https://www.python.org/downloads/",
    "text": "The latest version of Python is 3.14.2, released in December.",
}
ANSWER = "The latest version of Python is 3.14.2 [1]."


@pytest.fixture
def searches(monkeypatch):
    """The web, always with the same result. Set `down` to make it fail."""

    class Searches(list):
        down = False

    made = Searches()

    def search(query):
        made.append(query)
        if made.down:
            raise engine.WebSearchError("refused")
        return [dict(RESULT)]

    monkeypatch.setattr(settings, "web_search", "auto")
    monkeypatch.setattr(engine, "search", search)
    return made


def test_timely_question_is_searched_at_once_and_cached(indexed, models, searches):
    models.small = ANSWER
    first = ask(indexed, LATEST, mode="auto")
    assert (first["answer"], first["basis"]) == (ANSWER, "web")
    assert first["sources"][0]["url"] == RESULT["url"] and first["searched_at"]
    assert models.calls == ["small"] and searches == [LATEST]

    again = ask(indexed, LATEST, mode="auto")
    assert (again["route"], again["basis"]) == ("cache", "web")
    assert again["sources"] == first["sources"]
    assert again["searched_at"] == first["searched_at"]
    assert models.calls == ["small"] and searches == [LATEST]


def test_model_can_ask_for_a_search(indexed, models, searches):
    replies = iter(["[WEB] python version", ANSWER])
    models.__class__.small = property(lambda _: next(replies), lambda *_: None)
    del models.__dict__["small"]
    try:
        response = ask(indexed, "Which Python should I install?", mode="auto")
    finally:
        del models.__class__.small
    assert response["basis"] == "web" and searches == ["python version"]
    assert not response["escalated"]
    assert response["input_tokens"] == 2000  # both calls are paid for


def test_stored_results_answer_a_related_question(indexed, models, searches):
    models.small = ANSWER
    ask(indexed, LATEST, mode="web")
    related = ask(indexed, "Which is the latest version of Python?", mode="auto")
    assert related["route"] == "small" and "stored_web_results" in related["router_reason"]
    assert len(searches) == 1


def test_unsuitable_stored_results_lead_to_a_new_search(indexed, models, searches):
    models.small = ANSWER
    ask(indexed, LATEST, mode="web")
    models.small = models.large = "I could not find a reliable answer on the web."
    response = ask(indexed, "Which is the latest version of Python?", mode="auto")
    assert len(searches) == 2
    assert response["basis"] == "none" and response["cache_entry_id"] is None


def test_failed_search_is_admitted_and_not_cached(indexed, models, searches):
    searches.down = True
    models.small = "[GENERAL] Probably 3.13, but this may be outdated."
    response = ask(indexed, LATEST, mode="auto")
    assert response["basis"] == "general" and response["cache_entry_id"] is None
    assert "web_unavailable" in response["router_reason"]
    body = {"query": LATEST, "mode": "web"}
    failed = indexed.post("/v1/query", json=body)
    assert failed.status_code == 503 and "web search" in failed.json()["detail"]


def test_documents_come_before_the_web(indexed, models, searches):
    models.small = "[DOCS] " + models.small
    question = "How many vacation days do full-time employees currently receive?"
    assert ask(indexed, question, mode="auto")["basis"] == "documents"
    assert ask(indexed, LATEST, mode="documents")["basis"] == "none"
    assert searches == []


def test_nothing_is_searched_when_switched_off(indexed, models, searches, monkeypatch):
    monkeypatch.setattr(settings, "web_search", "off")
    models.small = "[WEB] python version"
    ask(indexed, LATEST, mode="auto")
    assert indexed.post("/v1/query", json={"query": LATEST, "mode": "web"}).status_code == 503
    assert searches == [] and indexed.get("/v1/info").json()["web_search"] is False


def test_private_questions_are_not_searched_unasked():
    assert web.search_at_once(LATEST)
    assert not web.search_at_once("What is our current travel budget?")


def test_answers_expire_with_their_results(indexed, models, searches, monkeypatch):
    models.small = ANSWER
    entries = []
    monkeypatch.setattr(vector_store, "add_cache", lambda _, p: entries.append(p) or "id")
    ask(indexed, LATEST, mode="web")
    results, answer = entries
    assert results["expires_at"] == answer["expires_at"]
    assert answer["expires_at"] - time.time() > settings.web_live_ttl_seconds
    ask(indexed, "What is the weather in Lisbon today?", mode="web")
    assert entries[2]["expires_at"] - time.time() <= settings.web_live_ttl_seconds


def test_web_results_of_one_tenant_stay_there(indexed, models, searches):
    models.small = ANSWER
    ask(indexed, LATEST, mode="web")
    ask(indexed, LATEST, mode="web", tenant_id="other")
    assert len(searches) == 2


def test_unsupported_figure_from_the_web_escalates(indexed, models, searches):
    models.small, models.large = "It is 9.99 [1].", ANSWER
    assert ask(indexed, LATEST, mode="web")["escalated"]


@pytest.mark.parametrize(
    ("answer", "tidy"),
    [
        ("Spain won\u30101\u2020L3-L9\u3011.", "Spain won [1]."),
        ("Spain won [1][7].", "Spain won [1]."),
        ("See [1](https://example.com).", "See [1](https://example.com)."),
    ],
)
def test_citations_are_tidied(answer, tidy):
    assert tidy_citations(answer, 2) == tidy


class Reply:
    def __init__(self, results):
        self.results = results

    def raise_for_status(self):
        pass

    def json(self):
        return {"results": self.results}


def test_only_real_web_addresses_are_kept(monkeypatch):
    monkeypatch.setattr(settings, "web_search", "tavily")
    found = [
        {"title": "Good", "url": "https://example.com/a", "content": "Some   text"},
        {"title": "Relative", "url": "/go/v1/abc", "content": "Text"},
        {"title": "Script", "url": "javascript:alert(1)", "content": "Text"},
        {"title": "Empty", "url": "https://example.com/b", "content": None},
    ]
    monkeypatch.setattr(provider.http, "post", lambda *_, **__: Reply(found))
    good = {"title": "Good", "url": "https://example.com/a", "text": "Some text", "date": None}
    assert engine.search("x") == [good]
    monkeypatch.setattr(provider.http, "post", lambda *_, **__: Reply([]))
    with pytest.raises(engine.WebSearchError):
        engine.search("x")


def test_keyless_search_steps_in_for_tavily(monkeypatch):
    monkeypatch.setattr(settings, "web_search", "auto")
    monkeypatch.setattr(settings, "tavily_api_key", "test")
    monkeypatch.setattr(provider.http, "post", lambda *_, **__: Reply([]))
    found = [("Title", "https://example.com", "Text", "Wed, 12 Mar 2025 00:00:00 GMT")]
    monkeypatch.setattr(engine, "_keyless", lambda _: found)
    assert engine.search("x")[0]["date"] == "12 March 2025"


def test_tavily_needs_a_key():
    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        Settings(web_search="tavily", tavily_api_key="")
