"""Answers beyond the documents, and follow-up questions."""

import pytest

from app.infra.providers import Generation, provider
from app.pipeline.conversation import refers_back
from app.pipeline.generator import AUTO_PROMPT
from tests.conftest import VACATION
from tests.test_cache import QUESTION, ask

CAPITAL = "What is the capital of Australia?"
HISTORY = [
    {"role": "user", "content": CAPITAL},
    {"role": "assistant", "content": "Canberra."},
]


def test_general_question_is_answered_without_sources(indexed, models):
    models.small = "[GENERAL] Canberra."
    response = ask(indexed, CAPITAL, mode="auto")
    assert (response["answer"], response["basis"]) == ("Canberra.", "general")
    assert response["sources"] == [] and response["groundedness"] is None
    assert models.calls == ["small"]


def test_documents_mode_never_uses_general_knowledge(indexed, models):
    models.small = "[GENERAL] Canberra."
    assert ask(indexed, CAPITAL, mode="auto")["basis"] == "general"
    strict = ask(indexed, CAPITAL, mode="documents")  # not from the other mode's cache
    assert (strict["route"], strict["basis"]) == ("none", "none")


def test_documents_still_win_and_are_cited(indexed, models):
    models.small = "[DOCS] " + models.small
    response = ask(indexed, mode="auto")
    assert response["basis"] == "documents" and response["sources"]
    assert response["answer"].startswith("Full-time")


def test_company_question_without_a_source_is_not_made_up(indexed, models):
    models.small = models.large = "[DOCS] I could not find this in the available documents."
    response = ask(indexed, "How many vacation days do interns receive?", mode="auto")
    assert response["basis"] == "none" and response["cache_entry_id"] is None


def test_hallucination_about_documents_still_escalates(indexed, models):
    models.small = "[DOCS] Employees receive 40 days."
    models.large = "[DOCS] " + models.large
    assert ask(indexed, mode="auto")["escalated"]


@pytest.mark.parametrize(
    ("answer", "basis"), [(VACATION, "documents"), ("Paris is in France.", "general")]
)
def test_missing_marker_is_decided_by_the_wording(indexed, models, answer, basis):
    models.small = answer
    response = ask(indexed, mode="auto")
    assert (response["answer"], response["basis"]) == (answer, basis)


def test_general_answers_are_cached_unless_they_age(indexed, models):
    models.small = "[GENERAL] Canberra."
    ask(indexed, CAPITAL, mode="auto")
    again = ask(indexed, CAPITAL, mode="auto")
    assert (again["route"], again["basis"]) == ("cache", "general")
    dated = "Who is the current president of France?"
    assert ask(indexed, dated, mode="auto")["cache_entry_id"] is None


def test_follow_up_is_rewritten_with_the_conversation(indexed, monkeypatch):
    prompts = []

    def generate(tier, system, user, max_tokens=None):
        prompts.append(user)
        rewriting = "<conversation>" in user
        answer = "How many people live in Canberra?" if rewriting else "[GENERAL] 470,000."
        return Generation(answer, 1000, 100, "fake", tier)

    monkeypatch.setattr(provider, "generate", generate)
    response = ask(indexed, "How many people live there?", mode="auto", history=HISTORY)
    assert response["question"] == "How many people live in Canberra?"
    assert "Canberra." in prompts[0] and prompts[1].endswith(response["question"])
    alone = ask(indexed, "How many people live in Canberra?", mode="auto")
    assert alone["route"] == "cache" and alone["question"] is None
    # The rewriting is paid for as well.
    assert response["estimated_cost"] > 1.5 * alone["cost_saved"] / 2


def test_independent_question_needs_no_rewriting(indexed, models):
    response = ask(indexed, QUESTION, history=HISTORY)
    assert response["question"] is None and models.calls == ["small"]


def test_outage_of_the_small_model_does_not_lose_the_context(indexed, models):
    models.small = None
    models.large = "How many vacation days do full-time employees receive?"
    response = ask(indexed, "And how many do they receive?", history=HISTORY)
    assert response["question"] == models.large and models.calls[:2] == ["small", "large"]


def test_follow_up_fails_rather_than_being_misunderstood(indexed, models):
    models.small = models.large = None
    body = {"query": "And there?", "history": HISTORY}
    assert indexed.post("/v1/query", json=body).status_code == 503


@pytest.mark.parametrize("text", ["And in Spain?", "Why?", "Make it shorter", "Who built it?"])
def test_follow_ups_are_recognised(text):
    assert refers_back(text)


@pytest.mark.parametrize("text", ["Why is the sky blue?", "Explain how a vaccine works"])
def test_complete_questions_are_not_follow_ups(text):
    assert not refers_back(text)


def test_statistics_tell_where_answers_came_from(indexed, models):
    models.small = "[GENERAL] Canberra."
    ask(indexed, CAPITAL, mode="auto")
    ask(indexed, CAPITAL, mode="documents")
    assert indexed.get("/v1/stats").json()["basis"] == {"general": 1, "none": 1}


def test_prompt_can_be_formatted():
    assert "Today is Friday" in AUTO_PROMPT.format(
        name="App", date="Friday", web=""
    )
