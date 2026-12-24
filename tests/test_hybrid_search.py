"""Keyword search next to embeddings, against the embedded Qdrant."""

import pytest

from app.config import settings
from app.infra.keywords import document_vector, query_vector
from app.infra.vector_store import vector_store

SIZE = settings.embedding_dimension


def unit(*values):
    return [*values, *[0.0] * (SIZE - len(values))]


def add(tenant, name, text, vector):
    vector_store.replace_document(
        tenant, name, [(vector, {"chunk_id": f"{name}#0", "text": text})]
    )


def names(points):
    return [p.payload["document"] for p in points]


def test_an_exact_code_is_found_although_its_embedding_is_far_away(client):
    for i in range(40):  # more than the candidates of one search method
        add("a", f"noise{i}", f"General remarks number {i}", unit(1.0, i / 100))
    add("a", "form", "Use form TX-4471 for travel", unit(0.5, 0.0, 0.5))

    found = vector_store.search_documents("a", unit(1.0), "What is TX-4471?", 5)

    # It shares the first place with the closest embedding.
    assert "form" in names(found)[:2]
    # The score is still the similarity, which the score floor relies on.
    form = next(p for p in found if p.payload["document"] == "form")
    assert form.score == pytest.approx(0.5 / 0.5**0.5, abs=1e-3)


def test_keyword_search_stays_within_the_tenant(client):
    add("a", "secret", "Project Falcon launches in May", unit(1.0))
    add("b", "public", "Nothing to see", unit(1.0))
    assert names(vector_store.search_documents("b", unit(1.0), "Falcon", 5)) == ["public"]


def test_question_without_any_word_still_works(client):
    add("a", "doc", "Some text", unit(1.0))
    assert names(vector_store.search_documents("a", unit(1.0), "???", 5)) == ["doc"]


def test_question_of_filler_words_uses_the_embedding_alone(client):
    add("a", "doc", "Some text", unit(1.0))
    assert names(vector_store.search_documents("a", unit(1.0), "What is it?", 5)) == ["doc"]


def test_keywords_ignore_filler_and_word_endings():
    # "From" and "what" once outranked the only document about receipts.
    question = query_vector("From what amount do I need a receipt?").indices
    policy = document_vector("Receipts are required above 25 euros").indices
    other = document_vector("What they need from a manager is it").indices
    assert len(set(question) & set(policy)) == 1
    assert len(question) == 3  # amount, need, receipt
    assert len(set(question) & set(other)) == 1  # need


def test_repeated_words_count_less_and_less():
    word = query_vector("tax").indices[0]

    def weight(text):
        vector = document_vector(text)
        return dict(zip(vector.indices, vector.values, strict=True))[word]

    once, twice, often = weight("tax"), weight("tax tax"), weight("tax " * 20)
    assert once < twice < often < 2.2
    assert twice - once < once
