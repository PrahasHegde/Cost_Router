"""Cheap, deterministic quality checks. None of them calls a model."""

import re

STOPWORDS = frozenset(
    """a an and any are as at be been but by can could did do does for from had
    has have how i if in into is it its may me might must my no not of on or our
    shall she he should so such than that the their them then there these they
    this those to us was we were what when where which who whom whose why will
    with would you your about also only according based context provided
    answer question""".split()
)

NEGATIONS = frozenset(
    "not no never without cannot except excluding exclude neither nor none".split()
)

# Pairs that sit close together in embedding space but flip the meaning.
OPPOSITES = [
    ("minimum", "maximum"),
    ("min", "max"),
    ("before", "after"),
    ("start", "end"),
    ("increase", "decrease"),
    ("enable", "disable"),
    ("allowed", "forbidden"),
    ("full-time", "part-time"),
    ("internal", "external"),
    ("domestic", "international"),
    ("first", "last"),
    ("buy", "sell"),
    ("paid", "unpaid"),
]

ABSTENTION = re.compile(
    r"\b(i|we) (do not|don't|cannot|can't|could not|couldn't) "
    r"(know|find|answer|determine)\b"
    r"|\b(not|isn't|aren't|doesn't|does not) (\w+ ){0,3}?"
    r"(mentioned|specified|provided|stated|contain|include|mention|specify|state)\b"
    r"|\bno (relevant )?information\b",
    re.I,
)


def _words(text: str) -> list[str]:
    text = text.lower().replace("\u2019", "'")
    text = re.sub(r"n't\b", " not", text)
    return re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", text)


def _stem(word: str) -> str:
    for suffix in ("ing", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def content_terms(text: str) -> set[str]:
    return {_stem(w) for w in _words(text) if w not in STOPWORDS and len(w) > 2}


def numbers(text: str) -> set[str]:
    found = re.findall(r"\d+(?:[.,]\d+)*", text)
    return {re.sub(r",(?=\d{3}\b)", "", n) for n in found}


def is_abstention(answer: str) -> bool:
    """True when the model says it cannot answer from the context."""
    return bool(ABSTENTION.search(answer.replace("\u2019", "'")[:300]))


def groundedness(answer: str, context: str, query: str = "") -> float:
    """Share of the answer supported by the context, from 0 to 1.

    A number found in neither the context nor the question is treated as a
    hallucination and scores 0.
    """
    # Ordered-list markers such as "1." are formatting, not claims.
    answer = re.sub(r"^\s*\d+[.)]\s", "", answer, flags=re.M)
    if numbers(answer) - numbers(context) - numbers(query):
        return 0.0
    claimed = content_terms(answer)
    if not claimed:
        return 1.0
    return len(claimed & content_terms(context + " " + query)) / len(claimed)


def same_intent(query: str, cached_query: str) -> bool:
    """Reject cache candidates that look similar but ask something different.

    Embeddings barely separate "policy in 2024" from "policy in 2025", or
    "allowed" from "not allowed", so those differences are checked explicitly.
    """
    if numbers(query) != numbers(cached_query):
        return False
    a, b = set(_words(query)), set(_words(cached_query))
    if bool(a & NEGATIONS) != bool(b & NEGATIONS):
        return False
    for left, right in OPPOSITES:
        if (left in a) != (left in b) and (right in a) != (right in b):
            return False
    return True
