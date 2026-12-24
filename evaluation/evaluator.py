"""Offline evaluation against data/eval/questions.json.

A question is either answerable, with phrases the answer must contain, or
unanswerable, in which case the correct behaviour is to say so.
"""

import json
import re
from pathlib import Path

from app.pipeline.quality import is_abstention


def load_questions(path: str = "data/eval/questions.json") -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _contains(answer: str, phrase: str) -> bool:
    # Whole words only, so that "5" does not match "15" or "1.5".
    # "Health-insurance" and "health insurance" are the same.
    phrase = phrase.strip().lower().replace("-", " ")
    pattern = rf"(?<![\w.,]){re.escape(phrase)}(?!\w|[.,]\d)"
    return re.search(pattern, answer.replace("-", " ")) is not None


def is_correct(question: dict, answer: str) -> bool:
    if question.get("unanswerable"):
        return is_abstention(answer)
    if is_abstention(answer):
        return False
    answer = re.sub(r"[*_`]", "", answer.lower().replace("\u2019", "'"))
    return all(
        any(_contains(answer, option) for option in options)
        for options in question["must_include"]
    )


def source_recall(question: dict, sources: list[str]) -> float | None:
    expected = set(question.get("expected_sources", []))
    if not expected:
        return None
    return len(expected & set(sources)) / len(expected)
