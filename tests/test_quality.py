import json

import pytest

from app.config import settings
from app.infra.providers import Generation
from app.pipeline.quality import groundedness, is_abstention, same_intent
from app.pipeline.verifier import FEATURES, Verifier
from evaluation.evaluator import is_correct


@pytest.mark.parametrize(
    "a, b, same",
    [
        ("What are the core hours?", "Which core hours apply?", True),
        ("What was the bonus in 2024?", "What was the bonus in 2025?", False),
        ("Which costs are reimbursed?", "Which costs are not reimbursed?", False),
        ("Can I do this?", "Can't I do this?", False),
        ("Meals on domestic trips?", "Meals on international trips?", False),
        ("Budget of 1,500 euros?", "Budget of 1500 euros?", True),
    ],
)
def test_same_intent(a, b, same):
    assert same_intent(a, b) is same
    assert same_intent(b, a) is same


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("I could not find this in the available documents.", True),
        ("I don\u2019t know.", True),
        ("The documents do not mention parental leave.", True),
        ("Parental leave is not mentioned in the documents.", True),
        ("No, alcohol is not reimbursed.", False),
        ("Unused days do not carry over.", False),
    ],
)
def test_abstention(answer, expected):
    assert is_abstention(answer) is expected


def test_groundedness():
    context = "Employees receive 25 days of paid vacation."
    assert groundedness("Employees receive 25 vacation days.", context) == 1.0
    assert groundedness("Employees receive 30 vacation days.", context) == 0.0
    assert groundedness("Pineapples grow in tropical climates.", context) == 0.0
    assert groundedness("1. Employees receive vacation.", context) == 1.0


def test_answer_scoring_matches_whole_numbers():
    question = {"must_include": [["5", "five"]]}
    assert is_correct(question, "You can carry over **5** days.")
    assert is_correct(question, "It is 5.")
    assert not is_correct(question, "You can carry over 15 days.")
    assert is_correct({"must_include": [["health insurance"]]}, "Health-insurance is paid.")
    assert not is_correct(question, "You can carry over 5.5 days.")
    assert is_correct({"unanswerable": True}, "I could not find this.")


def test_verifier_uses_the_models_confidence(tmp_path):
    model = {
        "features": FEATURES, "small_model": settings.small_model, "intercept": -2.0,
        "mean": [0.0] * 6, "scale": [1.0] * 6, "coef": [-3.0, 0, 0, 0, 0, 0],
    }
    path = tmp_path / "verifier.json"
    path.write_text(json.dumps(model))
    verifier = Verifier(path)

    def score(*logprobs):
        return verifier.score(Generation("25 days", 1, 1, "m", "small", False, logprobs), 1, 1)

    assert score(-0.01, -0.02) < 0.5 < score(-2.0, -1.0)

    path.write_text(json.dumps({**model, "features": ["other"]}))
    with pytest.raises(ValueError):
        Verifier(path)


def test_bundled_verifier_loads():
    assert 0 < Verifier().predict([-0.1, -1.0, 1.0, 0.0, 3.0, 0.6]) < 1
