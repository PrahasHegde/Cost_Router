import pytest

from app.pipeline.router import CostAwareRouter, classify


def documents(*scores):
    return [{"score": score, "text": "policy"} for score in scores]


def decide(query, *scores, **kwargs):
    router = CostAwareRouter()
    return router.decide(router.features(query, documents(*scores)), **kwargs)


def test_simple_query():
    assert decide("What is our vacation policy?", 0.9).route == "small"


def test_complex_query():
    query = """
        Compare our vacation policy
        versus our remote work policy
        and explain the differences.
    """
    assert decide(query, 0.7, 0.65, 0.60, 0.55).route == "large"


def test_exhausted_budget_forces_small():
    decision = decide("Compare A versus B and C", 0.7, budget_exhausted=True)
    assert (decision.route, decision.reason) == ("small", "budget_exhausted")


@pytest.mark.parametrize(
    "query, kind",
    [
        ("What is the difference between A and B?", "comparison"),
        ("How many days do I get?", "fact"),
        ("How does the plan work?", "explanation"),
        ("Calculate the total allowance", "reasoning"),
        ("Can I fly business class on a 6 hour flight?", "reasoning"),
        ("What was the bonus in 2024?", "fact"),
        ("How much more is a hotel in a capital?", "comparison"),
        ("Where is the canvas stored?", "fact"),  # contains "vas", not "vs"
    ],
)
def test_classify(query, kind):
    assert classify(query) == kind
