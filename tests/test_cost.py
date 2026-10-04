from app.cost import estimate_cost
from app.config import settings

def test_small_cost():
    cost = estimate_cost(
        settings.small_model,
        1000,
        1000,
    )
    assert cost > 0

def test_large_cost():
    cost = estimate_cost(
        settings.large_model,
        1000,
        1000,
    )
    assert cost > 0