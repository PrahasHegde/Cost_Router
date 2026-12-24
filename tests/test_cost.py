import pytest

from app.config import settings
from app.pipeline.cost import estimate_cost


def test_tiers_use_their_own_rates():
    assert estimate_cost("small", 1000, 1000) == pytest.approx(
        settings.small_input_cost_per_1k + settings.small_output_cost_per_1k
    )
    assert estimate_cost("large", 1000, 1000) > estimate_cost("small", 1000, 1000)


def test_unknown_tier_is_an_error_not_a_default_price():
    with pytest.raises(ValueError):
        estimate_cost("medium", 1, 1)
