from app.config import settings


def estimate_cost(tier: str, input_tokens: int, output_tokens: int) -> float:
    """Cost in USD of running these tokens on the "small" or "large" tier."""
    if tier == "small":
        rates = settings.small_input_cost_per_1k, settings.small_output_cost_per_1k
    elif tier == "large":
        rates = settings.large_input_cost_per_1k, settings.large_output_cost_per_1k
    else:
        raise ValueError(f"unknown tier: {tier}")
    return (input_tokens * rates[0] + output_tokens * rates[1]) / 1000
