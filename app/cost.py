from app.config import settings

MODEL_PRICING = {
    "Qwen/Qwen1.5-0.5B": {
        "input_per_1k": settings.small_input_cost_per_1k,
        "output_per_1k": settings.small_output_cost_per_1k,
    },
    "Qwen/Qwen1.5-4B": {
        "input_per_1k": settings.large_input_cost_per_1k,
        "output_per_1k": settings.large_output_cost_per_1k,
    },
    "qwen3:0.6b": {
        "input_per_1k": settings.small_input_cost_per_1k,
        "output_per_1k": settings.small_output_cost_per_1k,
    },
    "qwen3:4b": {
        "input_per_1k": settings.large_input_cost_per_1k,
        "output_per_1k": settings.large_output_cost_per_1k,
    },
}

def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    # Safely fall back to small model pricing if the key doesn't exist
    pricing = MODEL_PRICING.get(model, MODEL_PRICING.get("Qwen/Qwen1.5-0.5B", {
        "input_per_1k": settings.small_input_cost_per_1k,
        "output_per_1k": settings.small_output_cost_per_1k,
    }))

    input_cost = (
        input_tokens / 1000
    ) * pricing["input_per_1k"]

    output_cost = (
        output_tokens / 1000
    ) * pricing["output_per_1k"]

    return input_cost + output_cost