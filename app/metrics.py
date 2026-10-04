from prometheus_client import (
    Counter,
    Histogram,
)


REQUESTS = Counter(
    "rag_requests_total",
    "Total RAG requests",
)


CACHE_HITS = Counter(
    "rag_cache_hits_total",
    "Semantic cache hits",
)


CACHE_MISSES = Counter(
    "rag_cache_misses_total",
    "Semantic cache misses",
)


CACHE_FEEDBACK = Counter(
    "rag_cache_feedback_total",
    "Cache correctness feedback",
    ["correct"],
)


MODEL_REQUESTS = Counter(
    "rag_model_requests_total",
    "Model requests",
    ["model"],
)


TOKENS = Counter(
    "rag_tokens_total",
    "Token usage",
    ["model", "type"],
)


ESTIMATED_COST = Counter(
    "rag_estimated_cost_total",
    "Virtual estimated cost",
    ["model"],
)


CACHE_SIMILARITY = Histogram(
    "rag_cache_similarity",
    "Semantic cache similarity",
)


REQUEST_LATENCY = Histogram(
    "rag_request_latency_seconds",
    "End-to-end request latency",
)


ROUTER_SCORE = Histogram(
    "rag_router_score",
    "Router decision score",
)