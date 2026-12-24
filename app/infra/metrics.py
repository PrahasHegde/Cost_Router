from prometheus_client import Counter, Histogram

REQUESTS = Counter("rag_requests_total", "Total RAG requests")
REQUEST_ERRORS = Counter("rag_request_errors_total", "Requests that failed")
ROUTES = Counter("rag_routes_total", "Answered requests by route", ["route"])
CACHE_HITS = Counter("rag_cache_hits_total", "Semantic cache hits")
CACHE_JUDGEMENTS = Counter(
    "rag_cache_judgements_total", "Cache candidates checked by a model", ["accepted"]
)
COALESCED = Counter(
    "rag_coalesced_total", "Requests that joined an identical one in progress"
)
CACHE_MISSES = Counter("rag_cache_misses_total", "Semantic cache misses")
FEEDBACK = Counter("rag_feedback_total", "User feedback", ["source", "correct"])
ESCALATIONS = Counter(
    "rag_escalations_total", "Small answers retried on the large model"
)
MODEL_REQUESTS = Counter("rag_model_requests_total", "Model requests", ["model"])
TOKENS = Counter("rag_tokens_total", "Token usage", ["model", "type"])
ESTIMATED_COST = Counter("rag_estimated_cost_total", "Estimated cost in USD", ["model"])
# Savings = baseline - actual. Escalations can make the saving of a request negative,
# which a Prometheus counter cannot express, so both sides are exported.
BASELINE_COST = Counter(
    "rag_baseline_cost_total", "Estimated cost in USD had every request used large"
)
CACHE_SIMILARITY = Histogram(
    "rag_cache_similarity",
    "Similarity of served cache hits",
    buckets=[0.8, 0.85, 0.9, 0.92, 0.94, 0.96, 0.98, 0.99, 1.0],
)
REQUEST_LATENCY = Histogram(
    "rag_request_latency_seconds",
    "End-to-end request latency",
    ["route"],
    buckets=[0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 80, 160],
)
WEB_SEARCHES = Counter(
    "rag_web_searches_total", "Web results needed, by where they came from", ["result"]
)
ROUTER_SCORE = Histogram(
    "rag_router_score",
    "Estimated probability that the small model is not good enough",
    buckets=[i / 10 for i in range(1, 11)],
)
