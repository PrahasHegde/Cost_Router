"""Web results for a question: stored ones if they are fresh, otherwise a search.

Answers are cached by question. The results behind them are kept too, so that a
different question on the same subject can be answered without another search.
"""

import logging
import re
import time
from dataclasses import dataclass

from app.config import settings
from app.infra import metrics, web
from app.infra.providers import provider
from app.infra.vector_store import vector_store
from app.pipeline.quality import same_intent

log = logging.getLogger(__name__)

RESULTS_VERSION = "web-results-1"  # keeps them apart from answers in the cache

# Clearly about the present, so searching needs no model to decide it.
TIMELY = re.compile(
    r"\b(latest|newest|current|currently|right now|news|headlines|weather|forecast)\b", re.I
)
# About the user's own affairs: nothing to be sent to a search engine unasked.
PRIVATE = re.compile(r"\b(we|us|our|ours|my|mine)\b", re.I)
# Changes within minutes or hours.
LIVE = re.compile(
    r"\b(now|today|tonight|tomorrow|live|news|headlines|weather|forecast|temperature|"
    r"prices?|stocks?|shares?|scores?|exchange rate|traffic|breaking)\b",
    re.I,
)


@dataclass
class WebResults:
    passages: list[dict]
    searched_at: float
    expires_at: float
    reused: bool


def search_at_once(query: str) -> bool:
    return bool(TIMELY.search(query)) and not PRIVATE.search(query)


def find(query: str, tenant_id: str, use_stored: bool = True) -> WebResults:
    vector = provider.embed_query(query)
    if use_stored and settings.cache_enabled:
        for point in vector_store.search_cache(tenant_id, RESULTS_VERSION, vector, 5):
            if point.score < settings.web_reuse_similarity:
                break
            stored = point.payload
            if same_intent(query, stored["query"]):
                metrics.WEB_SEARCHES.labels(result="stored").inc()
                return WebResults(
                    stored["passages"], stored["searched_at"], stored["expires_at"], True
                )
    try:
        found = web.search(query)
    except web.WebSearchError:
        metrics.WEB_SEARCHES.labels(result="failed").inc()
        raise
    metrics.WEB_SEARCHES.labels(result="live").inc()

    vectors = provider.embed([f"{r['title']}\n{r['text']}" for r in found])
    passages = [
        {
            "document": result["title"],
            "chunk_id": result["url"],
            "url": result["url"],
            "text": result["text"],
            "date": result.get("date"),
            "score": _cosine(vector, other),
        }
        for result, other in zip(found, vectors, strict=True)
    ]
    now = time.time()
    lifetime = (
        settings.web_live_ttl_seconds if LIVE.search(query) else settings.web_ttl_seconds
    )
    results = WebResults(passages, now, now + lifetime, False)
    if settings.cache_enabled:
        try:
            vector_store.add_cache(
                vector,
                {
                    "tenant_id": tenant_id,
                    "version": RESULTS_VERSION,
                    "query": query,
                    "passages": passages,
                    "searched_at": now,
                    "expires_at": results.expires_at,
                },
            )
        except Exception:
            log.exception("could not store web results")
    return results


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    size = (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
    return dot / size if size else 0.0
