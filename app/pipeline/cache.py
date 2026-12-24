"""Semantic response cache."""

import logging
import math
import time
from dataclasses import dataclass, field

from app.config import settings
from app.infra import db
from app.infra.providers import Generation, ProviderError
from app.infra.vector_store import vector_store
from app.pipeline.generator import same_question
from app.pipeline.quality import same_intent

log = logging.getLogger(__name__)
PURGE_INTERVAL_SECONDS = 3600


@dataclass
class CacheHit:
    entry_id: str
    answer: str
    score: float
    model: str | None
    input_tokens: int
    output_tokens: int
    sources: list[dict] = field(default_factory=list)
    basis: str = "documents"
    searched_at: float | None = None


def cache_version(knowledge_revision: int, mode: str) -> str:
    """Anything that changes this string makes older entries unreachable."""
    return "|".join(
        [
            settings.knowledge_version,
            str(knowledge_revision),
            settings.prompt_version,
            settings.small_model,
            settings.large_model,
            mode,
        ]
    )


def lookup(
    query: str, vector, tenant_id: str, version: str
) -> tuple[CacheHit | None, Generation | None]:
    """Return the reusable answer, if any, and the judge's generation, if used.

    Three checks, cheapest first: similarity, the intent guard, and a model that
    compares the two questions. Only the best candidate is judged, so a lookup
    costs one short generation at most, and none for a repeated question.
    """
    if not settings.cache_enabled:
        return None, None
    for point in vector_store.search_cache(tenant_id, version, vector, limit=5):
        if point.score < settings.cache_similarity_threshold:
            break  # results are ordered by score
        payload = point.payload
        if not same_intent(query, payload["query"]):
            continue
        hit = CacheHit(
            entry_id=str(point.id),
            answer=payload["answer"],
            score=float(point.score),
            model=payload["model"],
            input_tokens=payload["input_tokens"],
            output_tokens=payload["output_tokens"],
            sources=payload["sources"],
            basis=payload["basis"],
            searched_at=payload.get("searched_at"),
        )
        if settings.cache_judge == "off" or _plain(query) == _plain(payload["query"]):
            return hit, None
        try:
            accepted, judgement = same_question(
                query, payload["query"], settings.cache_judge
            )
        except ProviderError:
            log.warning("cache judge failed, treating as a miss", exc_info=True)
            return None, None
        return (hit if accepted else None), judgement
    return None, None


def _plain(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(" ?.!")


_last_purge = -math.inf


def _purge_sometimes() -> None:
    """Delete expired entries once an hour, and once per new process.

    Lookups ignore them anyway; this only frees space.
    """
    global _last_purge
    if time.monotonic() - _last_purge < PURGE_INTERVAL_SECONDS:
        return
    _last_purge = time.monotonic()
    try:
        vector_store.purge_expired()
        db.purge_rate_limits()
    except Exception:
        log.exception("could not purge expired entries")


def store(
    query: str,
    vector,
    tenant_id: str,
    version: str,
    answer: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    sources: list[dict],
    basis: str = "documents",
    searched_at: float | None = None,
    expires_at: float | None = None,
) -> str | None:
    if not settings.cache_enabled:
        return None
    _purge_sometimes()
    return vector_store.add_cache(
        vector,
        {
            "query": query,
            "answer": answer,
            "model": model,
            "tenant_id": tenant_id,
            "version": version,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "sources": sources,
            "basis": basis,
            "searched_at": searched_at,
            # An answer from the web never outlives the results it is based on.
            "expires_at": expires_at or time.time() + settings.cache_ttl_seconds,
        },
    )
