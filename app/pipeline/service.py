"""The query pipeline: cache -> retrieve -> route -> generate -> verify -> store."""

import logging
import re
import threading
import time
from concurrent.futures import Future
from uuid import uuid4

from app.config import settings
from app.infra import db, metrics
from app.infra.providers import Generation, ProviderError, provider
from app.pipeline import cache
from app.pipeline.conversation import standalone
from app.pipeline.cost import estimate_cost
from app.pipeline.generator import build_context, generate, generate_with_fallback
from app.pipeline.quality import groundedness, is_abstention
from app.pipeline.retriever import retrieve
from app.pipeline.router import RouteDecision, router
from app.pipeline.verifier import get_verifier
from app.schemas import QueryResponse

log = logging.getLogger(__name__)

NO_ANSWER = "I could not find this in the available documents."
# General answers to these are true today and may be wrong tomorrow.
VOLATILE = re.compile(
    r"\b(today|tonight|tomorrow|yesterday|now|current(ly)?|latest|recent(ly)?|newest|"
    r"this (week|month|year)|what time|what day|the date)\b",
    re.I,
)

# Questions being answered right now, so that identical ones arriving meanwhile
# wait for that answer instead of paying for their own.
_in_flight: dict[tuple, Future] = {}
_in_flight_lock = threading.Lock()


def answer_query(
    query: str,
    tenant_id: str,
    use_cache: bool = True,
    mode: str = "documents",
    history: list[dict] | None = None,
) -> QueryResponse:
    metrics.REQUESTS.inc()
    try:
        return _answer(query, tenant_id, use_cache, mode, history or [])
    except Exception:
        metrics.REQUEST_ERRORS.inc()
        raise


def _answer(
    query: str, tenant_id: str, use_cache: bool, mode: str, history: list[dict]
) -> QueryResponse:
    start = time.perf_counter()
    request_id = str(uuid4())
    # Read the revision before retrieval, so that an answer based on documents
    # that change meanwhile is cached under the outdated revision.
    revision, budget = db.get_tenant(tenant_id)
    version = cache.cache_version(revision, mode)
    extra_cost = 0.0  # small calls besides the answer itself

    # 0. A follow-up only makes sense with the conversation before it
    original = query
    exhausted = bool(history) and _budget_exhausted(tenant_id, budget)
    query, rewrite = standalone(query, history, allow_large=not exhausted)
    if rewrite:
        _count_usage(rewrite)
        extra_cost += _cost(rewrite)
    vector = provider.embed_query(query)

    def finish(**fields) -> QueryResponse:
        """Complete, record and return the response."""
        fields["estimated_cost"] += extra_cost
        fields["cost_saved"] -= extra_cost
        response = QueryResponse(
            request_id=request_id,
            latency_ms=(time.perf_counter() - start) * 1000,
            question=query if query != original else None,
            **fields,
        )
        _record(response, query, tenant_id, revision)
        return response

    # 1. Semantic cache
    if use_cache:
        hit, judgement = cache.lookup(query, vector, tenant_id, version)
        if judgement:
            _count_usage(judgement)
            extra_cost += _cost(judgement)
            metrics.CACHE_JUDGEMENTS.labels(accepted=str(hit is not None).lower()).inc()
        if hit:
            metrics.CACHE_HITS.inc()
            metrics.CACHE_SIMILARITY.observe(hit.score)
            return finish(
                answer=hit.answer,
                cache_hit=True,
                cache_similarity=hit.score,
                cache_entry_id=hit.entry_id,
                route="cache",
                model=hit.model,
                router_reason="semantic_cache",
                estimated_cost=0.0,
                cost_saved=estimate_cost("large", hit.input_tokens, hit.output_tokens),
                basis=hit.basis,
                sources=hit.sources,
            )
        metrics.CACHE_MISSES.inc()

    if not use_cache:
        return finish(**_generate(query, vector, tenant_id, version, budget, False, mode))

    # 2. Join an identical question that is already being answered
    key = (tenant_id, version, " ".join(query.lower().split()))
    with _in_flight_lock:
        future = _in_flight.get(key)
        leader = future is None
        if leader:
            future = _in_flight[key] = Future()
    if not leader:
        shared = future.result()
        metrics.COALESCED.inc()
        return finish(
            **{
                **shared,
                "cache_hit": True,
                "cache_similarity": 1.0,
                "route": "cache",
                "router_reason": "joined_identical_request",
                "router_score": None,
                "escalated": False,
                "estimated_cost": 0.0,
                "cost_saved": shared["estimated_cost"] + shared["cost_saved"],
                "input_tokens": 0,
                "output_tokens": 0,
            }
        )
    try:
        fields = _generate(query, vector, tenant_id, version, budget, True, mode)
        future.set_result(fields)
    except BaseException as exc:
        future.set_exception(exc)
        raise
    finally:
        with _in_flight_lock:
            del _in_flight[key]
    return finish(**fields)


def _generate(
    query: str,
    vector,
    tenant_id: str,
    version: str,
    budget: float,
    use_cache: bool,
    mode: str,
) -> dict:
    """Everything after a cache miss. Returns the fields of a QueryResponse."""
    # 3. Retrieval. Without relevant passages only general knowledge is left.
    documents = retrieve(query, tenant_id)
    if not documents and mode == "documents":
        return {
            "answer": NO_ANSWER,
            "cache_hit": False,
            "route": "none",
            "basis": "none",
            "router_reason": "no_relevant_documents",
            "estimated_cost": 0,
            "cost_saved": 0,
        }

    # 4. Routing
    exhausted = _budget_exhausted(tenant_id, budget)
    decision = router.decide(router.features(query, documents), exhausted)
    metrics.ROUTER_SCORE.observe(decision.score)

    # 5. Generation, verified and escalated if the small answer looks bad
    attempts, grounded, reason = _run_models(
        query, documents, decision, exhausted, mode
    )
    result = attempts[-1]
    general = result.basis == "general"
    escalated = len(attempts) > 1

    # 6. Economics: every attempt is paid for, the baseline is large-only
    for attempt in attempts:
        _count_usage(attempt)
    cost = sum(_cost(attempt) for attempt in attempts)
    baseline = estimate_cost("large", result.input_tokens, result.output_tokens)
    sources = [
        {key: d[key] for key in ("document", "chunk_id", "score", "text")}
        for d in ([] if general else documents)
    ]

    # 7. Only good answers may be reused
    entry_id = None
    volatile = general and VOLATILE.search(query)
    if use_cache and acceptable(result, grounded) and not volatile:
        try:
            entry_id = cache.store(
                query, vector, tenant_id, version, result.answer, result.model,
                result.input_tokens, result.output_tokens, sources, result.basis,
            )
        except Exception:
            log.exception("could not write to the semantic cache")

    return {
        "answer": result.answer,
        "cache_hit": False,
        "cache_entry_id": entry_id,
        "route": result.tier,
        "basis": "none" if result.answer.startswith(NO_ANSWER[:-1]) else result.basis,
        "model": result.model,
        "router_reason": reason,
        "router_score": decision.score,
        "escalated": escalated,
        "groundedness": grounded,
        "estimated_cost": cost,
        "cost_saved": baseline - cost,
        "input_tokens": sum(a.input_tokens for a in attempts),
        "output_tokens": sum(a.output_tokens for a in attempts),
        "sources": sources,
    }


def _run_models(
    query: str,
    documents: list[dict],
    decision: RouteDecision,
    exhausted: bool,
    mode: str,
) -> tuple[list[Generation], float | None, str]:
    """Return all generations, the last one's groundedness, and the reason."""
    context = build_context(documents)
    reason = decision.reason

    def support(result: Generation) -> float | None:
        if result.basis == "general":  # there is nothing to compare it with
            return None
        return groundedness(result.answer, context, query)

    result = generate_with_fallback(
        query, documents, decision.route, allow_large=not exhausted, mode=mode
    )
    grounded = support(result)
    if result.tier != decision.route:
        return [result], grounded, reason + ";fallback"
    if (
        result.tier == "large"
        or exhausted
        or not settings.escalation_enabled
        or not should_escalate(
            result, grounded, max((d["score"] for d in documents), default=0.0)
        )
    ):
        return [result], grounded, reason
    try:
        second = generate(query, documents, "large", mode)
    except ProviderError:
        log.warning("escalation failed, keeping the small answer", exc_info=True)
        return [result], grounded, reason
    metrics.ESCALATIONS.inc()
    return [result, second], support(second), reason + ";escalated"


def should_escalate(result: Generation, grounded: float | None, top_score: float) -> bool:
    """Is the small model's answer likely wrong and worth a second attempt?"""
    if result.truncated:
        return True
    if grounded is None:  # a general answer; neither check below applies to it
        return False
    if not result.logprobs:  # the verifier cannot work without them
        return not acceptable(result, grounded)
    chance = get_verifier().score(result, grounded, top_score)
    return chance >= settings.escalation_threshold


def acceptable(result: Generation, grounded: float | None) -> bool:
    """Is an answer good enough to be reused for other questions?"""
    if grounded is None:
        return not result.truncated
    return (
        not result.truncated
        and grounded >= settings.min_groundedness
        and not is_abstention(result.answer)
    )


def _budget_exhausted(tenant_id: str, budget: float) -> bool:
    return budget > 0 and db.spent_today(tenant_id) >= budget


def _cost(result: Generation) -> float:
    return estimate_cost(result.tier, result.input_tokens, result.output_tokens)


def _count_usage(result: Generation) -> None:
    metrics.MODEL_REQUESTS.labels(model=result.model).inc()
    metrics.TOKENS.labels(model=result.model, type="input").inc(result.input_tokens)
    metrics.TOKENS.labels(model=result.model, type="output").inc(result.output_tokens)
    metrics.ESTIMATED_COST.labels(model=result.model).inc(_cost(result))


def _record(
    response: QueryResponse, query: str, tenant_id: str, revision: int
) -> None:
    metrics.ROUTES.labels(route=response.route).inc()
    metrics.REQUEST_LATENCY.labels(route=response.route).observe(
        response.latency_ms / 1000
    )
    metrics.BASELINE_COST.inc(response.estimated_cost + response.cost_saved)
    log.info(
        "query answered",
        extra={
            "request_id": response.request_id,
            "tenant_id": tenant_id,
            "route": response.route,
            "reason": response.router_reason,
            "latency_ms": round(response.latency_ms, 1),
        },
    )
    row = response.model_dump(exclude={"answer", "sources", "question"})
    try:
        db.record_request(
            {
                **row,
                "created_at": db.now(),
                "tenant_id": tenant_id,
                "query": query,
                "knowledge_version": f"{settings.knowledge_version}.{revision}",
                "prompt_version": settings.prompt_version,
            }
        )
    except Exception:
        # The user already has a paid-for answer; do not lose it to logging.
        log.exception("could not record request %s", response.request_id)
