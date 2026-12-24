from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.dependencies import Principal, authenticate, check_rate_limit
from app.config import settings
from app.infra import db, metrics
from app.infra.vector_store import vector_store
from app.pipeline.service import answer_query
from app.schemas import FeedbackRequest, QueryRequest, QueryResponse, TenantId

router = APIRouter(tags=["query"])


@router.post("/v1/query", response_model=QueryResponse)
@router.post("/query", response_model=QueryResponse, include_in_schema=False)
def query(request: QueryRequest, principal: Principal = Depends(authenticate)):
    tenant_id = principal.resolve(request.tenant_id)
    check_rate_limit(tenant_id)
    return answer_query(
        request.query,
        tenant_id,
        request.use_cache,
        request.mode or settings.answer_mode,
        [message.model_dump() for message in request.history],
    )


@router.post("/v1/feedback")
@router.post("/feedback", include_in_schema=False)
def feedback(request: FeedbackRequest, principal: Principal = Depends(authenticate)):
    """Rate an answer. A wrong answer is evicted from the cache immediately."""
    row = db.get_request(request.request_id, principal.resolve(request.tenant_id))
    if row is None:
        raise HTTPException(404, "Request not found")
    evicted = not request.correct and row["cache_entry_id"] is not None
    if evicted:
        vector_store.delete_cache_entry(row["cache_entry_id"])
    db.save_feedback(row, request.correct)
    metrics.FEEDBACK.labels(
        source="cache" if row["cache_hit"] else "model",
        correct=str(request.correct).lower(),
    ).inc()
    return {"updated": True, "evicted_from_cache": evicted}


@router.get("/v1/stats")
def stats(
    tenant_id: TenantId | None = None,
    days: int = Query(14, ge=1, le=90),
    principal: Principal = Depends(authenticate),
):
    tenant = principal.resolve(tenant_id)
    result = db.usage_stats(tenant, days)
    _, budget = db.get_tenant(tenant)
    result["budget"] = {"daily": budget, "spent_today": db.spent_today(tenant)}
    return result
