from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import Principal, require_admin
from app.infra import db
from app.knowledge import ingest
from app.schemas import ApiKeyInfo, ApiKeyRequest, BudgetRequest, TenantId

router = APIRouter(tags=["admin"])


@router.post("/v1/admin/ingest")
@router.post("/admin/ingest", include_in_schema=False)
def admin_ingest(
    tenant_id: TenantId = "default", _: Principal = Depends(require_admin)
):
    """Index the documents bundled on the server under data/documents."""
    results = ingest.ingest_directory("data/documents", tenant_id)
    return {"chunks_indexed": sum(r["chunks"] for r in results), "documents": results}


@router.get("/v1/admin/keys", response_model=list[ApiKeyInfo])
def list_keys(_: Principal = Depends(require_admin)):
    return db.list_api_keys()


@router.post("/v1/admin/keys", status_code=201)
def create_key(request: ApiKeyRequest, _: Principal = Depends(require_admin)):
    """Issue a tenant key. It is shown once; only its hash is stored."""
    key_id, key = db.create_api_key(request.tenant_id, request.name)
    return {"key_id": key_id, "api_key": key, "tenant_id": request.tenant_id}


@router.delete("/v1/admin/keys/{key_id}")
def revoke_key(key_id: str, _: Principal = Depends(require_admin)):
    if not db.revoke_api_key(key_id):
        raise HTTPException(404, "Active key not found")
    return {"revoked": key_id}


@router.put("/v1/admin/tenants/{tenant_id}/budget")
def set_budget(
    tenant_id: TenantId, request: BudgetRequest, _: Principal = Depends(require_admin)
):
    db.set_budget(tenant_id, request.daily_budget)
    return {"tenant_id": tenant_id, "daily_budget": request.daily_budget}
