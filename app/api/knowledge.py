from pathlib import PurePosixPath

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile

from app.api.dependencies import Principal, authenticate, check_rate_limit
from app.config import settings
from app.infra.vector_store import vector_store
from app.knowledge import ingest
from app.knowledge.extract import DocumentTooLarge, UnreadableDocument, extract_text
from app.schemas import DocumentRequest, TenantId

router = APIRouter(tags=["knowledge"])


@router.get("/v1/documents")
def list_documents(
    tenant_id: TenantId | None = None, principal: Principal = Depends(authenticate)
):
    documents = vector_store.list_documents(principal.resolve(tenant_id))
    return [
        {"document": name, "chunks": chunks}
        for name, chunks in sorted(documents.items())
    ]


@router.post("/v1/documents")
def put_document(
    request: DocumentRequest, principal: Principal = Depends(authenticate)
):
    """Create or replace a document. This invalidates the tenant's cache."""
    tenant_id = principal.resolve(request.tenant_id)
    check_rate_limit(tenant_id)
    if len(request.text) > settings.max_document_chars:
        raise HTTPException(413, "Document is too large")
    try:
        return ingest.index_document(tenant_id, request.name, request.text)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/v1/documents/upload")
def upload_document(
    file: UploadFile,
    tenant_id: TenantId | None = Form(None),
    principal: Principal = Depends(authenticate),
):
    """Create or replace a document from a PDF, Word (.docx), .txt or .md file."""
    tenant = principal.resolve(tenant_id)
    check_rate_limit(tenant)
    name = PurePosixPath((file.filename or "").replace("\\", "/")).name.strip()
    if not 0 < len(name) <= 200:
        raise HTTPException(422, "The file needs a name of at most 200 characters")
    try:
        text = extract_text(name, file.file.read())
        return ingest.index_document(tenant, name, text)
    except DocumentTooLarge as exc:
        raise HTTPException(413, str(exc)) from exc
    except UnreadableDocument as exc:
        raise HTTPException(422, str(exc)) from exc


@router.delete("/v1/documents/{name:path}")
def delete_document(
    name: str,
    tenant_id: TenantId | None = None,
    principal: Principal = Depends(authenticate),
):
    if not ingest.remove_document(principal.resolve(tenant_id), name):
        raise HTTPException(404, "Document not found")
    return {"deleted": name}


@router.delete("/v1/cache")
def clear_cache(
    tenant_id: TenantId | None = None, principal: Principal = Depends(authenticate)
):
    vector_store.clear_cache(principal.resolve(tenant_id))
    return {"cleared": True}
