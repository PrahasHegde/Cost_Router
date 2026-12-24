"""Application start-up. The endpoints live in app/api/."""

import logging
import math
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from qdrant_client.http.exceptions import ApiException
from sqlalchemy.exc import SQLAlchemyError

from app.api import admin, knowledge, operations, query
from app.config import settings
from app.infra.logs import configure_logging
from app.infra.providers import ProviderError, RateLimitedError, provider
from app.infra.startup import prepare_storage
from app.infra.web import WebSearchError
from app.pipeline.verifier import get_verifier

log = logging.getLogger(__name__)
UI_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_logging()
    try:
        prepare_storage(force=True)
    except (ApiException, SQLAlchemyError) as exc:
        # Requests try again, so a short outage does not need a restart.
        log.error("storage is not available yet: %r", exc)
    if settings.small_provider == "ollama" or settings.openai_logprobs:
        get_verifier()  # fail now rather than on the first request
    try:
        provider.embed(["warm-up"])
    except ProviderError as exc:  # /ready keeps reporting it
        log.error("embeddings are not available yet: %s", exc)
    if not settings.auth_enabled:
        log.warning("ADMIN_API_KEY is not set: the API is open to anyone who can reach it")
    yield


app = FastAPI(title=settings.app_name, version="4.0.0", lifespan=lifespan)


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    """Refuse large uploads before they are received and written to disk."""
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > settings.max_upload_mb * 1_000_000:
        detail = f"Files can have at most {settings.max_upload_mb} MB"
        return JSONResponse({"detail": detail}, 413)
    return await call_next(request)


@app.exception_handler(RateLimitedError)
def provider_rate_limited(_, exc: RateLimitedError):
    log.warning("%s for another %.0f s", exc, exc.retry_after)
    minutes = exc.retry_after / 60
    wait = f"{minutes:.0f} minutes" if minutes >= 2 else f"{exc.retry_after:.0f} seconds"
    return JSONResponse(
        {"detail": f"The model provider's rate limit is reached. Try again in {wait}."},
        503,
        headers={"Retry-After": str(math.ceil(exc.retry_after))},
    )


@app.exception_handler(WebSearchError)
def web_search_error(_, exc: WebSearchError):
    log.warning("%s", exc)
    detail = "The web search failed or found nothing. Try again in a moment."
    return JSONResponse({"detail": detail}, 503)


@app.exception_handler(ProviderError)
def provider_error(_, exc: ProviderError):
    log.error("model backend error: %s", exc)
    detail = "The model backend is unavailable. GET /ready says why."
    return JSONResponse({"detail": detail}, 503)


@app.exception_handler(ApiException)
@app.exception_handler(SQLAlchemyError)
def storage_error(_, exc: Exception):
    log.error("storage error: %r", exc)
    return JSONResponse({"detail": "Storage is unavailable"}, 503)


for module in (operations, query, knowledge, admin):
    app.include_router(module.router)

# Last, so that it only sees paths no endpoint has claimed.
app.mount("/", StaticFiles(directory=UI_DIR, html=True, check_dir=False), name="ui")
