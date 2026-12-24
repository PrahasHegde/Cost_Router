"""Application start-up. The endpoints live in app/api/."""

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from qdrant_client.http.exceptions import ApiException
from sqlalchemy.exc import SQLAlchemyError

from app.api import admin, knowledge, operations, query
from app.config import settings
from app.infra import db
from app.infra.logs import configure_logging
from app.infra.providers import ProviderError
from app.infra.vector_store import vector_store
from app.pipeline.verifier import get_verifier

log = logging.getLogger(__name__)
PURGE_INTERVAL_SECONDS = 3600


def _purge_loop(stop: threading.Event) -> None:
    while not stop.wait(PURGE_INTERVAL_SECONDS):
        try:
            vector_store.purge_expired()
        except Exception:
            log.exception("could not purge expired cache entries")


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_logging()
    db.init_db()
    vector_store.ensure_all()
    get_verifier()  # fail now rather than on the first request
    if not settings.auth_enabled:
        log.warning("ADMIN_API_KEY is not set: the API is open to anyone who can reach it")
    stop = threading.Event()
    threading.Thread(target=_purge_loop, args=(stop,), daemon=True).start()
    yield
    stop.set()


app = FastAPI(title=settings.app_name, version="3.0.0", lifespan=lifespan)


@app.exception_handler(ProviderError)
def provider_error(_, exc: ProviderError):
    log.error("model backend error: %s", exc)
    return JSONResponse({"detail": "The model backend is unavailable"}, 503)


@app.exception_handler(ApiException)
@app.exception_handler(SQLAlchemyError)
def storage_error(_, exc: Exception):
    log.error("storage error: %r", exc)
    return JSONResponse({"detail": "Storage is unavailable"}, 503)


for module in (operations, query, knowledge, admin):
    app.include_router(module.router)
