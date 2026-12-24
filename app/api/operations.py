import logging

from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.config import settings
from app.infra import db, web
from app.infra.providers import ProviderError, provider
from app.infra.startup import prepare_storage
from app.infra.vector_store import vector_store
from app.schemas import HealthResponse

log = logging.getLogger(__name__)

router = APIRouter(tags=["operations"])


@router.get("/health", response_model=HealthResponse)
def health():
    """Liveness: the process is up."""
    return HealthResponse(status="ok")


@router.get("/ready", response_model=HealthResponse)
def ready(response: Response):
    """Readiness: every dependency works and the models are present."""

    def models():
        missing = provider.missing_models()
        if missing:
            raise ProviderError("missing models: " + ", ".join(missing))

    services = {}
    try:
        prepare_storage()
    except Exception:
        log.warning("storage is not prepared", exc_info=True)
    checks = {"database": db.ping, "qdrant": vector_store.ping, "models": models}
    for name, check in checks.items():
        try:
            check()
            services[name] = "ok"
        except ProviderError as exc:
            services[name] = str(exc)
        except Exception as exc:
            log.warning("%s is not ready: %r", name, exc)
            services[name] = "unavailable"
    healthy = all(state == "ok" for state in services.values())
    response.status_code = 200 if healthy else 503
    return HealthResponse(status="ok" if healthy else "degraded", services=services)


@router.get("/v1/info")
def info():
    """What the web UI needs to know before anybody has signed in."""
    return {
        "name": settings.app_name,
        "auth_required": settings.auth_enabled,
        "answer_mode": settings.answer_mode,
        "web_search": web.enabled(),
        "models": {
            "small": {"name": settings.small_model, "provider": settings.small_provider},
            "large": {"name": settings.large_model, "provider": settings.large_provider},
            "embedding": {
                "name": settings.embedding_model,
                "provider": settings.embedding_provider,
            },
        },
    }


@router.get("/metrics")
def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
