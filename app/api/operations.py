import logging
from pathlib import Path

from fastapi import APIRouter, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.infra import db
from app.infra.providers import ProviderError, provider
from app.infra.vector_store import vector_store
from app.schemas import HealthResponse

log = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent.parent / "static"

router = APIRouter(tags=["operations"])


@router.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")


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


@router.get("/metrics")
def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
