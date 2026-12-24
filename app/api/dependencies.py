"""Authentication, tenant resolution and rate limiting."""

import math
import secrets
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException

from app.config import settings
from app.infra import db
from app.infra.startup import prepare_storage


@dataclass
class Principal:
    is_admin: bool
    tenant_id: str | None  # None: may act for any tenant

    def resolve(self, requested: str | None) -> str:
        """The tenant this call acts on. Callers cannot pick someone else's."""
        if self.tenant_id is None:
            return requested or "default"
        if requested and requested != self.tenant_id:
            raise HTTPException(403, "This API key belongs to a different tenant")
        return self.tenant_id


def authenticate(
    x_api_key: str | None = Header(None),
    authorization: str | None = Header(None),
) -> Principal:
    prepare_storage()
    if not settings.auth_enabled:
        return Principal(is_admin=True, tenant_id=None)
    key = x_api_key
    if not key and authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    if key:
        if secrets.compare_digest(key.encode(), settings.admin_api_key.encode()):
            return Principal(is_admin=True, tenant_id=None)
        tenant_id = db.tenant_for_key(key)
        if tenant_id:
            return Principal(is_admin=False, tenant_id=tenant_id)
    raise HTTPException(
        401, "Missing or invalid API key", headers={"WWW-Authenticate": "Bearer"}
    )


def require_admin(principal: Principal = Depends(authenticate)) -> Principal:
    if not principal.is_admin:
        raise HTTPException(403, "Admin key required")
    return principal


def check_rate_limit(tenant_id: str) -> None:
    limit = settings.rate_limit_per_minute
    if limit <= 0:
        return
    count, seconds_left = db.count_request(f"tenant:{tenant_id}", window_seconds=60)
    if count > limit:
        wait = str(math.ceil(seconds_left) or 1)
        raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": wait})
