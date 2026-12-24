"""Authentication, tenant resolution and rate limiting."""

import secrets
import threading
import time
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException

from app.config import settings
from app.infra import db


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


class RateLimiter:
    """Token bucket per tenant, held in this process."""

    def __init__(self):
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def check(self, tenant_id: str) -> None:
        limit = settings.rate_limit_per_minute
        if limit <= 0:
            return
        with self._lock:
            now = time.monotonic()
            tokens, last = self._buckets.get(tenant_id, (float(limit), now))
            tokens = min(limit, tokens + (now - last) * limit / 60)
            if tokens < 1:
                wait = int((1 - tokens) * 60 / limit) + 1
                raise HTTPException(
                    429, "Rate limit exceeded", headers={"Retry-After": str(wait)}
                )
            self._buckets[tenant_id] = (tokens - 1, now)
            if len(self._buckets) > 10_000:
                # A bucket idle for a minute is full again, same as a new one.
                self._buckets = {
                    k: v for k, v in self._buckets.items() if now - v[1] < 60
                }


rate_limiter = RateLimiter()
