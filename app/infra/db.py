"""Relational storage: request log, tenants and API keys.

Works on PostgreSQL (production) and SQLite (local development, tests).
"""

import hashlib
import secrets
import threading
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    case,
    create_engine,
    event,
    func,
    inspect,
    literal_column,
    select,
    text,
)
from sqlalchemy.dialects import postgresql, sqlite

from app.config import settings

metadata = MetaData()

requests_table = Table(
    "requests",
    metadata,
    Column("request_id", String, primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("tenant_id", String, nullable=False),
    Column("query", Text, nullable=False),
    Column("cache_hit", Boolean, nullable=False),
    Column("cache_similarity", Float),
    Column("route", String, nullable=False),
    Column("model", String),
    Column("router_reason", String),
    Column("latency_ms", Float, nullable=False),
    Column("input_tokens", Integer, nullable=False, server_default="0"),
    Column("output_tokens", Integer, nullable=False, server_default="0"),
    Column("estimated_cost", Float, nullable=False, server_default="0"),
    Column("cache_correct", Boolean),
    Column("knowledge_version", String, nullable=False),
    Column("prompt_version", String, nullable=False),
    # Columns added after the first release must stay nullable or have a
    # server default: init_db() adds them to existing tables.
    Column("cost_saved", Float, nullable=False, server_default="0"),
    Column("router_score", Float),
    Column("escalated", Boolean),
    Column("groundedness", Float),
    Column("cache_entry_id", String),
    Column("feedback_correct", Boolean),
    Column("basis", String),
    Index("ix_requests_tenant_created", "tenant_id", "created_at"),
)

tenants_table = Table(
    "tenants",
    metadata,
    Column("tenant_id", String, primary_key=True),
    Column("knowledge_revision", Integer, nullable=False, server_default="0"),
    Column("daily_budget", Float),
)

api_keys_table = Table(
    "api_keys",
    metadata,
    Column("key_id", String, primary_key=True),
    Column("key_hash", String, nullable=False, unique=True),
    Column("tenant_id", String, nullable=False),
    Column("name", String, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("revoked_at", DateTime(timezone=True)),
)

rate_limits_table = Table(
    "rate_limits",
    metadata,
    Column("key", String, primary_key=True),
    Column("window_start", Float, nullable=False),
    Column("count", Integer, nullable=False),
)


def _engine_url(url: str) -> str:
    # Plain postgresql:// selects psycopg2 on SQLAlchemy 2.0; we ship psycopg 3.
    if url.startswith(("postgresql://", "postgres://")):
        return "postgresql+psycopg://" + url.split("://", 1)[1]
    return url


_url = _engine_url(settings.postgres_url)
engine = create_engine(
    _url,
    pool_pre_ping=True,
    connect_args={"timeout": 30} if _url.startswith("sqlite") else {"connect_timeout": 5},
)


if engine.dialect.name == "sqlite":

    @event.listens_for(engine, "connect")
    def _tune_sqlite(connection, _):
        # Readers and the writer no longer block each other, and a commit does
        # not wait for the disk. A power cut may lose the last few log rows.
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")


_SCHEMA_LOCK = 7_263_514_001  # any number that nothing else uses


def now() -> datetime:
    return datetime.now(UTC)


def init_db() -> None:
    """Create or upgrade the tables. Safe when several instances start at once."""
    with engine.begin() as connection:
        if engine.dialect.name == "postgresql":
            connection.execute(select(func.pg_advisory_xact_lock(_SCHEMA_LOCK)))
        if inspect(connection).has_table("requests"):
            # Upgrade a table created by an earlier release before its indexes
            # and queries rely on the newer columns.
            present = {c["name"] for c in inspect(connection).get_columns("requests")}
            for column in requests_table.columns:
                if column.name not in present:
                    ddl = f"{column.name} {column.type.compile(engine.dialect)}"
                    if column.server_default is not None:
                        ddl += f" NOT NULL DEFAULT {column.server_default.arg}"
                    connection.execute(text(f"ALTER TABLE requests ADD COLUMN {ddl}"))
        metadata.create_all(connection)
        for index in requests_table.indexes:
            index.create(connection, checkfirst=True)


def ping() -> None:
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))


# --- Requests ------------------------------------------------------------
def record_request(row: dict) -> None:
    with engine.begin() as connection:
        connection.execute(requests_table.insert().values(**row))


def get_request(request_id: str, tenant_id: str) -> dict | None:
    query = select(requests_table).where(
        requests_table.c.request_id == request_id,
        requests_table.c.tenant_id == tenant_id,
    )
    with engine.connect() as connection:
        row = connection.execute(query).mappings().first()
    return dict(row) if row else None


def save_feedback(request: dict, correct: bool) -> None:
    values = {"feedback_correct": correct}
    if request["cache_hit"]:
        values["cache_correct"] = correct
    with engine.begin() as connection:
        connection.execute(
            requests_table.update()
            .where(requests_table.c.request_id == request["request_id"])
            .values(**values)
        )


# --- Tenants -------------------------------------------------------------
def _insert(table):
    dialect = postgresql if engine.dialect.name == "postgresql" else sqlite
    return dialect.insert(table)


def _upsert_tenant(tenant_id: str, insert: dict, update: dict) -> None:
    statement = _insert(tenants_table).values(tenant_id=tenant_id, **insert)
    with engine.begin() as connection:
        connection.execute(
            statement.on_conflict_do_update(index_elements=["tenant_id"], set_=update)
        )


def get_tenant(tenant_id: str) -> tuple[int, float]:
    """Return (knowledge revision, daily budget)."""
    query = select(
        tenants_table.c.knowledge_revision, tenants_table.c.daily_budget
    ).where(tenants_table.c.tenant_id == tenant_id)
    with engine.connect() as connection:
        row = connection.execute(query).first()
    if row is None:
        return 0, settings.default_daily_budget
    budget = settings.default_daily_budget if row[1] is None else row[1]
    return row[0], budget


def bump_knowledge_revision(tenant_id: str) -> None:
    _upsert_tenant(
        tenant_id,
        {"knowledge_revision": 1},
        {"knowledge_revision": tenants_table.c.knowledge_revision + 1},
    )


def set_budget(tenant_id: str, daily_budget: float | None) -> None:
    _upsert_tenant(
        tenant_id, {"daily_budget": daily_budget}, {"daily_budget": daily_budget}
    )


def spent_today(tenant_id: str) -> float:
    midnight = now().replace(hour=0, minute=0, second=0, microsecond=0)
    query = select(func.sum(requests_table.c.estimated_cost)).where(
        requests_table.c.tenant_id == tenant_id,
        requests_table.c.created_at >= midnight,
    )
    with engine.connect() as connection:
        return connection.execute(query).scalar() or 0.0


# --- Rate limits ---------------------------------------------------------
def count_request(key: str, window_seconds: int) -> tuple[int, float]:
    """Count one request. Returns the count in this window and its seconds left.

    Kept in the database, so all processes share one count and it survives a restart.
    """
    t = rate_limits_table.c
    moment = now().timestamp()
    expired = t.window_start <= moment - window_seconds
    statement = (
        _insert(rate_limits_table)
        .values(key=key, window_start=moment, count=1)
        .on_conflict_do_update(
            index_elements=["key"],
            set_={
                "count": case((expired, 1), else_=t.count + 1),
                "window_start": case((expired, moment), else_=t.window_start),
            },
        )
        .returning(t.count, t.window_start)
    )
    with engine.begin() as connection:
        count, start = connection.execute(statement).one()
    return count, max(0.0, start + window_seconds - moment)


def purge_rate_limits() -> None:
    old = now().timestamp() - 86400
    with engine.begin() as connection:
        connection.execute(
            rate_limits_table.delete().where(rate_limits_table.c.window_start < old)
        )


_document_locks = [threading.Lock() for _ in range(64)]


@contextmanager
def document_lock(tenant_id: str, name: str):
    """Serialise writers of one document, across API replicas on PostgreSQL."""
    digest = hashlib.sha256(f"{tenant_id}/{name}".encode()).digest()
    with _document_locks[digest[0] % len(_document_locks)]:
        if engine.dialect.name != "postgresql":
            yield
            return
        key = int.from_bytes(digest[:8], "big", signed=True)
        with engine.begin() as connection:
            connection.execute(select(func.pg_advisory_xact_lock(key)))
            yield


# --- API keys ------------------------------------------------------------
def _hash(key: str) -> str:
    # Keys carry 256 bits of randomness, so a fast hash is sufficient.
    return hashlib.sha256(key.encode()).hexdigest()


def create_api_key(tenant_id: str, name: str) -> tuple[str, str]:
    key_id, key = uuid4().hex, "rcr_" + secrets.token_urlsafe(32)
    with engine.begin() as connection:
        connection.execute(
            api_keys_table.insert().values(
                key_id=key_id,
                key_hash=_hash(key),
                tenant_id=tenant_id,
                name=name,
                created_at=now(),
            )
        )
    return key_id, key


def tenant_for_key(key: str) -> str | None:
    query = select(api_keys_table.c.tenant_id).where(
        api_keys_table.c.key_hash == _hash(key), api_keys_table.c.revoked_at.is_(None)
    )
    with engine.connect() as connection:
        return connection.execute(query).scalar()


def list_api_keys() -> list[dict]:
    columns = [c for c in api_keys_table.columns if c.name != "key_hash"]
    query = select(*columns).order_by(api_keys_table.c.created_at)
    with engine.connect() as connection:
        return [dict(row) for row in connection.execute(query).mappings()]


def revoke_api_key(key_id: str) -> bool:
    with engine.begin() as connection:
        result = connection.execute(
            api_keys_table.update()
            .where(
                api_keys_table.c.key_id == key_id,
                api_keys_table.c.revoked_at.is_(None),
            )
            .values(revoked_at=now())
        )
        return result.rowcount > 0


# --- Analytics -----------------------------------------------------------
def usage_stats(tenant_id: str, days: int) -> dict:
    r = requests_table.c
    today = now().replace(hour=0, minute=0, second=0, microsecond=0)
    since = today - timedelta(days=days - 1)
    scope = (r.tenant_id == tenant_id, r.created_at >= since)

    def count_if(condition):
        return func.coalesce(func.sum(case((condition, 1), else_=0)), 0)

    with engine.connect() as connection:
        totals = dict(
            connection.execute(
                select(
                    func.count().label("requests"),
                    count_if(r.cache_hit).label("cache_hits"),
                    count_if(r.escalated).label("escalations"),
                    count_if(r.feedback_correct.is_(True)).label("feedback_good"),
                    count_if(r.feedback_correct.is_(False)).label("feedback_bad"),
                    func.coalesce(func.sum(r.estimated_cost), 0.0).label("cost"),
                    func.coalesce(func.sum(r.cost_saved), 0.0).label("cost_saved"),
                    func.coalesce(func.sum(r.input_tokens), 0).label("input_tokens"),
                    func.coalesce(func.sum(r.output_tokens), 0).label("output_tokens"),
                ).where(*scope)
            )
            .mappings()
            .one()
        )
        day = func.date(func.timezone(literal_column("'UTC'"), r.created_at))
        if engine.dialect.name == "sqlite":
            day = func.date(r.created_at)
        by_day: dict[str, dict[str, int]] = {}
        for date, route, count in connection.execute(
            select(day, r.route, func.count()).where(*scope).group_by(day, r.route)
        ):
            by_day.setdefault(str(date), {})[route] = count

        latency = {}
        for route, count in connection.execute(
            select(r.route, func.count()).where(*scope).group_by(r.route)
        ).all():
            ordered = (
                select(r.latency_ms).where(*scope, r.route == route).order_by(r.latency_ms)
            )
            latency[route] = {
                "requests": count,
                **{
                    f"p{p}_ms": connection.execute(
                        ordered.offset(max(0, -(-count * p // 100) - 1)).limit(1)
                    ).scalar()
                    for p in (50, 95)
                },
            }
        basis = {
            name: count
            for name, count in connection.execute(
                select(r.basis, func.count())
                .where(*scope, r.basis.is_not(None))
                .group_by(r.basis)
            )
        }
        recent = [
            dict(row)
            for row in connection.execute(
                select(
                    r.request_id, r.created_at, r.query, r.route, r.model,
                    r.router_reason, r.latency_ms, r.estimated_cost, r.cost_saved,
                    r.feedback_correct, r.basis,
                )
                .where(*scope)
                .order_by(r.created_at.desc())
                .limit(20)
            ).mappings()
        ]

    dates = [(since + timedelta(days=i)).date().isoformat() for i in range(days)]
    return {
        "tenant_id": tenant_id,
        "days": days,
        "totals": totals,
        "daily": [{"date": d, "routes": by_day.get(d, {})} for d in dates],
        "latency": latency,
        "basis": basis,
        "recent": recent,
    }
