from sqlalchemy import (
    create_engine,
    text,
)

from app.config import settings


engine = create_engine(
    settings.postgres_url,
    pool_pre_ping=True,
)


def init_db():

    with engine.begin() as connection:

        connection.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS requests (

                    request_id TEXT PRIMARY KEY,

                    created_at TIMESTAMPTZ NOT NULL,

                    tenant_id TEXT NOT NULL,

                    query TEXT NOT NULL,

                    cache_hit BOOLEAN NOT NULL,

                    cache_similarity DOUBLE PRECISION,

                    route TEXT NOT NULL,

                    model TEXT,

                    router_reason TEXT,

                    latency_ms DOUBLE PRECISION NOT NULL,

                    input_tokens INTEGER NOT NULL DEFAULT 0,

                    output_tokens INTEGER NOT NULL DEFAULT 0,

                    estimated_cost DOUBLE PRECISION
                        NOT NULL DEFAULT 0,

                    cache_correct BOOLEAN,

                    knowledge_version TEXT NOT NULL,

                    prompt_version TEXT NOT NULL
                )
                """
            )
        )


def record_request(
    row: dict,
):

    with engine.begin() as connection:

        connection.execute(

            text(
                """
                INSERT INTO requests (

                    request_id,
                    created_at,
                    tenant_id,
                    query,
                    cache_hit,
                    cache_similarity,
                    route,
                    model,
                    router_reason,
                    latency_ms,
                    input_tokens,
                    output_tokens,
                    estimated_cost,
                    cache_correct,
                    knowledge_version,
                    prompt_version

                )

                VALUES (

                    :request_id,
                    :created_at,
                    :tenant_id,
                    :query,
                    :cache_hit,
                    :cache_similarity,
                    :route,
                    :model,
                    :router_reason,
                    :latency_ms,
                    :input_tokens,
                    :output_tokens,
                    :estimated_cost,
                    :cache_correct,
                    :knowledge_version,
                    :prompt_version

                )

                ON CONFLICT (
                    request_id
                ) DO NOTHING
                """
            ),

            row,
        )


def mark_cache_feedback(
    request_id: str,
    correct: bool,
) -> bool:

    with engine.begin() as connection:

        result = connection.execute(

            text(
                """
                UPDATE requests

                SET cache_correct = :correct

                WHERE request_id = :request_id

                AND cache_hit = TRUE
                """
            ),

            {
                "request_id": request_id,
                "correct": correct,
            },
        )

        return result.rowcount > 0