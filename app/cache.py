from datetime import (
    datetime,
    timezone,
)

from app.config import settings
from app.embeddings import embed_text
from app.qdrant_store import vector_store


def lookup(
    query: str,
    tenant_id: str,
):

    query_vector = embed_text(query)

    points = vector_store.search(

        settings.cache_collection,

        query_vector,

        3,
    )

    now = datetime.now(timezone.utc)

    for point in points:

        payload = point.payload or {}

        # Tenant isolation
        if payload.get(
            "tenant_id"
        ) != tenant_id:

            continue

        # Knowledge version
        if payload.get(
            "knowledge_version"
        ) != settings.knowledge_version:

            continue

        # Prompt version
        if payload.get(
            "prompt_version"
        ) != settings.prompt_version:

            continue

        # TTL
        created = payload.get(
            "created_at"
        )

        if created:

            try:

                created_at = (
                    datetime
                    .fromisoformat(created)
                )

                age = (
                    now - created_at
                ).total_seconds()

                if age > settings.cache_ttl_seconds:

                    continue

            except ValueError:

                pass

        similarity = float(
            point.score
        )

        # Semantic threshold
        if similarity >= (
            settings.cache_similarity_threshold
        ):

            return {

                "answer": payload.get(
                    "answer",
                    "",
                ),

                "score": similarity,

                "model": payload.get(
                    "model"
                ),
            }, query_vector

    return None, query_vector


def store(
    query: str,
    answer: str,
    model: str,
    tenant_id: str,
    vector=None,
):

    if vector is None:

        vector = embed_text(query)

    vector_store.upsert_cache(

        vector,

        {

            "query": query,

            "answer": answer,

            "model": model,

            "tenant_id": tenant_id,

            "knowledge_version": (
                settings.knowledge_version
            ),

            "prompt_version": (
                settings.prompt_version
            ),

            "created_at": (
                datetime.now(
                    timezone.utc
                ).isoformat()
            ),
        },
    )