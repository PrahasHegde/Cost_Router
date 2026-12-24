from app.config import settings
from app.infra.providers import provider
from app.infra.vector_store import vector_store


def retrieve(query: str, tenant_id: str) -> list[dict]:
    """The tenant's most relevant chunks, best first, weak matches dropped."""
    vector = provider.embed_query(settings.query_instruction + query)
    points = vector_store.search_documents(
        tenant_id, vector, query, settings.retrieval_top_k
    )
    return [
        {
            "document": point.payload["document"],
            "chunk_id": point.payload["chunk_id"],
            "text": point.payload["text"],
            "score": float(point.score),
        }
        for point in points
        if point.score >= settings.retrieval_min_score
    ]
