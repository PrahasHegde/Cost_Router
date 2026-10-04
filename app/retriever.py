from app.config import settings
from app.embeddings import embed_text
from app.qdrant_store import vector_store


def retrieve(
    query: str,
):

    query_vector = embed_text(query)

    points = vector_store.search(

        settings.document_collection,

        query_vector,

        settings.retrieval_top_k,
    )

    results = []

    for point in points:

        payload = point.payload or {}

        results.append({

            "document": payload.get(
                "document",
                "unknown",
            ),

            "chunk_id": payload.get(
                "chunk_id",
                str(point.id),
            ),

            "text": payload.get(
                "text",
                "",
            ),

            "score": float(point.score),
        })

    return results, query_vector