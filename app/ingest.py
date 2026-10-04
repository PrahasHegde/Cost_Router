from app.chunking import load_chunks
import uuid
from app.config import settings

from app.embeddings import embed_text

from app.qdrant_store import vector_store


def ingest() -> int:

    vector_store.ensure_all()

    chunks = load_chunks(

        "data/documents",

        settings.chunk_size,

        settings.chunk_overlap,
    )

    for chunk in chunks:
        vector = embed_text(
            chunk.text
    )

    # Generate a fresh UUID for Qdrant
    qdrant_id = str(uuid.uuid4())

    vector_store.upsert_document(
        vector=vector,
        payload={
            "document": chunk.document,
            "chunk_id": chunk.chunk_id,  # Safe to keep the string here!
            "text": chunk.text,
            "knowledge_version": (
                settings.knowledge_version
            ),
        },
        point_id=qdrant_id,  # Pass the new UUID here
    )

    return len(chunks)