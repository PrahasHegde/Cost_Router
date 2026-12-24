"""Document ingestion: chunk, embed and index, idempotently."""

import hashlib
from pathlib import Path

from app.config import settings
from app.infra.db import bump_knowledge_revision, document_lock
from app.infra.providers import provider
from app.infra.vector_store import vector_store
from app.knowledge.chunking import chunk_text
from app.knowledge.extract import SUPPORTED, UnreadableDocument, extract_text

EMBED_BATCH = 32
INDEX_VERSION = 2  # raise it when chunking or app/infra/keywords.py changes


def _content_hash(text: str) -> str:
    recipe = f"{INDEX_VERSION}:{settings.chunk_size}:{settings.chunk_overlap}:{text}"
    return hashlib.sha256(recipe.encode()).hexdigest()


def index_document(tenant_id: str, name: str, text: str) -> dict:
    """Create or replace one document. Unchanged content is skipped.

    The content hash is written last. If anything fails before that, a retry
    sees a mismatch and repeats the whole update, including invalidation.
    """
    content_hash = _content_hash(text)
    existing = vector_store.get_document(tenant_id, name)
    if existing and existing["content_hash"] == content_hash:
        return {"document": name, "chunks": existing["chunks"], "status": "unchanged"}

    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise ValueError("document contains no text")
    vectors = []
    for start in range(0, len(chunks), EMBED_BATCH):
        vectors += provider.embed(chunks[start : start + EMBED_BATCH])
    points = [
        (vector, {"chunk_id": f"{name}#{index}", "text": chunk})
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
    ]

    with document_lock(tenant_id, name):
        vector_store.replace_document(tenant_id, name, points)
        knowledge_changed(tenant_id)
        vector_store.mark_complete(tenant_id, name, content_hash)
    status = "updated" if existing else "created"
    return {"document": name, "chunks": len(chunks), "status": status}


def remove_document(tenant_id: str, name: str) -> bool:
    with document_lock(tenant_id, name):
        if vector_store.get_document(tenant_id, name) is None:
            return False
        # Invalidate on both sides of the deletion: before, because a retry
        # after a failure finds no document and would skip it; after, for
        # answers that were generated in between.
        bump_knowledge_revision(tenant_id)
        vector_store.delete_document(tenant_id, name)
        knowledge_changed(tenant_id)
    return True


def knowledge_changed(tenant_id: str) -> None:
    """Invalidate the tenant's cached answers.

    The revision bump is what guarantees correctness: a request that started
    before the change stores its answer under the old revision, where nobody
    looks. Clearing merely frees the space.
    """
    bump_knowledge_revision(tenant_id)
    vector_store.clear_cache(tenant_id)


def ingest_directory(directory: str, tenant_id: str) -> list[dict]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"no such directory: {directory}")
    results = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in SUPPORTED:
            continue
        name = path.relative_to(root).as_posix()
        try:
            text = extract_text(name, path.read_bytes())
        except UnreadableDocument as exc:  # one bad file must not stop the others
            results.append(
                {"document": name, "chunks": 0, "status": "skipped", "reason": str(exc)}
            )
            continue
        results.append(index_document(tenant_id, name, text))
    return results
