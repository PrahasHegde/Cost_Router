"""Vector storage.

The document collection answers: what knowledge is relevant?
The cache collection answers: have we already answered an equivalent question?

Every read and delete is filtered by tenant inside Qdrant. Filtering after the
search would let one busy tenant push another tenant's results out of the top k.
"""

import re
import threading
import time
from contextlib import nullcontext
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HasIdCondition,
    IdfCorpusParams,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    Range,
    SearchParams,
    SparseVectorParams,
    VectorParams,
)

from app.config import settings
from app.infra.keywords import document_vector, query_vector

KEYWORDS = "keywords"  # name of the sparse vector
CANDIDATES = 30  # per search method, before they are combined


def _match(**fields) -> list[FieldCondition]:
    return [
        FieldCondition(key=key, match=MatchValue(value=value))
        for key, value in fields.items()
    ]


class VectorStore:
    def __init__(self):
        url = settings.qdrant_url
        self.remote = url.startswith(("http://", "https://"))
        if self.remote:
            self.client = QdrantClient(
                url=url,
                api_key=settings.qdrant_api_key or None,
                timeout=10,
            )
        elif url == ":memory:":
            self.client = QdrantClient(location=url)
        else:
            self.client = QdrantClient(path=url, force_disable_check_same_thread=True)
        # Embedded Qdrant is not safe for concurrent use.
        self._lock = nullcontext() if self.remote else threading.RLock()

        # Vectors from different embedding models are not comparable, even at
        # equal dimensions, so each model gets its own collections.
        suffix = re.sub(r"\W+", "_", settings.embedding_model).strip("_")
        self.documents = f"{settings.document_collection}__{suffix}"
        if settings.hybrid_search:
            self.documents += "__hybrid"
        self.cache = f"{settings.cache_collection}__{suffix}"

    def ensure_all(self) -> None:
        with self._lock:
            for name in (self.documents, self.cache):
                if not self.client.collection_exists(name):
                    try:
                        self.client.create_collection(
                            collection_name=name,
                            vectors_config=VectorParams(
                                size=settings.embedding_dimension,
                                distance=Distance.COSINE,
                            ),
                            sparse_vectors_config=(
                                {KEYWORDS: SparseVectorParams(modifier=Modifier.IDF)}
                                if name == self.documents and settings.hybrid_search
                                else None
                            ),
                        )
                    except UnexpectedResponse as exc:
                        if exc.status_code != 409:  # another instance was faster
                            raise
                if self.remote:
                    # Every field that is filtered on. Servers in strict mode
                    # reject filters without an index.
                    present = self.client.get_collection(name).payload_schema
                    for field, kind in self._indexes(name).items():
                        if field not in present:
                            self.client.create_payload_index(name, field, kind)

    def _indexes(self, collection: str) -> dict[str, PayloadSchemaType]:
        keyword = PayloadSchemaType.KEYWORD
        if collection == self.documents:
            return dict.fromkeys(("tenant_id", "document", "revision"), keyword)
        return {
            "tenant_id": keyword,
            "version": keyword,
            "expires_at": PayloadSchemaType.FLOAT,
        }

    def ping(self) -> None:
        with self._lock:
            self.client.get_collections()

    def _search(self, collection, vector, conditions, limit, **options):
        def search():
            return self.client.query_points(
                collection_name=collection,
                query=vector,
                query_filter=Filter(must=conditions),
                limit=limit,
                with_payload=True,
                **options,
            ).points

        with self._lock:
            try:
                return search()
            except ResponseHandlingException:
                # Typically an idle connection that the server has closed.
                return search()

    def _delete(self, collection, conditions):
        with self._lock:
            self.client.delete(
                collection, FilterSelector(filter=Filter(must=conditions)), wait=True
            )

    # --- Documents -------------------------------------------------------
    def search_documents(self, tenant_id: str, vector, text: str, limit: int):
        """The best chunks first. Scores are always cosine similarities."""
        own = _match(tenant_id=tenant_id)
        if not settings.hybrid_search:
            return self._search(self.documents, vector, own, limit)

        similar = self._search(self.documents, vector, own, CANDIDATES)
        keywords = query_vector(text)
        if not keywords.indices:  # nothing but filler words
            return similar[:limit]
        matching = self._search(
            self.documents,
            keywords,
            own,
            CANDIDATES,
            using=KEYWORDS,
            # How rare a word is must depend on this tenant's documents only.
            search_params=SearchParams(idf=IdfCorpusParams(corpus=Filter(must=own))),
        )
        # Reciprocal rank fusion: the two scores are not comparable, ranks are.
        fused: dict = {}
        for ranking in (similar, matching):
            for rank, point in enumerate(ranking, 1):
                fused[point.id] = fused.get(point.id, 0) + 1 / (60 + rank)
        best = sorted(fused, key=fused.get, reverse=True)[:limit]

        points = {point.id: point for point in similar}
        missing = [i for i in best if i not in points]  # found by keywords only
        if missing:
            only = [*own, HasIdCondition(has_id=missing)]
            for point in self._search(self.documents, vector, only, len(missing)):
                points[point.id] = point
        return [points[i] for i in best if i in points]

    def replace_document(
        self, tenant_id: str, document: str, points: list[tuple[list[float], dict]]
    ) -> None:
        """Write the new chunks first, then drop the old ones.

        A failure half way leaves duplicates rather than a missing document.
        Callers must hold db.document_lock(), or two writers would delete each
        other's chunks.
        """
        revision = uuid4().hex
        structs = [
            PointStruct(
                id=str(uuid4()),
                vector=(
                    {"": vector, KEYWORDS: document_vector(payload["text"])}
                    if settings.hybrid_search
                    else vector
                ),
                payload={
                    **payload,
                    "tenant_id": tenant_id,
                    "document": document,
                    "revision": revision,
                },
            )
            for vector, payload in points
        ]
        with self._lock:
            for start in range(0, len(structs), 128):
                self.client.upsert(
                    self.documents, structs[start : start + 128], wait=True
                )
            self.client.delete(
                self.documents,
                FilterSelector(
                    filter=Filter(
                        must=_match(tenant_id=tenant_id, document=document),
                        must_not=_match(revision=revision),
                    )
                ),
                wait=True,
            )

    def delete_document(self, tenant_id: str, document: str) -> None:
        self._delete(self.documents, _match(tenant_id=tenant_id, document=document))

    def mark_complete(self, tenant_id: str, document: str, content_hash: str) -> None:
        with self._lock:
            self.client.set_payload(
                self.documents,
                {"content_hash": content_hash},
                points=Filter(must=_match(tenant_id=tenant_id, document=document)),
                wait=True,
            )

    def get_document(self, tenant_id: str, document: str) -> dict | None:
        """Chunk count and content hash of one document, or None."""
        only = Filter(must=_match(tenant_id=tenant_id, document=document))
        with self._lock:
            points, _ = self.client.scroll(
                self.documents, scroll_filter=only, limit=1, with_payload=["content_hash"]
            )
            if not points:
                return None
            chunks = self.client.count(self.documents, count_filter=only).count
        return {"chunks": chunks, "content_hash": points[0].payload.get("content_hash")}

    def list_documents(self, tenant_id: str) -> dict[str, int]:
        """Map document name to its chunk count."""
        found: dict[str, int] = {}
        offset = None
        while True:
            with self._lock:
                points, offset = self.client.scroll(
                    self.documents,
                    scroll_filter=Filter(must=_match(tenant_id=tenant_id)),
                    limit=1000,
                    offset=offset,
                    with_payload=["document"],
                )
            for point in points:
                name = point.payload["document"]
                found[name] = found.get(name, 0) + 1
            if offset is None:
                return found

    # --- Semantic cache --------------------------------------------------
    def search_cache(self, tenant_id: str, version: str, vector, limit: int):
        fresh = FieldCondition(key="expires_at", range=Range(gt=time.time()))
        conditions = [*_match(tenant_id=tenant_id, version=version), fresh]
        return self._search(self.cache, vector, conditions, limit)

    def add_cache(self, vector, payload: dict) -> str:
        entry_id = str(uuid4())
        with self._lock:
            self.client.upsert(
                self.cache,
                [PointStruct(id=entry_id, vector=vector, payload=payload)],
                wait=True,
            )
        return entry_id

    def delete_cache_entry(self, entry_id: str) -> None:
        with self._lock:
            self.client.delete(self.cache, [entry_id], wait=True)

    def clear_cache(self, tenant_id: str) -> None:
        self._delete(self.cache, _match(tenant_id=tenant_id))

    def purge_expired(self) -> None:
        expired = FieldCondition(key="expires_at", range=Range(lte=time.time()))
        self._delete(self.cache, [expired])


vector_store = VectorStore()
