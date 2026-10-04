""" The document collection answers:

What knowledge is relevant?

The cache collection answers:

Have we already answered a semantically equivalent question? """

from uuid import uuid4

from qdrant_client import QdrantClient

from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)

from app.config import settings


class VectorStore:

    def __init__(self):

        self.client = QdrantClient(
            url=settings.qdrant_url
        )


    def ensure_collection(
        self,
        name: str,
        dimension: int,
    ):

        collections = (
            self.client
            .get_collections()
            .collections
        )

        existing = {
            collection.name
            for collection in collections
        }

        if name not in existing:

            self.client.create_collection(

                collection_name=name,

                vectors_config=VectorParams(

                    size=dimension,

                    distance=Distance.COSINE,
                ),
            )


    def ensure_all(self):

        self.ensure_collection(

            settings.document_collection,

            settings.embedding_dimension,
        )

        self.ensure_collection(

            settings.cache_collection,

            settings.embedding_dimension,
        )


    def search(
        self,
        collection: str,
        vector: list[float],
        limit: int = 5,
    ):

        result = self.client.query_points(

            collection_name=collection,

            query=vector,

            limit=limit,

            with_payload=True,
        )

        return result.points


    def upsert_document(
        self,
        vector,
        payload,
        point_id=None,
    ):

        self.client.upsert(

            collection_name=(
                settings.document_collection
            ),

            points=[

                PointStruct(

                    id=point_id or str(uuid4()),

                    vector=vector,

                    payload=payload,
                )
            ],
        )


    def upsert_cache(
        self,
        vector,
        payload,
        point_id=None,
    ):

        self.client.upsert(

            collection_name=(
                settings.cache_collection
            ),

            points=[

                PointStruct(

                    id=point_id or str(uuid4()),

                    vector=vector,

                    payload=payload,
                )
            ],
        )


vector_store = VectorStore()