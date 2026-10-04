from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=8000,
    )

    tenant_id: str = "default"


class Source(BaseModel):

    document: str

    chunk_id: str

    score: float


class QueryResponse(BaseModel):

    request_id: str

    answer: str

    cache_hit: bool

    cache_similarity: float | None = None

    route: str

    model: str | None = None

    router_reason: str | None = None

    latency_ms: float

    estimated_cost: float

    input_tokens: int = 0

    output_tokens: int = 0

    sources: list[Source] = []


class FeedbackRequest(BaseModel):

    request_id: str

    cache_correct: bool


class HealthResponse(BaseModel):

    status: str

    services: dict[str, Any]