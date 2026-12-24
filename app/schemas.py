from datetime import datetime
from typing import Annotated, Literal

from pydantic import AliasChoices, BaseModel, BeforeValidator, Field, StringConstraints

# PostgreSQL cannot store NUL characters in text.
NoNul = BeforeValidator(lambda v: v.replace("\0", "") if isinstance(v, str) else v)

TenantId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.-]{1,64}$")]
DocumentName = Annotated[
    str, NoNul, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: Annotated[str, NoNul] = Field(max_length=100_000)


class QueryRequest(BaseModel):
    query: Annotated[
        str,
        NoNul,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=8000),
    ]
    tenant_id: TenantId | None = Field(
        None, description="Defaults to the API key's tenant, or 'default' without auth."
    )
    use_cache: bool = True
    mode: Literal["auto", "documents", "web"] | None = Field(
        None,
        description="auto uses documents, then the web and general knowledge. "
        "documents and web use only that source. "
        "Defaults to ANSWER_MODE.",
    )
    history: list[Message] = Field(
        [], max_length=50, description="Earlier messages, so that follow-ups work"
    )


class Source(BaseModel):
    document: str
    chunk_id: str
    score: float
    text: str = Field("", description="The passage the answer was based on")
    url: str | None = Field(None, description="Only for web results")


class QueryResponse(BaseModel):
    request_id: str
    answer: str
    cache_hit: bool
    cache_similarity: float | None = None
    cache_entry_id: str | None = None
    route: str = Field(description="cache, small, large or none")
    basis: str = Field(
        "documents",
        description="documents, web, general (the model's own knowledge) or none "
        "(not found)",
    )
    searched_at: datetime | None = Field(
        None, description="When the web results behind the answer were found"
    )
    question: str | None = Field(
        None, description="How a follow-up was understood, if it was rewritten"
    )
    model: str | None = None
    router_reason: str | None = None
    router_score: float | None = None
    escalated: bool = False
    groundedness: float | None = None
    latency_ms: float
    estimated_cost: float
    cost_saved: float = Field(description="Compared with always using the large model")
    input_tokens: int = 0
    output_tokens: int = 0
    sources: list[Source] = []


class FeedbackRequest(BaseModel):
    request_id: str
    correct: bool = Field(validation_alias=AliasChoices("correct", "cache_correct"))
    tenant_id: TenantId | None = None


class DocumentRequest(BaseModel):
    name: DocumentName
    text: Annotated[str, NoNul] = Field(min_length=1)
    tenant_id: TenantId | None = None


class ApiKeyRequest(BaseModel):
    tenant_id: TenantId
    name: Annotated[str, NoNul] = Field(min_length=1, max_length=100)


class ApiKeyInfo(BaseModel):
    key_id: str
    tenant_id: str
    name: str
    created_at: datetime
    revoked_at: datetime | None


class BudgetRequest(BaseModel):
    daily_budget: float | None = Field(
        None, ge=0, description="USD per UTC day. 0 = unlimited, null = default."
    )


class HealthResponse(BaseModel):
    status: str
    services: dict[str, str] = {}
