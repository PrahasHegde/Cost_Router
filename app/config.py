from functools import lru_cache
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration. Every field can be set as an environment variable."""

    # --- Application -----------------------------------------------------
    app_name: str = "RAG Cost Router"
    environment: Literal["development", "production"] = "development"
    log_level: str = "INFO"

    # --- Security --------------------------------------------------------
    # Setting an admin key switches authentication on for every endpoint
    # except health and metrics. It is mandatory in production.
    admin_api_key: str = ""
    rate_limit_per_minute: int = 60  # per tenant and per process; 0 disables

    # --- Infrastructure --------------------------------------------------
    # A server URL, a local directory (embedded Qdrant) or ":memory:".
    qdrant_url: str = "http://qdrant:6333"
    # Any SQLAlchemy URL. PostgreSQL and SQLite are supported.
    postgres_url: str = "postgresql://rag:rag@postgres:5432/rag"
    ollama_url: str = "http://ollama:11434"

    # --- Models ----------------------------------------------------------
    embedding_model: str = "qwen3-embedding:0.6b"
    embedding_dimension: int = 1024
    # Keep the embedding model off the GPU. On a small GPU it would otherwise be
    # evicted by the chat models, and every cache hit would wait for a reload.
    # Set to false for faster bulk ingestion if all models fit in VRAM.
    embedding_on_cpu: bool = True
    ollama_keep_alive: str = "30m"
    # On a small GPU the two chat models may not fit together, and every switch
    # between them costs seconds. Limiting the large model's GPU layers and the
    # context size keeps both loaded. -1 = let Ollama decide.
    large_gpu_layers: int = -1
    ollama_context_tokens: int = 4096
    small_model: str = "qwen3:1.7b"
    # Not plain "qwen3:4b": that build always reasons out loud, which is slow and
    # leaks into the answer.
    large_model: str = "qwen3:4b-instruct"
    # Each tier can use Ollama or any OpenAI-compatible API, so "small" can
    # be a local model while "large" is a hosted one.
    small_provider: Literal["ollama", "openai"] = "ollama"
    large_provider: Literal["ollama", "openai"] = "ollama"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_logprobs: bool = False  # enable if the API supports it
    small_max_tokens: int = 256
    large_max_tokens: int = 512
    generation_timeout_seconds: float = 300

    # --- Vector collections ----------------------------------------------
    document_collection: str = "rag_documents"
    cache_collection: str = "semantic_cache"

    # --- Semantic cache --------------------------------------------------
    cache_enabled: bool = True
    cache_similarity_threshold: float = 0.90
    cache_ttl_seconds: int = 86400
    # Let a model confirm that a similar question really has the same answer.
    cache_judge: Literal["off", "small", "large"] = "large"

    # --- Versioning ------------------------------------------------------
    # Bump either one to stop serving previously cached answers. Document
    # changes are versioned automatically, per tenant.
    knowledge_version: str = "v1"
    prompt_version: str = "v1"

    # --- Retrieval -------------------------------------------------------
    retrieval_top_k: int = 5
    # Chunks scoring below this are dropped. If none remain, the question is
    # declined without calling a model.
    retrieval_min_score: float = 0.42
    # Put before the question when searching documents. Qwen3 embeddings are
    # trained with it; set it to "" for models that are not.
    query_instruction: str = (
        "Instruct: Given a question, retrieve passages that answer it\nQuery: "
    )
    chunk_size: int = 400
    chunk_overlap: int = 60
    max_document_chars: int = 1_000_000

    # --- Router ----------------------------------------------------------
    # The router estimates the probability that the small model is not good
    # enough and picks the large one at or above this threshold. Raise it to
    # save money, lower it to favour quality.
    router_threshold: float = 0.5
    # Retry with the large model when the small answer is probably wrong. The
    # verifier estimates the chance that the large model would fix it.
    escalation_enabled: bool = True
    escalation_threshold: float = 0.25
    # Trained by scripts/train_verifier.py. Empty = the bundled one.
    verifier_model_path: str = ""
    # Answers below this are not cached, and are escalated if the model backend
    # reports no token probabilities.
    min_groundedness: float = 0.5

    # --- Economics -------------------------------------------------------
    # USD per 1,000 tokens. The defaults are illustrative, not real prices.
    small_input_cost_per_1k: float = 0.00005
    small_output_cost_per_1k: float = 0.00010
    large_input_cost_per_1k: float = 0.00020
    large_output_cost_per_1k: float = 0.00040
    # Default daily spend per tenant. Once spent, requests stay on the small
    # model until midnight UTC. 0 = unlimited.
    default_daily_budget: float = 0

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @model_validator(mode="after")
    def _check(self):
        if self.environment == "production" and len(self.admin_api_key) < 16:
            raise ValueError(
                "ADMIN_API_KEY (at least 16 characters) is required in production"
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    @property
    def auth_enabled(self) -> bool:
        return bool(self.admin_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
