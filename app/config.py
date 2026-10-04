from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    # ---------------------------------------------------------
    # Application
    # ---------------------------------------------------------

    app_name: str = "RAG Cost Router"
    environment: str = "development"

    # ---------------------------------------------------------
    # Infrastructure
    # ---------------------------------------------------------

    qdrant_url: str = "http://qdrant:6333"

    postgres_url: str = (
        "postgresql://rag:rag@postgres:5432/rag"
    )

    ollama_url: str = "http://ollama:11434"

    # ---------------------------------------------------------
    # Models
    # ---------------------------------------------------------
    embedding_model: str = "qwen3-embedding:0.6b"
    small_model: str = "Qwen/Qwen1.5-0.5B"
    large_model: str = "Qwen/Qwen1.5-0.5B" 
    embedding_dimension: int = 1024

    # ---------------------------------------------------------
    # Qdrant collections
    # ---------------------------------------------------------

    document_collection: str = "rag_documents"

    cache_collection: str = "semantic_cache"

    # ---------------------------------------------------------
    # Semantic cache
    # ---------------------------------------------------------

    cache_similarity_threshold: float = 0.90

    cache_ttl_seconds: int = 86400

    # ---------------------------------------------------------
    # Versioning
    # ---------------------------------------------------------

    knowledge_version: str = "v1"

    prompt_version: str = "v1"

    # ---------------------------------------------------------
    # RAG
    # ---------------------------------------------------------

    retrieval_top_k: int = 5

    chunk_size: int = 800

    chunk_overlap: int = 120

    # ---------------------------------------------------------
    # Generation
    # ---------------------------------------------------------

    small_max_tokens: int = 256

    large_max_tokens: int = 512

    # ---------------------------------------------------------
    # Virtual economics
    #
    # These are NOT actual model prices.
    # They allow us to simulate inference economics.
    # ---------------------------------------------------------

    small_input_cost_per_1k: float = 0.00005

    small_output_cost_per_1k: float = 0.00010

    large_input_cost_per_1k: float = 0.00020

    large_output_cost_per_1k: float = 0.00040

    # ---------------------------------------------------------
    # Router
    # ---------------------------------------------------------

    router_cost_weight: float = 1.0

    router_latency_weight: float = 0.15

    router_quality_weight: float = 1.0

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()