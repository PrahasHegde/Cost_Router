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
    rate_limit_per_minute: int = 60  # per tenant; 0 disables

    # --- Infrastructure --------------------------------------------------
    # A server URL, a local directory (embedded Qdrant) or ":memory:".
    qdrant_url: str = "http://qdrant:6333"
    qdrant_api_key: str = ""  # if the server requires one
    # Any SQLAlchemy URL. PostgreSQL and SQLite are supported.
    postgres_url: str = "postgresql://rag:rag@postgres:5432/rag"
    ollama_url: str = "http://localhost:11434"

    # --- Models ----------------------------------------------------------
    # Each tier picks its own provider: Groq, a local Ollama, or any other API
    # that is compatible with OpenAI's.
    small_provider: Literal["groq", "ollama", "openai"] = "groq"
    large_provider: Literal["groq", "ollama", "openai"] = "groq"
    small_model: str = "openai/gpt-oss-20b"
    large_model: str = "openai/gpt-oss-120b"
    # Takes over when a tier's own model has reached its limit or is down. Groq
    # counts each model separately, so this adds to the daily number of requests.
    # Never used for tiers on Ollama, whose data must stay local. Empty = none.
    backup_provider: Literal["groq", "openai"] = "groq"
    backup_model: str = "qwen/qwen3.8-27b"
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_logprobs: bool = False  # enable if the API supports it
    # Sent to gpt-oss models, which think before they answer.
    reasoning_effort: Literal["low", "medium", "high"] = "low"
    small_max_tokens: int = 256
    large_max_tokens: int = 512
    generation_timeout_seconds: float = 30  # local models need more, such as 300

    # --- Answers ---------------------------------------------------------
    # "auto" also uses the web and the model's general knowledge if the documents
    # do not cover a question. "documents" declines instead, "web" always searches
    # the web. Requests can choose.
    answer_mode: Literal["auto", "documents", "web"] = "auto"
    general_max_tokens: int = 1024  # room for explanations, lists and code

    # --- Web search ------------------------------------------------------
    # "auto" uses Tavily if its key is set, otherwise public search engines, which
    # need no key but may refuse at any time. "off" sends nothing to the web.
    web_search: Literal["auto", "tavily", "duckduckgo", "off"] = "auto"
    tavily_api_key: str = ""
    # "basic" costs one credit instead of two, but often finds outdated copies: for
    # "current CEO of Intel" it returned only pages naming the previous one.
    tavily_search_depth: Literal["basic", "advanced"] = "advanced"
    web_results: int = 6
    # How long results, and answers based on them, are reused. The shorter time is
    # for news, weather, prices and the like.
    web_ttl_seconds: int = 21600
    web_live_ttl_seconds: int = 900
    # Stored results are used for another question from this similarity on. Lower
    # than for answers, because a model still reads them and may ask for new ones.
    web_reuse_similarity: float = 0.88

    # --- Embeddings ------------------------------------------------------
    # "local" runs a small ONNX model on the CPU inside this process. Groq has
    # no embedding models.
    embedding_provider: Literal["local", "ollama"] = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384
    embedding_cache_dir: str = "var/models"  # where "local" keeps its download

    # --- Only for Ollama -------------------------------------------------
    # Keep the embedding model off the GPU. On a small GPU it would otherwise be
    # evicted by the chat models, and every cache hit would wait for a reload.
    embedding_on_cpu: bool = True
    ollama_keep_alive: str = "30m"
    # On a small GPU the two chat models may not fit together, and every switch
    # between them costs seconds. Limiting the large model's GPU layers and the
    # context size keeps both loaded. -1 = let Ollama decide.
    large_gpu_layers: int = -1
    ollama_context_tokens: int = 4096

    # --- Vector collections ----------------------------------------------
    document_collection: str = "rag_documents"
    cache_collection: str = "semantic_cache"

    # --- Semantic cache --------------------------------------------------
    cache_enabled: bool = True
    cache_similarity_threshold: float = 0.90
    cache_ttl_seconds: int = 86400
    # Let a model confirm that a similar question really has the same answer.
    cache_judge: Literal["off", "small", "large"] = "small"

    # --- Versioning ------------------------------------------------------
    # Bump either one to stop serving previously cached answers. Document
    # changes are versioned automatically, per tenant.
    knowledge_version: str = "v1"
    prompt_version: str = "v2"

    # --- Retrieval -------------------------------------------------------
    retrieval_top_k: int = 5
    # Combine embeddings with keyword search (BM25). Changing this needs a new
    # ingestion, because the two kinds of index are kept separately.
    hybrid_search: bool = True
    # Chunks scoring below this are dropped. If none remain, the question is
    # declined without calling a model.
    retrieval_min_score: float = 0.55
    # Put before the question when searching documents. The embedding model was
    # trained with it; set it to "" for models that were not.
    query_instruction: str = (
        "Represent this sentence for searching relevant passages: "
    )
    chunk_size: int = 400
    chunk_overlap: int = 60
    max_document_chars: int = 1_000_000
    max_upload_mb: int = 25

    # --- Router ----------------------------------------------------------
    # The router estimates the probability that the small model is not good
    # enough and picks the large one at or above this threshold. Raise it to
    # save money, lower it to favour quality.
    router_threshold: float = 0.5
    # Retry with the large model when the small answer is probably wrong. The
    # verifier estimates the chance that the large model would fix it. It needs
    # token probabilities, which Groq does not return; then an answer escalates if
    # it was cut off, found nothing or is not supported by the documents.
    escalation_enabled: bool = True
    escalation_threshold: float = 0.25
    # Trained by scripts/train_verifier.py. Empty = the bundled one.
    verifier_model_path: str = ""
    # Answers below this are not cached, and are escalated if the model backend
    # reports no token probabilities.
    min_groundedness: float = 0.5

    # --- Economics -------------------------------------------------------
    # USD per 1,000 tokens: Groq's list prices in December 2026.
    small_input_cost_per_1k: float = 0.00017
    small_output_cost_per_1k: float = 0.00036
    large_input_cost_per_1k: float = 0.00033
    large_output_cost_per_1k: float = 0.00071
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
        if self.web_search == "tavily" and not self.tavily_api_key:
            raise ValueError("WEB_SEARCH=tavily needs TAVILY_API_KEY")
        return self

    @property
    def auth_enabled(self) -> bool:
        return bool(self.admin_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
