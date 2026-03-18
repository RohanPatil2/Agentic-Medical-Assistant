"""Application configuration via Pydantic BaseSettings.

All runtime parameters are sourced exclusively from environment variables
or a .env file — never hardcoded. This module is the single source of truth
for all configuration, making it trivial to audit for secrets and to swap
values between environments (dev/staging/production).

Usage:
    from core.config import get_settings
    settings = get_settings()  # cached singleton
"""

from functools import lru_cache
from typing import Literal, Optional

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, validated application settings.

    Uses pydantic-settings v2 for robust environment variable parsing with
    full type coercion, validation, and helpful error messages on startup.
    Missing required fields (e.g., GROQ_API_KEY) cause the application to
    fail immediately at import time — fail-fast is preferred over silent
    misconfiguration in production.

    Attributes:
        groq_api_key: Groq Cloud API key. REQUIRED. No default intentionally.
        ollama_base_url: Base URL for the locally running Ollama server.
        ollama_model: HuggingFace repo path or model name served by Ollama.
        groq_model: Groq-hosted model name for routing/grading decisions.
        chroma_persist_dir: Filesystem path to the ChromaDB persistence directory.
        retriever_top_k: Number of document chunks to retrieve per query.
        embedding_model: HuggingFace sentence-transformer model identifier.
        redis_url: Redis connection URL for persistent chat history storage.
        session_ttl_seconds: Chat session TTL in Redis (default: 1 hour).
        app_name: Human-readable application name for logging and API docs.
        app_version: Semver string displayed in API docs and health check.
        log_level: Logging verbosity level.
        environment: Deployment environment; controls API docs visibility.
        max_rewrite_loops: Maximum allowed query-rewrite iterations before
            forcing generation — the primary infinite-loop guardrail.
        langgraph_recursion_limit: LangGraph compile-time recursion cap as
            a secondary safety net independent of max_rewrite_loops.
        wiki_top_k: Number of Wikipedia results to fetch for off-topic queries.
        wiki_max_chars: Character limit for Wikipedia result snippets.
    """

    # ── LLM Configuration ─────────────────────────────────────────────────
    groq_api_key: str = Field(
        ...,
        description="Groq Cloud API key. Required. Set via GROQ_API_KEY env var.",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL of the local Ollama server.",
    )
    ollama_model: str = Field(
        default="hf.co/sRohanpatil02/llama3-ChatDoc",
        description="Ollama model identifier for final answer generation.",
    )
    groq_model: str = Field(
        default="gemma2-9b-it",
        description="Groq model for fast routing and document grading.",
    )

    # ── Generation Backend (local Ollama vs hosted Hugging Face) ─────────────
    generation_backend: Literal["ollama", "huggingface"] = Field(
        default="ollama",
        description=(
            "Where to run the final answer generation and query contextualization. "
            "'ollama' uses local Ollama; 'huggingface' uses hosted Hugging Face inference."
        ),
    )
    hf_generation_repo_id: Optional[str] = Field(
        default=None,
        description=(
            "Hugging Face repo id for hosted generation model (Transformers format). "
            "Required when GENERATION_BACKEND=huggingface."
        ),
    )
    hf_hub_api_token: Optional[str] = Field(
        default=None,
        description=(
            "Hugging Face token used to authenticate to hosted Hugging Face inference. "
            "Required when GENERATION_BACKEND=huggingface."
        ),
    )
    hf_max_new_tokens: int = Field(
        default=512,
        ge=1,
        le=4096,
        description="Max new tokens for hosted Hugging Face generation.",
    )
    hf_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Temperature for hosted Hugging Face generation.",
    )

    # ── Vector Store ──────────────────────────────────────────────────────
    chroma_persist_dir: str = Field(
        default="RAG/chroma",
        description="Path to the ChromaDB persistence directory.",
    )
    retriever_top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve per query.",
    )

    # ── Embeddings ────────────────────────────────────────────────────────
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace sentence-transformer model for embeddings.",
    )

    # ── Redis ─────────────────────────────────────────────────────────────
    redis_url: str = Field(
        default="redis://localhost:6379/0",
        description="Redis connection URL for persistent session history.",
    )
    session_ttl_seconds: int = Field(
        default=3600,
        ge=60,
        description="Chat session TTL in Redis (seconds). Default: 1 hour.",
    )

    # ── Application ───────────────────────────────────────────────────────
    app_name: str = Field(
        default="Agentic RAG Medical Assistant",
        description="Human-readable app name for API docs and logging.",
    )
    app_version: str = Field(
        default="2.0.0",
        description="Application semantic version.",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Logging verbosity level.",
    )
    environment: Literal["development", "staging", "production"] = Field(
        default="development",
        description="Deployment environment. Controls API docs exposure.",
    )

    # ── LangGraph Guardrails ───────────────────────────────────────────────
    max_rewrite_loops: int = Field(
        default=3,
        ge=1,
        le=10,
        description=(
            "Max query-rewrite iterations before forcing generation. "
            "Primary guard against infinite retrieval loops."
        ),
    )
    langgraph_recursion_limit: int = Field(
        default=25,
        ge=5,
        le=100,
        description=(
            "LangGraph compile-time recursion cap. "
            "Secondary safety net independent of max_rewrite_loops."
        ),
    )

    # ── Wikipedia Fallback Tool ────────────────────────────────────────────
    wiki_top_k: int = Field(
        default=1,
        ge=1,
        le=5,
        description="Number of Wikipedia results for off-topic queries.",
    )
    wiki_max_chars: int = Field(
        default=1500,
        ge=200,
        description="Character limit for Wikipedia result snippets.",
    )

    @field_validator("groq_api_key")
    @classmethod
    def groq_api_key_must_not_be_placeholder(cls, v: str) -> str:
        """Rejects placeholder values to catch misconfigured deployments early.

        Checking for common placeholder strings catches the exact bug in
        the original codebase where 'Groq-Key' was hardcoded.
        """
        placeholders = {"groq-key", "your_groq_api_key_here", "xxx", "placeholder"}
        if v.lower() in placeholders or len(v) < 10:
            raise ValueError(
                "GROQ_API_KEY appears to be a placeholder. "
                "Set a valid Groq API key in your .env file."
            )
        return v

    @model_validator(mode="after")
    def validate_generation_backend(self) -> "Settings":
        """Validates generation backend-specific required settings.

        This is fail-fast validation to prevent production deployments from
        booting with a misconfigured hosted inference backend.
        """
        if self.generation_backend == "huggingface":
            if not self.hf_generation_repo_id:
                raise ValueError(
                    "hf_generation_repo_id is required when GENERATION_BACKEND=huggingface."
                )
            if not self.hf_hub_api_token:
                raise ValueError(
                    "hf_hub_api_token is required when GENERATION_BACKEND=huggingface."
                )
        return self

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # Silently ignore unknown env vars for forward compatibility
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Returns the cached application Settings singleton.

    Cached with lru_cache to avoid re-parsing and re-validating environment
    variables on every dependency injection call. The cache is cleared
    automatically on process restart, which is the correct behavior.

    Returns:
        The validated Settings instance.

    Raises:
        pydantic.ValidationError: If any required env var is missing or invalid.
    """
    return Settings()
