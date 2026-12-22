from __future__ import annotations

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env into os.environ (without overriding existing shell env vars) so
# third-party SDKs (OpenAI, Gemini, Anthropic, LangSmith) pick up their keys.
load_dotenv(override=False)


class Settings(BaseSettings):
    """Centralized Flint runtime configuration loaded from FLINT_* env vars."""

    model_config = SettingsConfigDict(
        env_prefix="FLINT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    llm_model: str = Field(
        default="openai:gpt-4o-mini",
        description="Primary LangChain chat model identifier (provider:model)",
    )
    fallback_model: str | None = Field(
        default="google_genai:gemini-3.5-flash-lite",
        description="Optional fallback LangChain chat model identifier; blank disables fallback",
    )
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: int = Field(default=60, ge=1, le=600)
    request_timeout_seconds: int = Field(default=120, ge=5, le=600)

    # LangGraph execution guardrails
    max_repair_attempts: int = Field(default=2, ge=0, le=5)
    recursion_limit: int = Field(default=12, ge=4, le=50)

    # M2 Hybrid Schema RAG & Postgres + pgvector configuration
    database_url: str = Field(
        default="postgresql+psycopg://flint:flint@localhost:5432/flint",
        description="Postgres + pgvector connection URL (used by M2 RAG and M3 checkpointer)",
    )
    database_connect_timeout_seconds: int = Field(
        default=3,
        ge=1,
        le=60,
        description="Postgres connect timeout; retrieval falls back to empty context when exceeded",
    )
    embedding_model: str = Field(
        default="openai:text-embedding-3-small",
        description="Embedding model identifier for DDL & org policy vector indexing",
    )
    vector_collection_name: str = Field(
        default="flint_catalog",
        description="pgvector collection name for indexed catalog DDLs and org policies",
    )
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_score_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional minimum relevance score for semantic retrieval",
    )

    @field_validator("fallback_model", mode="before")
    @classmethod
    def _empty_fallback_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


settings = Settings()
