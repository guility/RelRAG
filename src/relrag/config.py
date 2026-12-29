"""Application configuration from environment variables."""

import hashlib
import json
from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # Compose also places gateway and worker-only parameters in this file.
        extra="ignore",
        hide_input_in_errors=True,
        case_sensitive=False,
    )

    # Database
    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/relrag",
        description="PostgreSQL connection URL",
    )

    # Keycloak OIDC
    keycloak_url: str = Field(
        default="http://localhost:8080",
        description="Keycloak server URL",
    )
    keycloak_realm: str = Field(default="relrag", description="Keycloak realm")
    keycloak_client_id: str = Field(default="relrag-api", description="Keycloak client ID")
    keycloak_client_secret: str = Field(default="", description="Keycloak client secret")

    # OBO assertion verification for trusted integration adapters
    relrag_obo_hmac_secret: str = Field(default="", description="Shared HMAC key for adapter OBO JWTs")
    relrag_require_passthrough: bool = Field(default=False, description="Require LiteLLM and a signed OBO identity")
    relrag_obo_audience: str = Field(default="relrag-search", description="Expected OBO JWT audience")
    relrag_obo_issuers: str = Field(
        default="relrag-obo/open-webui,relrag-obo/litellm",
        description="Comma-separated trusted OBO assertion issuers",
    )

    # Image descriptions are opt-in. Never fall back to the public embedding endpoint.
    vision_model: str = Field(default="", max_length=256)
    vision_api_base: str = ""
    vision_api_key: SecretStr = Field(default=SecretStr(""), repr=False)

    # Embedding API (OpenAI compatible)
    embedding_api_url: str = Field(
        default="https://api.openai.com/v1",
        description="OpenAI-compatible embedding API URL",
        validation_alias=AliasChoices("EMBEDDING_API_URL", "OPENAI_BASE"),
    )
    embedding_api_key: str = Field(default="", description="Embedding API key")
    embedding_api_timeout_seconds: float = Field(
        default=60.0,
        validation_alias=AliasChoices("EMBEDDING_API_TIMEOUT_SECONDS"),
        description="Timeout for each OpenAI-compatible embedding request",
    )
    embedding_api_max_retries: int = Field(
        default=1,
        validation_alias=AliasChoices("EMBEDDING_API_MAX_RETRIES"),
        description="SDK retries for transient embedding request failures",
    )
    embedding_batch_size: int | None = Field(default=None, gt=0)
    embedding_concurrency: int | None = Field(default=None, gt=0)
    embedding_litellm_bypass_cache: bool | None = None
    embedding_query_instruction: str = "Найди фрагменты текста, содержащие ответ на вопрос."
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="Default embedding model name",
    )
    embedding_model_revision: str = Field(
        default="", max_length=256, pattern=r"^[a-zA-Z0-9._:/@+-]*$",
        description="Immutable model or weights revision. Empty accepts pre-upgrade vectors.",
    )
    embedding_document_prefix: str = Field(default="", max_length=4096)
    embedding_dimensions: int = Field(
        default=1536,
        validation_alias=AliasChoices("EMBEDDING_DIMENSIONS", "RELRAG_EMBEDDING_DIMENSIONS"),
        description="Expected dimensions for the configured embedding provider",
    )
    embedding_provider: Literal["openai", "hashing"] = Field(
        default="openai",
        description="Embedding backend; hashing is a deterministic local smoke-test provider",
    )

    def _space(self, document_prefix: str) -> str:
        # Bump the input format when changing how document text is transformed.
        # Query instructions, transport and batching never change stored vectors.
        parts = (1, self.embedding_provider, self.embedding_model, self.embedding_model_revision,
                 self.embedding_dimensions, document_prefix)
        mode = "pinned" if self.embedding_model_revision or document_prefix else "legacy"
        return mode + ":" + hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    @property
    def parser_version(self) -> int | str:
        """Keep legacy extraction and index fingerprints stable while vision is disabled."""
        return f"vision-v3:{self.vision_model}" if self.vision_model else 1

    @property
    def embedding_space(self) -> str:
        return self._space(self.embedding_document_prefix)

    @property
    def memory_space(self) -> str:
        # Memory vectors arrive precomputed by Open WebUI, without our document prefix.
        return self._space("")

    @property
    def accept_legacy_embeddings(self) -> bool:
        return not self.embedding_model_revision and not self.embedding_document_prefix

    @property
    def embedding_query_prefix(self) -> str:
        """Giga Instruct needs asymmetric inputs. Keep indexed documents unchanged."""
        if self.embedding_provider != "openai" or self.embedding_model != "giga-embeddings":
            return ""
        instruction = self.embedding_query_instruction.strip()
        return f"Instruct: {instruction}\nQuery: " if instruction else ""

    # Search-scope implementation selected by operators, never request callers.
    search_scope_strategy: Literal["per_index", "shared_table"] = Field(
        default="shared_table",
        validation_alias=AliasChoices("RELRAG_SEARCH_SCOPE_STRATEGY", "SEARCH_SCOPE_STRATEGY"),
        description="Search authorized indexes independently or in one shared-table query",
    )

    # CORS
    cors_origins: str = Field(
        default="http://localhost:8081",
        description="Comma-separated CORS allowed origins",
    )

    # Application
    environment: Literal["development", "staging", "production"] = Field(
        default="development",
        description="Environment name",
    )
    log_level: str = Field(default="INFO", description="Logging level")
    debug: bool = Field(default=False, description="Debug mode")


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
