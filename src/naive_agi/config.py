from __future__ import annotations

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"

    # Google Gemini API (google-genai)
    gemini_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    llm_model: str = "gemini-2.5-flash-lite"
    llm_fallback_models: str = "gemini-2.5-flash,gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"

    # RAG pipeline tuning
    chunk_size: int = Field(default=900, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    top_k: int = Field(default=4, gt=0)
    shortlist_k: int = Field(default=20, gt=0)
    context_token_budget: int = Field(default=2400, gt=200)
    min_confidence_score: float = Field(default=0.12, ge=0.0, le=1.0)
    min_term_coverage: float = Field(default=0.40, ge=0.0, le=1.0)

    @property
    def resolved_gemini_key(self) -> str | None:
        raw = self.gemini_api_key or self.google_api_key
        if raw is None:
            return None
        val = raw.get_secret_value().strip()
        return val if val else None

    @property
    def llm_model_chain(self) -> list[str]:
        models = [self.llm_model.strip()]
        for item in self.llm_fallback_models.split(","):
            cleaned = item.strip()
            if cleaned and cleaned not in models:
                models.append(cleaned)
        return [m for m in models if m]

    @model_validator(mode="after")
    def _validate_chunk_bounds(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            msg = (
                f"chunk_overlap ({self.chunk_overlap}) must be strictly less than "
                f"chunk_size ({self.chunk_size})"
            )
            raise ValueError(msg)
        return self
