"""Environment-driven settings supporting dual-mode (private vs. public sandbox) execution."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_WORKSPACE_DIR = REPO_ROOT / "examples" / "sample_workspace" / "projects"
SAMPLE_INCREMENTAL_DIR = REPO_ROOT / "examples" / "sample_workspace" / "week2_updates"


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional ``.env`` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    workspace_data_dir: str = Field(default="", alias="WORKSPACE_DATA_DIR")
    incremental_batch_dir: str = Field(default="", alias="INCREMENTAL_BATCH_DIR")

    research_profile: Literal["scientific_sdl", "ai_vc_diligence"] = Field(
        default="ai_vc_diligence", alias="RESEARCH_PROFILE"
    )
    output_language: Literal["en", "zh"] = Field(default="en", alias="OUTPUT_LANGUAGE")
    domain_taxonomy_file: str = Field(default="", alias="DOMAIN_TAXONOMY_FILE")

    index_dir: str = Field(default="data/indices", alias="INDEX_DIR")
    memory_db_path: str = Field(default="data/memory.sqlite3", alias="MEMORY_DB_PATH")

    llm_provider: Literal["mock", "openai"] = Field(default="mock", alias="LLM_PROVIDER")
    llm_base_url: str = Field(default="https://api.openai.com/v1", alias="LLM_BASE_URL")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")

    embedding_provider: Literal["mock", "openai", "ollama", "sentence_transformers"] = Field(
        default="mock", alias="EMBEDDING_PROVIDER"
    )
    embedding_base_url: str = Field(default="", alias="EMBEDDING_BASE_URL")
    embedding_api_key: str = Field(default="", alias="EMBEDDING_API_KEY")
    embedding_model: str = Field(default="text-embedding-3-small", alias="EMBEDDING_MODEL")
    embedding_dim: int = Field(default=256, alias="EMBEDDING_DIM")

    arxiv_offline_mode: bool = Field(default=True, alias="ARXIV_OFFLINE_MODE")
    max_critic_retries: int = Field(default=2, alias="MAX_CRITIC_RETRIES")

    @property
    def is_private_mode(self) -> bool:
        """Return True when an explicit local ``WORKSPACE_DATA_DIR`` is configured."""
        return bool(self.workspace_data_dir.strip())

    @property
    def resolved_workspace_dir(self) -> Path:
        """Resolve active workspace directory, falling back to public sample sandbox."""
        raw = self.workspace_data_dir.strip()
        if not raw:
            return SAMPLE_WORKSPACE_DIR
        path = Path(raw).expanduser()
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def resolved_incremental_dir(self) -> Path:
        """Resolve periodic incremental batch directory, defaulting to public week-2 sample."""
        raw = self.incremental_batch_dir.strip()
        if not raw:
            return SAMPLE_INCREMENTAL_DIR
        path = Path(raw).expanduser()
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def resolved_index_dir(self) -> Path:
        """Resolve index persistence directory."""
        path = Path(self.index_dir).expanduser()
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def resolved_memory_db_path(self) -> Path:
        """Resolve SQLite memory database path."""
        path = Path(self.memory_db_path).expanduser()
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def resolved_taxonomy_file(self) -> Path | None:
        """Resolve optional private taxonomy override JSON file."""
        raw = self.domain_taxonomy_file.strip()
        if not raw:
            return None
        path = Path(raw).expanduser()
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()

    @property
    def resolved_embedding_base_url(self) -> str:
        """Return explicit embedding base URL or fall back to LLM base URL."""
        raw = self.embedding_base_url.strip()
        if raw:
            return raw
        if self.embedding_provider == "ollama":
            return "http://localhost:11434"
        return self.llm_base_url

    @property
    def resolved_embedding_api_key(self) -> str:
        """Return explicit embedding API key or fall back to LLM API key."""
        return self.embedding_api_key.strip() or self.llm_api_key.strip()


def get_settings(**overrides: object) -> Settings:
    """Create a Settings instance with optional runtime overrides."""
    base = Settings()
    if not overrides:
        return base
    return base.model_copy(update=overrides)
