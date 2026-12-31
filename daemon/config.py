"""Configuration loader and schema definitions for Kestrel (`kestrel-ke`)."""

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

HardwareProfile = Literal["cpu_lite", "balanced", "apple_silicon_high"]
PrivacyLevel = Literal["standard", "confidential", "local_only"]

HARDWARE_PROFILE_DEFAULTS: dict[HardwareProfile, dict[str, Any]] = {
    "cpu_lite": {
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dim": 384,
        "reranker_model": "Xenova/ms-marco-MiniLM-L-6-v2",
        "rerank_top_n": 15,
    },
    "balanced": {
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dim": 384,
        "reranker_model": "Xenova/ms-marco-MiniLM-L-6-v2",
        "rerank_top_n": 25,
    },
    "apple_silicon_high": {
        "embedding_model": "BAAI/bge-base-en-v1.5",
        "embedding_dim": 768,
        "reranker_model": "BAAI/bge-reranker-base",
        "rerank_top_n": 30,
    },
}


class DaemonConfig(BaseModel):
    """HTTP/MCP daemon runtime settings."""

    host: str = "127.0.0.1"
    port: int = 8765
    db_path: Path = Path("~/.local/share/kestrel-ke/index.db")
    offline_only: bool = False
    token_path: Path | None = None

    @property
    def resolved_db_path(self) -> Path:
        return self.db_path.expanduser()

    @property
    def resolved_token_path(self) -> Path:
        if self.token_path is not None:
            return self.token_path.expanduser()
        return self.resolved_db_path.parent / "api_token"


class IngestionConfig(BaseModel):
    """Filesystem watcher and document ingestion settings."""

    watched_dirs: list[Path] = Field(default_factory=list)
    ignore_patterns: list[str] = Field(
        default_factory=lambda: [".git/**", ".obsidian/**", "**/node_modules/**"]
    )
    private_dirs: list[Path] = Field(default_factory=list)
    confidential_dirs: list[Path] = Field(default_factory=list)
    debounce_ms: int = 500
    max_block_tokens: int = 512
    block_overlap_tokens: int = 64
    pdf_parser: Literal["pymupdf", "docling"] = "pymupdf"
    async_graph_extraction: bool = True

    @property
    def resolved_watched_dirs(self) -> list[Path]:
        return [p.expanduser() for p in self.watched_dirs]

    @property
    def resolved_private_dirs(self) -> list[Path]:
        return [p.expanduser() for p in self.private_dirs]

    @property
    def resolved_confidential_dirs(self) -> list[Path]:
        return [p.expanduser() for p in self.confidential_dirs]


class RetrievalConfig(BaseModel):
    """Embedding, hybrid retrieval, and reranking settings."""

    hardware_profile: HardwareProfile = "balanced"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rrf_k: int = 60
    rerank_top_n: int = 25
    default_top_k: int = 6
    default_graph_hops: int = 2


class RoutingConfig(BaseModel):
    """Local/cloud LLM routing, caching, and budget guardrails."""

    local_base_url: str = "http://127.0.0.1:11434/v1"
    local_model: str = "qwen3:8b"
    cloud_provider: str = "anthropic"
    cloud_model: str = "claude-sonnet-4-5"
    split_trust_pseudonymization: bool = True
    uncertainty_escalation_threshold: float = 0.55
    semantic_cache_threshold: float = 0.96
    semantic_cache_invalidation_sim: float = 0.80
    daily_budget_usd: float = 1.00
    monthly_budget_usd: float = 15.00


class GardenerConfig(BaseModel):
    """Background knowledge gardener settings."""

    enabled: bool = True
    idle_minutes: int = 10
    min_confidence: float = 0.75
    stale_task_days: int = 14


class ObservabilityConfig(BaseModel):
    """OpenTelemetry tracing settings."""

    otel_enabled: bool = True
    otlp_endpoint: str = "http://127.0.0.1:6006/v1/traces"


class EngineConfig(BaseSettings):
    """Top-level configuration combining TOML values and KE_* environment overrides."""

    model_config = SettingsConfigDict(
        env_prefix="KE_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    daemon: DaemonConfig = Field(default_factory=DaemonConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    gardener: GardenerConfig = Field(default_factory=GardenerConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)


def _apply_hardware_profile_defaults(raw_data: dict[str, Any]) -> dict[str, Any]:
    retrieval_raw = raw_data.get("retrieval")
    if not isinstance(retrieval_raw, dict):
        return raw_data

    profile = retrieval_raw.get("hardware_profile", "balanced")
    if profile not in HARDWARE_PROFILE_DEFAULTS:
        return raw_data

    defaults = HARDWARE_PROFILE_DEFAULTS[profile]
    merged_retrieval = {**defaults, **retrieval_raw}
    return {**raw_data, "retrieval": merged_retrieval}


def load_config(config_path: Path | str | None = None) -> EngineConfig:
    """Load engine configuration from a TOML file and environment overrides."""
    resolved_path: Path | None = None

    if config_path is not None:
        resolved_path = Path(config_path).expanduser()
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {resolved_path}")
    else:
        env_config = os.environ.get("KE_CONFIG")
        if env_config:
            resolved_path = Path(env_config).expanduser()
            if not resolved_path.is_file():
                raise FileNotFoundError(f"Configuration file not found: {resolved_path}")
        else:
            default_path = Path("config.toml")
            if default_path.is_file():
                resolved_path = default_path

    raw_data: dict[str, Any] = {}
    if resolved_path is not None:
        with resolved_path.open("rb") as fh:
            raw_data = tomllib.load(fh)
        raw_data = _apply_hardware_profile_defaults(raw_data)

    return EngineConfig(**raw_data)
