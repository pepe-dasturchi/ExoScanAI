"""Configuration settings for EXO-SCAN backend and acquisition engine."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(slots=True)
class Settings:
    """Application configuration loaded from environment variables with safe defaults."""

    repo_root: Path = field(default_factory=_default_repo_root)
    data_dir: Path = field(default_factory=lambda: _default_repo_root() / "data")
    raw_dir: Path = field(default_factory=lambda: _default_repo_root() / "data" / "raw")
    processed_dir: Path = field(default_factory=lambda: _default_repo_root() / "data" / "processed")
    seed_targets_path: Path = field(
        default_factory=lambda: _default_repo_root() / "data" / "targets_seed.json"
    )
    database_url: str = ""
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:3000"])
    cache_ttl_hours: int = 720
    max_file_size_mb: float = 15.0
    http_timeout_sec: float = 30.0
    max_retries: int = 3
    default_engine: str = "auto"
    user_agent: str = "EXO-SCAN/0.1 (NASA-MAST-Kepler-Pipeline)"
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> Settings:
        repo_root = _default_repo_root()
        env_data_dir = os.getenv("EXO_SCAN_DATA_DIR")
        if env_data_dir:
            candidate = Path(env_data_dir)
            data_dir = candidate if candidate.is_absolute() else (Path.cwd() / candidate).resolve()
        else:
            data_dir = repo_root / "data"

        cors_raw = os.getenv("CORS_ORIGINS", "http://localhost:3000")
        cors_origins = [origin.strip() for origin in cors_raw.split(",") if origin.strip()]

        return cls(
            repo_root=repo_root,
            data_dir=data_dir,
            raw_dir=data_dir / "raw",
            processed_dir=data_dir / "processed",
            seed_targets_path=data_dir / "targets_seed.json",
            database_url=os.getenv("DATABASE_URL", "").strip(),
            cors_origins=cors_origins,
            cache_ttl_hours=int(os.getenv("EXO_SCAN_CACHE_TTL_HOURS", "720")),
            max_file_size_mb=float(os.getenv("EXO_SCAN_MAX_FILE_SIZE_MB", "15.0")),
            http_timeout_sec=float(os.getenv("EXO_SCAN_HTTP_TIMEOUT_SEC", "30.0")),
            max_retries=int(os.getenv("EXO_SCAN_MAX_RETRIES", "3")),
            default_engine=os.getenv("EXO_SCAN_DEFAULT_ENGINE", "auto"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance."""
    return Settings.from_env()
