"""Application settings loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Mother AI"
    app_env: str = "development"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"

    # Data directories
    data_dir: Path = Path("./data")
    raw_audio_dir: Path = Path("./data/raw/audio")
    raw_text_dir: Path = Path("./data/raw/text")
    intermediate_dir: Path = Path("./data/intermediate")
    curated_dir: Path = Path("./data/curated")
    evaluation_dir: Path = Path("./data/evaluation")

    # Local databases
    mongodb_uri: str = "mongodb://127.0.0.1:27017"
    mongodb_db_name: str = "mother_ai"
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "mother_ai_memories"

    # Ingestion defaults (2-speaker calls: mother + son)
    default_num_speakers: int = 2
    audio_target_sample_rate: int = 16000
    audio_target_channels: int = 1


@lru_cache
def get_settings() -> Settings:
    return Settings()
