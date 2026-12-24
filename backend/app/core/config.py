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
    mongodb_server_selection_timeout_ms: int = 2000
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "mother_ai_memories"
    qdrant_timeout_seconds: float = 5.0
    qdrant_dense_vector_name: str = "dense"
    qdrant_sparse_vector_name: str = "sparse"

    # Embeddings & hybrid retrieval (Phase 2)
    embedding_model: str = "BAAI/bge-m3"
    embedding_backend: str = "auto"  # "auto" | "bge_m3" | "local_fallback"
    embedding_dense_dim: int = 1024
    embedding_use_fp16: bool = False
    chunk_min_turns: int = 3
    chunk_max_turns: int = 8
    chunk_overlap_turns: int = 2
    retrieval_default_top_k: int = 5
    retrieval_rrf_prefetch_limit: int = 20
    retrieval_min_dense_score: float = 0.25
    retrieval_min_sparse_score: float = 0.15
    retrieval_min_hybrid_score: float = 0.0

    # Ingestion defaults (2-speaker calls: mother + son)
    default_num_speakers: int = 2
    audio_target_sample_rate: int = 16000
    audio_target_channels: int = 1


@lru_cache
def get_settings() -> Settings:
    return Settings()
